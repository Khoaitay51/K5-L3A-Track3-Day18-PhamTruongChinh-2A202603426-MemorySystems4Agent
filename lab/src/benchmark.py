from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path
import tempfile
from typing import Any
import unicodedata

from tabulate import tabulate

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Read JSON conversations from disk."""

    return json.loads(Path(path).read_text(encoding="utf-8"))


def recall_points(answer: str, expected: list[str]) -> float:
    """Return 0 / 0.5 / 1 depending on how many expected facts appear after NFC/casefold."""

    if not expected:
        return 0.0
    normalized_answer = _norm(answer)
    hits = sum(1 for item in expected if _norm(item) in normalized_answer)
    if hits == 0:
        return 0.0
    if hits == len(expected):
        return 1.0
    return 0.5


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Lightweight deterministic quality heuristic in `[0.0, 5.0]` for offline simulation."""

    cleaned = (answer or "").strip()
    if not cleaned:
        return 0.0
    recall = recall_points(cleaned, expected)
    conciseness = 1.0 if 10 <= len(cleaned) <= 320 else 0.5
    completeness = 0.5 if recall == 1.0 else (0.25 if recall > 0.0 else 0.0)
    return round(min(5.0, max(0.0, 3.5 * recall + conciseness + completeness)), 2)


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Evaluate one agent over conversations using fresh threads for every recall question."""

    user_ids = list(dict.fromkeys(conv["user_id"] for conv in conversations))
    before_bytes = {uid: agent.memory_file_size(uid) for uid in user_ids}

    threads: list[str] = []
    recall_scores: list[float] = []
    quality_scores: list[float] = []

    for conv_idx, conv in enumerate(conversations):
        user_id = conv["user_id"]
        conv_id = conv["id"]
        train_thread = f"{conv_id}-train-{conv_idx}"
        threads.append(train_thread)

        for turn in conv.get("turns", []):
            agent.reply(user_id, train_thread, turn)

        for q_idx, item in enumerate(conv.get("recall_questions", [])):
            recall_thread = f"{conv_id}-recall-{conv_idx}-{q_idx}"
            threads.append(recall_thread)
            result = agent.reply(user_id, recall_thread, item["question"])
            answer = str(result.get("response", ""))
            expected = list(item.get("expected_contains", []))
            recall_scores.append(recall_points(answer, expected))
            quality_scores.append(heuristic_quality(answer, expected))

    after_bytes = {uid: agent.memory_file_size(uid) for uid in user_ids}
    memory_growth_bytes = sum(after_bytes[uid] - before_bytes[uid] for uid in user_ids)

    agent_tokens_only = sum(agent.token_usage(t) for t in threads)
    prompt_tokens_processed = sum(agent.prompt_token_usage(t) for t in threads)
    compactions = sum(agent.compaction_count(t) for t in threads)

    avg_recall = round(sum(recall_scores) / len(recall_scores), 4) if recall_scores else 0.0
    avg_quality = round(sum(quality_scores) / len(quality_scores), 2) if quality_scores else 0.0

    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=agent_tokens_only,
        prompt_tokens_processed=prompt_tokens_processed,
        recall_score=avg_recall,
        response_quality=avg_quality,
        memory_growth_bytes=memory_growth_bytes,
        compactions=compactions,
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Format benchmark rows into a Markdown table with all 6 required metrics."""

    headers = [
        "Agent",
        "Agent tokens only",
        "Prompt tokens processed",
        "Cross-session recall",
        "Response quality",
        "Memory growth (bytes)",
        "Compactions",
    ]
    table = [
        [
            row.agent_name,
            row.agent_tokens_only,
            row.prompt_tokens_processed,
            f"{row.recall_score:.2f}",
            f"{row.response_quality:.2f}",
            row.memory_growth_bytes,
            row.compactions,
        ]
        for row in rows
    ]
    return tabulate(table, headers=headers, tablefmt="github")


def main() -> None:
    """Run Standard and Long-Context Stress benchmark suites on clean isolated state."""

    root = Path(__file__).resolve().parents[2]
    config = load_config(root)

    suites = (
        ("Standard Benchmark (10 conversations, 101 turns, 14 recall questions)", config.data_dir / "conversations.json"),
        ("Long-Context Stress Benchmark (1 conversation, 16 turns, 3 recall questions)", config.data_dir / "advanced_long_context.json"),
    )

    for title, dataset_path in suites:
        conversations = load_conversations(dataset_path)
        rows: list[BenchmarkRow] = []
        for agent_name, agent_cls in (("Baseline", BaselineAgent), ("Advanced", AdvancedAgent)):
            with tempfile.TemporaryDirectory() as tmp_dir:
                suite_config = replace(config, state_dir=Path(tmp_dir), live_mode=False)
                agent = agent_cls(suite_config, force_offline=True)
                rows.append(run_agent_benchmark(agent_name, agent, conversations, suite_config))
        print(f"### {title}")
        print(format_rows(rows))
        print()


if __name__ == "__main__":
    main()
