from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import unicodedata

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import CompactMemoryManager, UserProfileStore, extract_profile_updates_with_confidence


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def make_config(tmp_path: Path):
    """Build an isolated offline config pointing state to `tmp_path` with low compact threshold."""

    root = Path(__file__).resolve().parents[3]
    base = load_config(root)
    state_dir = tmp_path / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    return replace(
        base,
        state_dir=state_dir,
        compact_threshold_tokens=80,
        compact_keep_messages=2,
        live_mode=False,
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """Verify `User.md` can be created, updated, edited once, and isolated per user."""

    store = UserProfileStore(tmp_path / "profiles")
    assert store.read_text("alice") == ""
    assert store.file_size("alice") == 0

    path = store.write_text("alice", "# User\n- Nơi ở: Cần Thơ và Cần Thơ\n")
    assert path.exists()
    assert store.file_size("alice") > 0

    changed = store.edit_text("alice", "Cần Thơ", "Đà Lạt")
    assert changed is True
    assert store.read_text("alice") == "# User\n- Nơi ở: Đà Lạt và Cần Thơ\n"

    assert store.edit_text("alice", "Không Tồn Tại", "X") is False
    assert store.read_text("bob") == ""


def test_compact_trigger(tmp_path: Path) -> None:
    """Verify long threads trigger compaction while preserving recent messages and prior facts."""

    manager = CompactMemoryManager(threshold_tokens=80, keep_messages=2)
    manager.append("t1", "user", "Mình tên là Minh Tuấn.")
    for idx in range(10):
        manager.append("t1", "user", ("Lịch sử hội thoại kỹ thuật dài dòng. " * 12) + str(idx))

    ctx = manager.context("t1")
    assert manager.compaction_count("t1") >= 1
    assert ctx["compactions"] == manager.compaction_count("t1")
    assert len(ctx["messages"]) == 2
    assert ctx["messages"][-1]["content"].endswith("9")
    assert "minh tuấn" in _norm(ctx["summary"])


def test_cross_session_recall(tmp_path: Path) -> None:
    """Verify Advanced recalls across threads/instances while Baseline forgets across threads."""

    cfg = make_config(tmp_path)
    base = BaselineAgent(cfg, force_offline=True)
    adv = AdvancedAgent(cfg, force_offline=True)

    base.reply("linh", "sess-1", "Mình tên là Linh. Mình đang sống ở Cần Thơ.")
    adv.reply("linh", "sess-1", "Mình tên là Linh. Mình đang sống ở Cần Thơ.")

    # Same thread works for Baseline
    same_thread = _norm(base.reply("linh", "sess-1", "Mình tên gì và ở đâu?")["response"])
    assert "linh" in same_thread and "cần thơ" in same_thread

    # Fresh thread forgets for Baseline
    fresh_base = _norm(base.reply("linh", "sess-2", "Mình tên gì và ở đâu?")["response"])
    assert "linh" not in fresh_base and "cần thơ" not in fresh_base

    # Restarted Advanced instance recalls from persisted User.md
    restarted = AdvancedAgent(cfg, force_offline=True)
    fresh_adv = _norm(restarted.reply("linh", "sess-2", "Mình tên gì và ở đâu?")["response"])
    assert "linh" in fresh_adv and "cần thơ" in fresh_adv


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """Compare cumulative prompt tokens processed of Baseline vs Advanced on a long thread."""

    cfg = make_config(tmp_path)
    base = BaselineAgent(cfg, force_offline=True)
    adv = AdvancedAgent(cfg, force_offline=True)

    for idx in range(28):
        turn = ("Phân tích thiết kế memory agent và tối ưu context dài. " * 10) + str(idx)
        base.reply("reader_x", "long-thread", turn)
        adv.reply("reader_x", "long-thread", turn)

    assert adv.compaction_count("long-thread") > 0
    assert base.compaction_count("long-thread") == 0
    assert 0 < adv.prompt_token_usage("long-thread") < base.prompt_token_usage("long-thread")


def test_out_of_dataset_correction_and_noise(tmp_path: Path) -> None:
    """Verify unseen names/cities/jobs handle corrections and reject meeting/joke noise."""

    cfg = make_config(tmp_path)
    agent = AdvancedAgent(cfg, force_offline=True)

    agent.reply("unseen_u", "t1", "Mình tên là Thảo Nhi. Mình đang sống ở Cần Thơ. Mình làm kỹ sư dữ liệu.")
    agent.reply("unseen_u", "t1", "Mình không còn ở Cần Thơ, giờ mình chuyển sang sống ở Đà Lạt.")
    agent.reply("unseen_u", "t1", "Hải Phòng chỉ là nơi đi họp, mình không sống ở đó.")
    agent.reply("unseen_u", "t1", "Ca sĩ chỉ là câu đùa, nghề của mình vẫn là kỹ sư dữ liệu.")
    agent.reply("unseen_u", "t1", "Mình có sống ở Cần Thơ không?")

    restarted = AdvancedAgent(cfg, force_offline=True)
    answer = _norm(restarted.reply("unseen_u", "t2", "Mình tên gì, đang ở đâu và làm nghề gì?")["response"])
    assert "thảo nhi" in answer and "đà lạt" in answer and "kỹ sư dữ liệu" in answer
    assert "cần thơ" not in answer and "hải phòng" not in answer and "ca sĩ" not in answer


def test_bonus_confidence_threshold_filtering(tmp_path: Path) -> None:
    """Bonus B1: verify confidence threshold filters tentative facts while accepting assertions."""

    tentative = "Có lẽ mình sẽ chuyển sang sống ở Vũng Tàu."
    scored = extract_profile_updates_with_confidence(tentative)
    assert "location" in scored and scored["location"][1] < 0.7

    strict_cfg = replace(make_config(tmp_path / "strict"), confidence_threshold=0.7)
    lax_cfg = replace(make_config(tmp_path / "lax"), confidence_threshold=0.3)

    strict_agent = AdvancedAgent(strict_cfg, force_offline=True)
    lax_agent = AdvancedAgent(lax_cfg, force_offline=True)

    strict_agent.reply("u1", "t1", "Mình đang sống ở Quy Nhơn.")
    strict_agent.reply("u1", "t1", tentative)
    lax_agent.reply("u1", "t1", "Mình đang sống ở Quy Nhơn.")
    lax_agent.reply("u1", "t1", tentative)

    strict_ans = _norm(strict_agent.reply("u1", "t2", "Hiện tại mình đang ở đâu?")["response"])
    lax_ans = _norm(lax_agent.reply("u1", "t2", "Hiện tại mình đang ở đâu?")["response"])
    assert "quy nhơn" in strict_ans and "vũng tàu" not in strict_ans
    assert "vũng tàu" in lax_ans


def test_bonus_memory_decay_controlled(tmp_path: Path) -> None:
    """Bonus B2: verify stale low-frequency facts decay while pinned and reinforced facts survive."""

    store = UserProfileStore(tmp_path / "profiles")
    store.upsert_facts("u_decay", {"name": "Hoàng Nam", "location": "Huế", "favorite_food": "bún bò"}, step=1)
    store.upsert_facts("u_decay", {"location": "Huế"}, step=8)

    removed = store.apply_decay("u_decay", current_step=10, max_age_steps=5, min_mentions=2, pinned_fields=("name",))
    facts = store.facts("u_decay")

    assert removed == ["favorite_food"]
    assert facts == {"name": "Hoàng Nam", "location": "Huế"}
