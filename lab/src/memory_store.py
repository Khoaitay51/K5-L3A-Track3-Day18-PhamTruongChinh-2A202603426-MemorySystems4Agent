from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from pathlib import Path
import re

from config import DEFAULT_CONFIDENCE_THRESHOLD
from vi_text import find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}

_LABEL_TO_KEY = {normalize_text(label).casefold(): key for key, label in PROFILE_FIELDS.items()}
_MULTI_VALUE_FIELDS = {"interests", "response_style"}
_UNSAFE_USER_PATTERN = re.compile(r"[\\/:]|\.\.|\x00")
_SAFE_ASCII_USER_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")

_QUESTION_MARKERS = (
    "phải không",
    "có phải",
    "là gì",
    "ở đâu",
    "tên gì",
    "làm nghề gì",
    "nuôi con gì",
    "như thế nào",
    "đâu mới là",
    "có biết",
    "nhắc lại giúp",
    "nhắc lại tên",
    "tóm tắt ngắn về mình",
)
_HEDGE_MARKERS = (
    "có thể mình sẽ",
    "có thể sẽ",
    "đang cân nhắc",
    "chưa chắc",
    "có lẽ",
    "hình như",
    "dự định sẽ",
    "tạm đoán",
    "chắc là",
)
_META_SKIP_MARKERS = (
    "như ví dụ cũ",
    "đừng lấy nó làm",
    "đừng nói ",
    "vì đó là thông tin cũ",
    "giống case nghề nghiệp",
)
_LOCATION_NOISE_MARKERS = (
    "chỉ là nơi",
    "đi họp",
    "bay ra họp",
    "công tác",
    "du lịch",
    "ghé qua",
    "không còn ở",
    "không sống ở",
    "không phải nơi ở",
    "chưa chuyển đi đâu",
    "lúc đầu mình nói",
    "trước đó có nhắc",
)
_PROFESSION_NOISE_MARKERS = (
    "câu đùa",
    "đùa với",
    "hay là chuyển sang",
    "không còn làm",
    "không còn là",
)
_NON_JOB_HEADS = {
    "việc",
    "gì",
    "sạch",
    "thêm",
    "đúng",
    "sai",
    "benchmark",
    "test",
    "quen",
    "gọn",
    "tốt",
    "hơn",
    "lại",
    "rõ",
    "nổi",
    "sao",
    "chậm",
    "nghiệp",
    "cũ",
    "mới",
}
_DRINK_KEYWORDS = ("cà phê", "trà", "nước", "sinh tố", "matcha", "latte", "espresso", "bạc xỉu")
_FOOD_KEYWORDS = ("mì", "phở", "bún", "cơm", "bánh", "cháo", "lẩu", "gà", "cá", "nem", "hủ tiếu")
_DRINK_PATTERN = re.compile(r"(?<!\w)(?:" + "|".join(re.escape(w) for w in _DRINK_KEYWORDS) + r")(?!\w)", re.IGNORECASE)
_FOOD_PATTERN = re.compile(r"(?<!\w)(?:" + "|".join(re.escape(w) for w in _FOOD_KEYWORDS) + r")(?!\w)", re.IGNORECASE)
_STYLE_CUE_WORDS = (
    "trả lời",
    "giải thích",
    "câu trả lời",
    "style",
    "bullet",
    "ví dụ thực",
    "trade-off",
    "ngắn gọn",
    "rõ ý",
    "cấu trúc",
    "định lượng",
)


def estimate_tokens(text: str) -> int:
    """Estimate token count deterministically from normalized character length."""

    cleaned = (text or "").strip()
    if not cleaned:
        return 0
    return max(1, (len(cleaned) + 3) // 4)


@dataclass
class UserProfileStore:
    """Persistent Markdown profile storage (`User.md`) isolated per user."""

    root_dir: Path
    _fact_meta: dict[str, dict[str, dict[str, int]]] = field(default_factory=dict, repr=False)

    def path_for(self, user_id: str) -> Path:
        """Map a user ID to a safe `User.md` path strictly inside `root_dir`."""

        if not isinstance(user_id, str):
            raise ValueError("user_id must be a string.")
        raw = user_id.strip()
        if not raw or raw in {".", ".."} or raw.startswith(".") or _UNSAFE_USER_PATTERN.search(raw):
            raise ValueError(f"Unsafe user_id: {user_id!r}")

        if _SAFE_ASCII_USER_PATTERN.fullmatch(raw):
            safe_id = raw
        else:
            ascii_slug = re.sub(r"[^A-Za-z0-9._-]+", "-", normalize_text(raw)).strip(".-") or "user"
            digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:8]
            safe_id = f"{ascii_slug}-{digest}"

        root_resolved = self.root_dir.resolve()
        candidate = self.root_dir / safe_id / "User.md"
        if not candidate.resolve().is_relative_to(root_resolved):
            raise ValueError(f"Profile path escapes root_dir for user_id: {user_id!r}")
        return candidate

    def read_text(self, user_id: str) -> str:
        """Return `User.md` content or empty string if the profile does not exist."""

        path = self.path_for(user_id)
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        """Write `User.md` to disk creating parent directories as needed."""

        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        """Replace the first occurrence of `search_text` in `User.md`."""

        if not search_text:
            return False
        current = self.read_text(user_id)
        if not current or search_text not in current:
            return False
        updated = current.replace(search_text, replacement, 1)
        self.write_text(user_id, updated)
        return True

    def file_size(self, user_id: str) -> int:
        """Return current `User.md` size in bytes (0 if missing)."""

        path = self.path_for(user_id)
        if not path.exists():
            return 0
        return path.stat().st_size

    def facts(self, user_id: str) -> dict[str, str]:
        """Parse persisted facts from `User.md` into `{field_key: value}`."""

        text = self.read_text(user_id)
        if not text:
            return {}
        parsed: dict[str, str] = {}
        for line in text.splitlines():
            match = re.match(r"^\s*-\s+\*\*(.+?)\*\*:\s*(.+?)\s*$", line)
            if not match:
                continue
            raw_label, raw_value = normalize_text(match.group(1)), normalize_text(match.group(2))
            if not raw_value:
                continue
            key = _LABEL_TO_KEY.get(raw_label.casefold(), raw_label)
            parsed[key] = raw_value
        return parsed

    def _render_markdown(self, user_id: str, profile_facts: dict[str, str]) -> str:
        lines = [f"# User Profile: {normalize_text(user_id)}", ""]
        ordered_keys = [k for k in PROFILE_FIELDS if k in profile_facts]
        extra_keys = [k for k in profile_facts if k not in PROFILE_FIELDS]
        for key in [*ordered_keys, *extra_keys]:
            label = PROFILE_FIELDS.get(key, key)
            lines.append(f"- **{label}**: {profile_facts[key]}")
        return "\n".join(lines) + "\n"

    def upsert_facts(self, user_id: str, updates: dict[str, str], *, step: int | None = None) -> Path | None:
        """Merge extracted updates into `User.md`, returning the path if written."""

        if not updates:
            return None
        current = self.facts(user_id)
        changed = False
        user_meta = self._fact_meta.setdefault(user_id, {})

        for key, raw_value in updates.items():
            value = normalize_text(raw_value)
            if not value:
                continue
            if key in _MULTI_VALUE_FIELDS and key in current:
                merged = _merge_list_values(current[key], value)
            else:
                merged = value

            meta = user_meta.setdefault(key, {"mentions": 0, "last_step": 0})
            meta["mentions"] += 1
            if step is not None:
                meta["last_step"] = step

            if current.get(key) != merged:
                current[key] = merged
                changed = True

        path = self.path_for(user_id)
        if changed or not path.exists():
            return self.write_text(user_id, self._render_markdown(user_id, current))
        return path

    def apply_decay(
        self,
        user_id: str,
        current_step: int,
        max_age_steps: int,
        min_mentions: int = 2,
        pinned_fields: tuple[str, ...] = ("name",),
    ) -> list[str]:
        """Controlled memory decay (Bonus B2): prune stale low-frequency non-pinned facts."""

        current = self.facts(user_id)
        if not current:
            return []
        user_meta = self._fact_meta.get(user_id, {})
        removed: list[str] = []
        for key in list(current.keys()):
            if key in pinned_fields:
                continue
            meta = user_meta.get(key)
            if not meta:
                continue
            age = current_step - meta.get("last_step", 0)
            if age > max_age_steps and meta.get("mentions", 0) < min_mentions:
                del current[key]
                removed.append(key)
        if removed:
            self.write_text(user_id, self._render_markdown(user_id, current))
        return removed


def _merge_list_values(existing: str, incoming: str) -> str:
    items: list[str] = []
    seen: set[str] = set()
    for chunk in re.split(r"\s*[;,]\s*", f"{existing}, {incoming}"):
        cleaned = normalize_text(chunk)
        if not cleaned:
            continue
        folded = cleaned.casefold()
        if folded not in seen:
            seen.add(folded)
            items.append(cleaned)
    return ", ".join(items)


def _is_question(sentence: str) -> bool:
    stripped = sentence.strip()
    if stripped.endswith(("?", "？")):
        return True
    folded = stripped.casefold()
    if any(marker in folded for marker in _QUESTION_MARKERS):
        return True
    if re.search(r"\b(?:có|còn)\s+.*\bkhông\b", folded) and not re.search(
        r"\bkhông\s+(?:còn|lấy|nói|nên)\b", folded
    ):
        return True
    return False


def _split_clauses(sentence: str) -> list[str]:
    parts = re.split(r"\s*(?:,|;|\bnhưng\b|\bchứ\b|\btuy nhiên\b|\bdù\b)\s*", sentence, flags=re.IGNORECASE)
    return [normalize_text(p) for p in parts if normalize_text(p)]


def _clean_phrase(text: str) -> str:
    cleaned = normalize_text(text).strip(" .,:;\"'()[]")
    cleaned = re.sub(
        r"\s+(?:nhé|ạ|nha|nữa|đâu|hiện tại|không đổi|thôi|rồi|cả)\s*$",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    return cleaned.strip(" .,:;")


def _extract_name_from_clause(clause: str) -> str | None:
    folded = clause.casefold()
    if any(pet_word in folded for pet_word in ("corgi", "thú cưng", "bé ", "con ", "chó", "mèo")):
        return None
    patterns = (
        r"(?:mình|tôi|em)\s+tên\s+(?:là\s+)?(.+)",
        r"tên\s+(?:của\s+)?(?:mình|tôi)\s+(?:là\s+)?(.+)",
        r"(?:thứ nhất|nhắc lại[^:]*):\s*tên\s+(?:là\s+)?(.+)",
        r"^tên\s+(?:là\s+)?([A-ZÀ-Ỹ][\wÀ-ỹ]*(?:\s+[A-ZÀ-Ỹ][\wÀ-ỹ]*){0,3})",
    )
    for pattern in patterns:
        match = re.search(pattern, clause, flags=re.IGNORECASE)
        if not match:
            continue
        candidate = match.group(1)
        candidate = re.split(
            r"\s+(?:và|hiện|đang|làm|ở|sống|thích|nhé)\b",
            candidate,
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0]
        candidate = _clean_phrase(candidate)
        if candidate and len(candidate) <= 50 and "gì" not in candidate.casefold():
            return candidate
    return None


def _extract_location_from_clause(clause: str) -> str | None:
    folded = clause.casefold()
    if any(marker in folded for marker in _LOCATION_NOISE_MARKERS):
        return None

    # Explicit "từ <old> sang <new>" location correction
    corr_match = re.search(
        r"(?:nơi ở|địa điểm|chỗ ở|cập nhật)[^.!?]*\btừ\s+.+?\bsang\s+(.+)",
        clause,
        flags=re.IGNORECASE,
    )
    if corr_match:
        target = corr_match.group(1)
        locs = find_known_locations(target)
        if locs:
            return locs[-1][0]
        prop = re.search(r"([A-ZÀ-Ỹ][\wÀ-ỹ]*(?:\s+[A-ZÀ-Ỹ][\wÀ-ỹ]*){0,3})", target)
        if prop:
            return _clean_phrase(prop.group(1))

    residence_cue = re.search(
        r"(?:đang\s+sống\s+ở|sống\s+ở|chuyển\s+sang(?:\s+sống)?\s+ở|đang\s+ở|vẫn\s+ở|hiện\s+ở|mình\s+ở|làm\s+việc\s+ở|nơi\s+ở(?:\s+hiện\s+tại)?(?:\s+của\s+mình)?\s+là)\s+(.+)",
        clause,
        flags=re.IGNORECASE,
    )
    if not residence_cue:
        return None

    tail = residence_cue.group(1)
    locs = find_known_locations(tail)
    if locs:
        return locs[0][0]

    # Fallback for unseen cities/countries outside KNOWN_LOCATIONS
    fallback = re.match(r"([A-ZÀ-Ỹ][\wÀ-ỹ]*(?:\s+[A-ZÀ-Ỹ][\wÀ-ỹ]*){0,3})", tail)
    if fallback:
        candidate = _clean_phrase(fallback.group(1))
        if candidate and candidate.casefold() not in {"quán", "nhà", "công", "team"}:
            return candidate
    return None


def _extract_profession_from_clause(clause: str) -> str | None:
    folded = clause.casefold()
    if any(marker in folded for marker in _PROFESSION_NOISE_MARKERS):
        return None
    if re.search(r"chuyển\s+sang\s+(?:sống\s+)?ở\b", folded):
        return None

    patterns = (
        r"(?:giờ\s+|hiện\s+)?chuyển\s+sang\s+(?:làm\s+)?(.+)",
        r"nghề(?:\s+nghiệp)?(?:\s+hiện\s+tại|\s+của\s+mình)?\s+(?:vẫn\s+là|hiện\s+là|là)\s+(.+)",
        r"(?:hiện\s+)?(?:đang\s+|vẫn\s+)?làm\s+(?:nghề\s+|công\s+việc\s+)?(.+)",
        r"(?:^|:\s*)nghề\s+([A-Za-zÀ-ỹ0-9][A-Za-zÀ-ỹ0-9\s/_-]{1,40})",
    )
    for pattern in patterns:
        match = re.search(pattern, clause, flags=re.IGNORECASE)
        if not match:
            continue
        raw = match.group(1)
        raw = re.split(
            r"\s+(?:cho|ở|tại|với|để|vì|nữa|nhé|không đổi|nên)\b",
            raw,
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0]
        candidate = _clean_phrase(raw)
        if not candidate or len(candidate) > 60:
            continue
        first_word = candidate.split()[0].casefold()
        if first_word in _NON_JOB_HEADS:
            continue
        if "quán cà phê" in candidate.casefold() or "câu hỏi" in candidate.casefold():
            continue
        return candidate
    return None


def _extract_style_from_sentence(sentence: str) -> str | None:
    folded = sentence.casefold()
    has_style_cue = any(cue in folded for cue in _STYLE_CUE_WORDS)
    has_pref_cue = any(
        pref in folded
        for pref in (
            "mình muốn",
            "hãy ",
            "mình thích",
            "ưu tiên",
            "style",
            "đừng lan man",
            "khi giải thích",
            "khi phải so sánh",
            "nhấn vào",
            "nên nói rõ",
        )
    )
    if not (has_style_cue and has_pref_cue):
        return None

    descriptors: list[str] = []
    bullet_match = re.search(r"(\d+\s*bullet(?:\s+ngắn)?)", folded)
    if bullet_match:
        descriptors.append(bullet_match.group(1))
    elif "bullet ngắn" in folded:
        descriptors.append("bullet ngắn")
    elif "bullet" in folded:
        descriptors.append("bullet")

    if "ngắn gọn" in folded or "câu trả lời ngắn" in folded or "giữ câu trả lời gọn" in folded or "đừng lan man" in folded:
        descriptors.append("ngắn gọn")
    if "rõ ý" in folded:
        descriptors.append("rõ ý")
    if "có cấu trúc" in folded:
        descriptors.append("có cấu trúc")
    if "ví dụ thực chiến" in folded:
        descriptors.append("có ví dụ thực chiến")
    elif "ví dụ thực tế" in folded:
        descriptors.append("có ví dụ thực tế")
    if "trade-off" in folded:
        descriptors.append("so sánh trade-off")
    if "định lượng" in folded:
        descriptors.append("có phần định lượng")

    if descriptors:
        return ", ".join(dict.fromkeys(descriptors))

    # Fallback only for explicit unseen concrete style directives (e.g. "trả lời bằng tiếng Anh")
    tail = re.search(
        r"(?:trả lời|giải thích)\s+((?:bằng|theo\s+kiểu|dạng|chi\s+tiết|từng\s+bước|dễ\s+hiểu)[^.!?\n,;]+)",
        sentence,
        flags=re.IGNORECASE,
    )
    if tail:
        return _clean_phrase(tail.group(1))
    return None


def _extract_interests_and_consumables(text: str) -> dict[str, str]:
    found: dict[str, str] = {}
    folded = text.casefold()

    drink_match = re.search(r"đồ uống yêu thích(?:\s+của\s+mình)?\s+(?:vẫn\s+)?là\s+([^,.!?\n]+)", text, flags=re.IGNORECASE)
    if drink_match:
        found["favorite_drink"] = _clean_phrase(drink_match.group(1))
    else:
        drink_verb = re.search(r"(?:mình\s+)?(?:vẫn|hay|thích)\s+uống\s+([^,.!?\n]+)", text, flags=re.IGNORECASE)
        if drink_verb:
            drink_val = re.split(
                r"\s+(?:nhưng|chứ|mà|vì|như cũ|mỗi ngày|buổi)\b",
                drink_verb.group(1),
                maxsplit=1,
                flags=re.IGNORECASE,
            )[0]
            drink_val = _clean_phrase(drink_val)
            if drink_val:
                found["favorite_drink"] = drink_val

    food_match = re.search(r"món\s+(?:ăn\s+)?(?:yêu thích|ruột)(?:\s+của\s+mình)?\s+(?:vẫn\s+)?là\s+([^,.!?\n]+)", text, flags=re.IGNORECASE)
    if food_match:
        found["favorite_food"] = _clean_phrase(food_match.group(1))
    else:
        food_verb = re.search(r"(?:mình\s+)?thích\s+ăn\s+([^,.!?\n]+)|ăn\s+([^,.!?\n]+?)\s+và\s+thấy\s+đúng\s+là\s+món\s+ruột", text, flags=re.IGNORECASE)
        if food_verb:
            val = _clean_phrase(food_verb.group(1) or food_verb.group(2) or "")
            if val:
                found["favorite_food"] = val

    pet_match = re.search(r"(?:mình\s+)?(?:đang\s+)?nuôi\s+(?:một\s+)?(?:bé|con|chú|em)?\s*([^,.!?\n]+)|thú cưng(?:\s+của\s+mình)?\s+là\s+([^,.!?\n]+)", text, flags=re.IGNORECASE)
    if pet_match:
        pet_val = _clean_phrase(pet_match.group(1) or pet_match.group(2) or "")
        if pet_val:
            found["pet"] = pet_val

    # Technical interests & list items (evaluated before comma splitting so lists stay intact)
    interest_match = re.search(
        r"(?:quan tâm(?:\s+nhiều)?\s+(?:đến|tới)|(?:dài hạn:\s*)?(?:mình\s+)?(?:vẫn\s+)?thích)\s+([^.!?\n;]+)",
        text,
        flags=re.IGNORECASE,
    )
    if interest_match:
        raw_list = re.split(
            r"\s+(?:vì|nhưng|chứ|nên|để|khi)\b",
            interest_match.group(1),
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0]
        raw_folded = raw_list.casefold()
        if not any(skip in raw_folded for skip in ("cách giải thích", "câu trả lời", "tin này", "kiểu ", "hơn là", "ăn ")):
            tech_items: list[str] = []
            for part in re.split(r"\s*(?:,|và)\s*", raw_list):
                item = _clean_phrase(part)
                if not item or len(item) > 50:
                    continue
                item_folded = item.casefold()
                if _DRINK_PATTERN.search(item_folded):
                    found.setdefault("favorite_drink", item)
                elif _FOOD_PATTERN.search(item_folded):
                    found.setdefault("favorite_food", item)
                elif not any(sw in item_folded for sw in ("bullet", "ví dụ", "trả lời", "ngắn gọn", "cấu trúc")):
                    tech_items.append(item)
            if tech_items:
                found["interests"] = ", ".join(tech_items)
    elif "liên quan nhiều tới" in folded:
        rel_match = re.search(r"liên quan nhiều tới\s+([^.!?\n;]+)", text, flags=re.IGNORECASE)
        if rel_match:
            items = [_clean_phrase(p) for p in re.split(r"\s*(?:,|và)\s*", rel_match.group(1)) if _clean_phrase(p)]
            if items:
                found["interests"] = ", ".join(items)

    return found


def extract_profile_updates_with_confidence(message: str) -> dict[str, tuple[str, float]]:
    """Extract candidate profile updates alongside confidence scores in `[0.0, 1.0]`."""

    normalized = normalize_text(message)
    if not normalized:
        return {}

    updates: dict[str, tuple[str, float]] = {}
    for sentence in split_sentences(normalized):
        if _is_question(sentence):
            continue
        s_folded = sentence.casefold()
        if any(marker in s_folded for marker in _META_SKIP_MARKERS):
            continue

        is_hedged = any(marker in s_folded for marker in _HEDGE_MARKERS)
        base_conf = 0.45 if is_hedged else 0.90

        style = _extract_style_from_sentence(sentence)
        if style:
            if "response_style" in updates:
                merged_style = _merge_list_values(updates["response_style"][0], style)
                updates["response_style"] = (merged_style, max(updates["response_style"][1], base_conf))
            else:
                updates["response_style"] = (style, base_conf)

        for key, val in _extract_interests_and_consumables(sentence).items():
            if key == "interests" and "interests" in updates:
                merged_int = _merge_list_values(updates["interests"][0], val)
                updates["interests"] = (merged_int, max(updates["interests"][1], base_conf))
            else:
                updates[key] = (val, base_conf)

        for clause in _split_clauses(sentence):
            name = _extract_name_from_clause(clause)
            if name:
                updates["name"] = (name, base_conf)

            location = _extract_location_from_clause(clause)
            if location:
                loc_conf = (
                    0.95
                    if (not is_hedged and any(k in clause.casefold() for k in ("chuyển sang", "đính chính", "cập nhật", "thực ra")))
                    else base_conf
                )
                updates["location"] = (location, loc_conf)

            profession = _extract_profession_from_clause(clause)
            if profession:
                prof_conf = (
                    0.95
                    if (not is_hedged and any(k in clause.casefold() for k in ("chuyển sang", "đính chính", "vẫn là")))
                    else base_conf
                )
                updates["profession"] = (profession, prof_conf)

    return updates


def extract_profile_updates(
    message: str,
    min_confidence: float = DEFAULT_CONFIDENCE_THRESHOLD,
) -> dict[str, str]:
    """Convert raw user text into stable profile facts filtered by `min_confidence`."""

    scored = extract_profile_updates_with_confidence(message)
    return {key: value for key, (value, conf) in scored.items() if conf >= min_confidence}


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Create a compact summary preserving pinned stable facts and recent context gist."""

    pinned_facts: dict[str, str] = {}
    snippets: list[str] = []
    seen_snippets: set[str] = set()

    for msg in messages:
        role = (msg.get("role") or "user").strip()
        content = normalize_text(msg.get("content") or "")
        if not content:
            continue

        if role == "summary":
            for line in content.splitlines():
                fact_match = re.match(r"^\s*-\s+\[Fact\]\s+([^:]+):\s*(.+?)\s*$", line)
                if fact_match:
                    pinned_facts[normalize_text(fact_match.group(1))] = normalize_text(fact_match.group(2))
                elif line.strip().startswith("- "):
                    item = normalize_text(line.strip()[2:])
                    if item and item.casefold() not in seen_snippets:
                        seen_snippets.add(item.casefold())
                        snippets.append(item)
            continue

        if role == "user":
            extracted = extract_profile_updates(content)
            for key, val in extracted.items():
                label = PROFILE_FIELDS.get(key, key)
                pinned_facts[label] = val

        # Skip boilerplate assistant acknowledgments in compact summary
        if role == "assistant" and len(content) < 60 and content.startswith("Mình đã "):
            continue

        short = content if len(content) <= 96 else content[:93].rstrip() + "..."
        tagged = f"{role}: {short}"
        if tagged.casefold() not in seen_snippets:
            seen_snippets.add(tagged.casefold())
            snippets.append(tagged)

    lines: list[str] = []
    for label, val in pinned_facts.items():
        lines.append(f"- [Fact] {label}: {val}")

    remaining_budget = max(1, max_items)
    for item in snippets[-remaining_budget:]:
        lines.append(f"- {item}")

    return "\n".join(lines)


@dataclass
class CompactMemoryManager:
    """Compact memory manager keeping recent messages in full and summarizing older turns."""

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def _entry(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            self.state[thread_id] = {"messages": [], "summary": "", "compactions": 0}
        return self.state[thread_id]

    def append(self, thread_id: str, role: str, content: str) -> None:
        """Append a message to `thread_id` and compact older history when exceeding threshold."""

        entry = self._entry(thread_id)
        messages: list[dict[str, str]] = entry["messages"]  # type: ignore[assignment]
        messages.append({"role": role, "content": content})

        summary_text: str = entry["summary"]  # type: ignore[assignment]
        total_tokens = estimate_tokens(summary_text) + sum(estimate_tokens(m["content"]) for m in messages)

        if total_tokens > self.threshold_tokens and len(messages) > max(0, self.keep_messages):
            if self.keep_messages > 0:
                older = messages[:-self.keep_messages]
                recent = messages[-self.keep_messages :]
            else:
                older = list(messages)
                recent = []

            if older:
                to_summarize: list[dict[str, str]] = []
                if summary_text.strip():
                    to_summarize.append({"role": "summary", "content": summary_text})
                to_summarize.extend(older)
                entry["summary"] = summarize_messages(to_summarize)
                entry["messages"] = recent
                entry["compactions"] = int(entry["compactions"]) + 1  # type: ignore[arg-type]

    def context(self, thread_id: str) -> dict[str, object]:
        """Return a snapshot of `{messages, summary, compactions}` for `thread_id`."""

        entry = self.state.get(thread_id)
        if not entry:
            return {"messages": [], "summary": "", "compactions": 0}
        return {
            "messages": [dict(m) for m in entry["messages"]],  # type: ignore[index]
            "summary": str(entry["summary"]),
            "compactions": int(entry["compactions"]),  # type: ignore[arg-type]
        }

    def compaction_count(self, thread_id: str) -> int:
        """Return how many compactions occurred on `thread_id`."""

        entry = self.state.get(thread_id)
        if not entry:
            return 0
        return int(entry["compactions"])  # type: ignore[arg-type]


_RECALL_FIELD_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("name", ("tên", "là ai")),
    ("location", ("ở đâu", "nơi ở", "đang sống", "đang ở", "sống ở", "còn ở")),
    ("profession", ("nghề", "làm gì", "công việc")),
    ("response_style", ("style", "kiểu trả lời", "cách trả lời")),
    ("interests", ("mối quan tâm", "quan tâm")),
    ("favorite_drink", ("đồ uống",)),
    ("favorite_food", ("món ăn",)),
    ("pet", ("nuôi con gì", "con gì", "thú cưng", "nuôi gì")),
)


def detect_requested_fields(message: str) -> list[str]:
    """Identify which profile fields a recall question is asking about."""

    folded = normalize_text(message).casefold()
    requested: list[str] = []
    for field_key, cues in _RECALL_FIELD_PATTERNS:
        if any(cue in folded for cue in cues):
            requested.append(field_key)
    return requested


def format_recall_answer(message: str, facts: dict[str, str]) -> str | None:
    """Build a deterministic recall answer from current active `facts`, or None if unavailable."""

    if not facts:
        return None

    folded = normalize_text(message).casefold()
    is_question = _is_question(normalize_text(message)) or any(
        cue in folded for cue in ("nhắc lại", "tóm tắt", "cho mình biết", "hãy nhắc")
    )
    if not is_question:
        return None

    requested = detect_requested_fields(message)
    if not requested:
        if any(cue in folded for cue in ("nhớ gì", "tóm tắt", "nhắc lại", "biết gì")):
            requested = [k for k in PROFILE_FIELDS if k in facts]
        else:
            return None

    available = [k for k in requested if k in facts and facts[k]]
    if not available:
        return None

    lines = [f"- {PROFILE_FIELDS.get(k, k)}: {facts[k]}" for k in available]
    if "3 bullet" in facts.get("response_style", "").casefold() and len(lines) < 3:
        lines.append("- Ghi chú: Chỉ trả lời theo thông tin hiện hành trong hồ sơ.")
    return "\n".join(lines)

