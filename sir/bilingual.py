"""Hỗ trợ truy vấn song ngữ Việt–Anh: nhận diện ngôn ngữ, tách thứ tự, số đếm và cầu từ vựng."""

from __future__ import annotations

from functools import lru_cache
import logging
import re
import unicodedata
from typing import Literal

QueryLang = Literal["vi", "en", "mixed"]

_LOG = logging.getLogger(__name__)
_WORD_RE = re.compile(r"[A-Za-zÀ-ỹđĐ]+", re.UNICODE)
_VN_DIACRITIC_RE = re.compile(r"[àáảãạăắằẳẵặâấầẩẫậđèéẻẽẹêếềểễệìíỉĩịòóỏõọôốồổỗộơớờởỡợùúủũụưứừửữựỳýỷỹỵ]", re.IGNORECASE)

# Tập từ tiếng Anh đặc trưng (loại bỏ các từ trùng hình với âm tiết tiếng Việt không dấu như an/in/no/so/to/do/go/me/he/be/man/can/ban/van/son/long/song/ban/may/nam/hay/tay)
_STRONG_EN_WORDS: frozenset[str] = frozenset(
    {
        "the", "and", "with", "from", "for", "into", "over", "under", "about", "where", "when",
        "while", "which", "what", "that", "this", "these", "those", "their", "there", "here",
        "after", "before", "then", "next", "followed", "during", "between", "through", "without",
        "find", "search", "show", "scene", "segment", "moment", "clip", "footage", "frame",
        "woman", "women", "people", "person", "crowd", "officer", "officers", "police", "doctor",
        "driver", "student", "teacher", "speaker", "host", "guest", "reporter", "tourist", "tourists",
        "hand", "hands", "wash", "washing", "soap", "water", "clean", "cleaning", "mask", "gloves",
        "boat", "boats", "ship", "train", "car", "cars", "bus", "motorbike", "street", "road", "bridge",
        "market", "shop", "store", "office", "post", "desk", "counter", "table", "chair", "room",
        "museum", "heritage", "temple", "festival", "parade", "ceremony", "palanquin", "flag",
        "eclipse", "solar", "moon", "sun", "sky", "cloud", "storm", "flood", "rain", "weather", "climate",
        "map", "satellite", "history", "ancient", "rome", "malaysia", "prime", "minister",
        "speech", "speaking", "speaks", "talking", "talks", "says", "saying", "explains", "explaining",
        "mentions", "announces", "interview", "presentation", "lecture", "discussion", "question",
        "sign", "banner", "board", "title", "subtitle", "caption", "text", "card", "label", "screen",
        "slide", "chart", "graph", "dashboard", "export", "import", "login", "logout", "button",
        "click", "clicking", "open", "opening", "close", "closing", "scroll", "typing", "upload",
        "download", "settings", "menu", "panel", "window", "notebook", "paper", "yellow", "blue", "red",
        "green", "white", "black", "wearing", "holding", "walking", "running", "sitting", "standing",
        "driving", "pouring", "reading", "writing", "showing", "pointing", "smiling", "raising",
        "license", "document", "documents", "application", "service", "services", "emergency", "call",
        "number", "code", "phone", "address", "fee", "fine", "traffic", "pension", "salary", "money",
        "evacuation", "evacuating", "rescue", "behind", "front", "night", "morning", "evening",
        "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety", "hundred",
        "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen",
    }
)

# Các âm tiết tiếng Việt không dấu đặc trưng không trùng từ tiếng Anh thông dụng
_STRONG_VI_ASCII: frozenset[str] = frozenset(
    {
        "nguoi", "canh", "doan", "khong", "trong", "nhung", "buu", "dien", "giao", "thong",
        "truoc", "chuyen", "giay", "phep", "duong", "thuyen", "khach", "lich", "thoi", "tiet",
        "nuoc", "phong", "benh", "dich", "luong", "trinh", "hoat", "dong", "trung", "binh",
        "tiep", "nhan", "phat", "bieu", "huong", "giai", "thich", "manh", "hinh", "bang",
        "bien", "nhac", "thoai", "ngay", "thang", "muoi", "chuc", "tram", "trieu", "nghin",
        "kieu", "doan", "vung", "mien", "nhat", "thuc", "luoi", "liem", "tang", "quay",
        "cung", "duoc", "dang", "nhieu", "chiec", "cuon", "giua", "duoi", "tren", "ngoai",
        "khuc", "phan", "tinh", "thanh", "huyen", "phuong", "lang", "rung", "bien", "suoi",
        "chong", "tranh", "khuyen", "khoa", "truong", "viec", "lam", "xong", "roi", "sau",
        "cua", "cho", "voi", "nhu", "khi", "luc", "nay", "kia", "day", "vao", "qua",
    }
)

_EN_ONLY_CHARS = frozenset("fjwz")
_EN_SUFFIXES = ("ing", "tion", "sion", "ment", "ness", "able", "ible", "ward", "less", "iful", "ized", "ised")
_EN_SPEECH_CUES: frozenset[str] = frozenset(
    {
        "says", "saying", "speaks", "speaking", "talks", "talking", "explains", "explaining",
        "mentions", "mentioning", "announces", "speech", "interview", "narrator", "voice", "asks",
    }
)
_EN_OCR_CUES: frozenset[str] = frozenset(
    {
        "sign", "banner", "board", "title", "subtitle", "caption", "text", "card", "label",
        "screen", "slide", "code", "number", "written", "printed", "headline",
    }
)

# Bảng đối chiếu từ vựng cốt lõi Anh -> Việt để hỗ trợ nhánh FTS5 khi tìm bằng tiếng Anh trên kho tiếng Việt
_EN_TO_VI_GLOSSARY: tuple[tuple[str, str], ...] = (
    ("driver license", "giấy phép lái xe"),
    ("driving license", "giấy phép lái xe"),
    ("driver's license", "giấy phép lái xe"),
    ("central post office", "bưu điện trung tâm"),
    ("post office", "bưu điện"),
    ("hand washing", "rửa tay"),
    ("washing hands", "rửa tay"),
    ("wash hands", "rửa tay"),
    ("solar eclipse", "nhật thực"),
    ("prime minister", "thủ tướng"),
    ("heritage museum", "bảo tàng di sản"),
    ("traffic fine", "tiền phạt giao thông"),
    ("ancient rome", "la mã cổ đại"),
    ("climate zone", "vùng khí hậu"),
    ("climate zones", "vùng khí hậu"),
    ("tropical monsoon", "nhiệt đới gió mùa"),
    ("public service", "thủ tục hành chính"),
    ("administrative procedure", "thủ tục hành chính"),
    ("police officer", "cảnh sát"),
    ("airport security", "an ninh sân bay"),
    ("gender equality", "bình đẳng giới"),
    ("global collaboration", "hợp tác toàn cầu"),
    ("vietnamese", "người việt"),
    ("renewal", "cấp đổi"),
    ("submarine", "tàu ngầm"),
    ("architecture", "kiến trúc"),
    ("tropical", "nhiệt đới"),
    ("monsoon", "gió mùa"),
    ("disease", "dịch bệnh"),
    ("prevent", "phòng chống"),
    ("safely", "an toàn"),
    ("eyes", "mắt"),
    ("emergency", "khẩn cấp"),
    ("evacuation", "sơ tán"),
    ("evacuating", "sơ tán"),
    ("museum", "bảo tàng"),
    ("heritage", "di sản"),
    ("eclipse", "nhật thực"),
    ("festival", "lễ hội"),
    ("palanquin", "kiệu"),
    ("climate", "khí hậu"),
    ("weather", "thời tiết"),
    ("satellite", "vệ tinh"),
    ("pension", "lương hưu"),
    ("market", "chợ"),
    ("shopping", "mua sắm"),
    ("soap", "xà phòng"),
    ("water", "nước"),
    ("boat", "thuyền"),
    ("boats", "thuyền"),
    ("storm", "bão"),
    ("flood", "lũ lụt"),
    ("flooding", "lũ lụt"),
    ("police", "cảnh sát"),
    ("doctor", "bác sĩ"),
    ("hospital", "bệnh viện"),
    ("tourist", "khách du lịch"),
    ("tourists", "khách du lịch"),
    ("notebook", "sổ"),
    ("yellow paper", "giấy vàng"),
    ("ship", "tàu"),
    ("temple", "đền"),
    ("ceremony", "nghi lễ"),
    ("parade", "diễu hành"),
    ("gloves", "găng tay"),
    ("seafood", "hải sản"),
    ("street", "đường"),
    ("motorbike", "xe máy"),
    ("fundraising", "gây quỹ"),
    ("globalization", "toàn cầu hóa"),
    ("education", "giáo dục"),
    ("girls", "trẻ em gái"),
    ("community", "cộng đồng"),
    ("school", "trường học"),
    ("trust", "lòng tin"),
    ("collaboration", "hợp tác"),
    ("conflicts", "xung đột"),
    ("polarization", "phân cực"),
    ("firearms", "súng vũ khí"),
    ("drugs", "ma túy"),
    ("ridesharing", "đi chung xe"),
    ("citadel", "thành cổ"),
    ("river", "sông"),
)

# Bảng đối chiếu Việt (ASCII không dấu) -> Anh ngắn gọn cho nhánh FTS5 song ngữ
_VI_TO_EN_GLOSSARY: tuple[tuple[str, str], ...] = (
    ("di chung xe", "uber cars"),
    ("ket xe", "cars"),
    ("binh dang gioi", "gender equality"),
    ("tre em gai", "girls"),
    ("tu duy phan bien", "critical thinking"),
    ("giao duc", "education"),
    ("toan cau hoa", "globalization"),
    ("cach tiep can moi", "differently"),
    ("xay dung truong hoc", "built school"),
    ("xay truong", "built school"),
    ("truong hoc", "school"),
    ("cong dong", "community"),
    ("long tin", "trust"),
    ("hop tac toan cau", "global collaboration"),
    ("hop tac", "collaboration"),
    ("xung dot", "conflicts"),
    ("phan cuc", "polarization"),
    ("an ninh san bay", "tsa security"),
    ("san bay", "tsa airport"),
    ("thu giu", "confiscating"),
    ("vu khi", "firearms"),
    ("ma tuy", "drugs"),
    ("canh sat bien", "coast guard"),
    ("bien phong", "border"),
    ("rua tay", "washing hands"),
    ("xa phong", "soap"),
    ("nhat thuc", "solar eclipse"),
    ("khi hau", "climate"),
    ("nhiet doi", "tropical"),
    ("gio mua", "monsoon"),
    ("buu dien", "post office"),
    ("giay phep lai xe", "driver license"),
    ("lu lut", "flood"),
    ("tau ngam", "submarine"),
    ("bao tang", "museum"),
    ("hai san", "seafood"),
    ("le hoi", "festival"),
    ("kien truc", "architecture"),
)

_EN_STEM_EXPANSIONS: dict[str, str] = {
    "building": "built build",
    "built": "build building",
    "washing": "wash",
    "driving": "drive",
    "evacuating": "evacuate evacuation",
    "confiscating": "confiscate confiscated",
    "rethinking": "think globalization",
    "speaking": "speak says",
    "explaining": "explain",
    "ridesharing": "uber cars",
    "carpooling": "uber pool cars",
    "schools": "school",
    "cars": "car",
    "girls": "girl",
    "officers": "officer",
    "firearms": "firearm gun",
    "drugs": "drug",
    "tourists": "tourist",
    "flooding": "flood",
}


def is_english_token(word: str) -> bool:
    """Kiểm tra một từ đơn thuần Latin có phải từ tiếng Anh cần bảo vệ khỏi bộ thêm dấu tiếng Việt không."""
    w = word.strip().lower()
    if not w or not w.isascii() or not w.isalpha():
        return False
    if w in _STRONG_VI_ASCII:
        return False
    if w in _STRONG_EN_WORDS:
        return True
    if any(ch in _EN_ONLY_CHARS for ch in w):
        return True
    if len(w) >= 6 and w.endswith(_EN_SUFFIXES):
        return True
    if len(w) >= 4 and re.search(r"(?:sh|wh|ck|ght|tch|dge|str|spr|scr|thr|spl)", w):
        return True
    return False


def detect_query_language(text: str) -> QueryLang:
    """Phân loại ngôn ngữ câu truy vấn (`vi`, `en`, hoặc `mixed`) tốc độ tức thì (0 MB VRAM)."""
    nfc = unicodedata.normalize("NFC", text).strip()
    if not nfc:
        return "vi"

    words = [m.group(0) for m in _WORD_RE.finditer(nfc)]
    alpha_words = [w for w in words if len(w) >= 2]
    if not alpha_words:
        return "vi"

    has_vn_marks = bool(_VN_DIACRITIC_RE.search(nfc))
    en_hits = sum(1 for w in alpha_words if w.isascii() and not w.isupper() and is_english_token(w))
    if not en_hits:
        # Cho phép nhận diện câu tiếng Anh viết hoa toàn bộ (vd "SOLAR ECLIPSE")
        if nfc.isupper() and not has_vn_marks:
            en_hits = sum(1 for w in alpha_words if is_english_token(w))

    if has_vn_marks:
        if en_hits >= 2 or (en_hits >= 1 and len(alpha_words) <= 6):
            return "mixed"
        return "vi"

    vi_hits = sum(1 for w in alpha_words if w.lower() in _STRONG_VI_ASCII)
    if en_hits == 0:
        return "vi"
    if vi_hits == 0:
        return "en"
    # Cả hai ngôn ngữ đều xuất hiện trong câu không dấu
    if en_hits >= 2 and vi_hits >= 2:
        return "mixed"
    if en_hits > vi_hits and en_hits >= 2:
        return "en" if vi_hits == 0 else "mixed"
    if vi_hits >= 2 and en_hits == 1:
        # Câu tiếng Việt không dấu dài có 1 từ mượn/tên riêng (vd "damrey", "video") -> ưu tiên giữ 'vi' hoặc 'mixed'
        # Trả 'mixed' để bảo vệ riêng từ tiếng Anh đó khỏi bị thêm dấu sai, trong khi các từ Việt vẫn được khôi phục dấu
        return "mixed"
    return "mixed"


# --- Chuẩn hóa số viết bằng chữ tiếng Anh (>= 10) ---
_EN_UNITS: dict[str, int] = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9,
}
_EN_TEENS: dict[str, int] = {
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
_EN_TENS: dict[str, int] = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}


def extract_english_spoken_numbers(text: str) -> set[str]:
    """Chuẩn hóa số đọc bằng chữ tiếng Anh >= 10 (vd 'twenty five' -> '25', 'two hundred ten' -> '210')."""
    lang = detect_query_language(text)
    norm = re.sub(r"[-]+", " ", text.lower())
    toks = [m.group(0) for m in re.finditer(r"[a-z]+", norm)]
    out: set[str] = set()
    n = len(toks)
    i = 0

    def _sub100(pos: int, *, allow_bare_ten: bool = False) -> tuple[int, int]:
        if pos >= n:
            return 0, pos
        w = toks[pos]
        if w in _EN_TEENS:
            # Tránh nhầm 'tên' viết không dấu ('ten') trong câu tiếng Việt thành số 10
            if w == "ten" and not allow_bare_ten and lang != "en":
                return 0, pos
            return _EN_TEENS[w], pos + 1
        if w in _EN_TENS:
            val = _EN_TENS[w]
            if pos + 1 < n and toks[pos + 1] in _EN_UNITS:
                return val + _EN_UNITS[toks[pos + 1]], pos + 2
            return val, pos + 1
        return 0, pos

    while i < n:
        if toks[i] in _EN_UNITS and i + 1 < n and toks[i + 1] == "hundred":
            val = _EN_UNITS[toks[i]] * 100
            j = i + 2
            if j < n and toks[j] == "and":
                j += 1
            sub, j2 = _sub100(j, allow_bare_ten=True)
            if j2 > j:
                val += sub
                j = j2
            elif j < n and toks[j] in _EN_UNITS:
                val += _EN_UNITS[toks[j]]
                j += 1
            out.add(str(val))
            i = j
            continue

        sub, j = _sub100(i)
        if j > i:
            out.add(str(sub))
            i = j
            continue
        i += 1
    return out


# --- Tách mệnh đề thời gian tiếng Anh (After/Before/Then/Followed by) ---
_EN_LEADING_REQ = re.compile(
    r"^\s*(?:please\s+)?(?:find|show|search(?:\s+for)?)\s+(?:the\s+|a\s+)?(?:video\s+|clip\s+|scene\s+|segment\s+|moment\s+)?(?:where\s+|when\s+|of\s+)?",
    re.IGNORECASE,
)
_EN_PAT1_AFTER_HEAD = re.compile(r"^\s*after\s+(.+?)\s*(?:,\s*(?:then\s+)?|\s+then\s+)(.+?)\s*$", re.IGNORECASE)
_EN_PAT2_BEFORE_HEAD = re.compile(r"^\s*before\s+(.+?)\s*,\s*(.+?)\s*$", re.IGNORECASE)
_EN_PAT3_A_BEFORE_B = re.compile(r"^\s*(.+?)\s+before\s+(.+?)\s*$", re.IGNORECASE)
_EN_PAT4_B_AFTER_A = re.compile(r"^\s*(.+?)\s+after\s+(.+?)\s*$", re.IGNORECASE)
_EN_PAT5_SEQ = re.compile(
    r"\s*(?:,\s*)?\b(?:and\s+then|followed\s+by|then|next)\b\s*",
    re.IGNORECASE,
)
_EN_CONNECTOR_HINT = re.compile(r"\b(?:after|before|then|followed\s+by)\b", re.IGNORECASE)


_EN_NON_EVENT_HEADS = (
    "but ", "and ", "or ", "so ", "yet ", "however ", "because ", "though ", "although ",
)


def _clean_en(s: str) -> str:
    return unicodedata.normalize("NFC", s).strip(" ,.;:!?\"'“”")


def _is_en_event_clause(s: str) -> bool:
    low = s.lower()
    if len(low.split()) < 2:
        return False
    return not any(low.startswith(h) for h in _EN_NON_EVENT_HEADS)


def parse_english_ordered_clauses(query: str) -> list[str] | None:
    """Tách chuỗi mệnh đề theo thứ tự thời gian tiếng Anh; trả `None` nếu không có liên từ tiếng Anh."""
    raw = unicodedata.normalize("NFC", query).strip().rstrip(".!?")
    if not _EN_CONNECTOR_HINT.search(raw):
        return None
    stripped = _EN_LEADING_REQ.sub("", raw).strip()

    for cand in (raw, stripped):
        m1 = _EN_PAT1_AFTER_HEAD.match(cand)
        if m1:
            a, b = _clean_en(m1.group(1)), _clean_en(m1.group(2))
            if _is_en_event_clause(a) and _is_en_event_clause(b):
                return (parse_english_ordered_clauses(a) or [a]) + (parse_english_ordered_clauses(b) or [b])
        m2 = _EN_PAT2_BEFORE_HEAD.match(cand)
        if m2:
            b, a = _clean_en(m2.group(1)), _clean_en(m2.group(2))
            if _is_en_event_clause(a) and _is_en_event_clause(b):
                return (parse_english_ordered_clauses(a) or [a]) + (parse_english_ordered_clauses(b) or [b])

    m3 = _EN_PAT3_A_BEFORE_B.match(stripped)
    if m3 and not stripped.lower().startswith("before "):
        a, b = _clean_en(m3.group(1)), _clean_en(m3.group(2))
        if _is_en_event_clause(a) and _is_en_event_clause(b):
            return (parse_english_ordered_clauses(a) or [a]) + (parse_english_ordered_clauses(b) or [b])

    m4 = _EN_PAT4_B_AFTER_A.match(stripped)
    if m4 and not stripped.lower().startswith("after "):
        b, a = _clean_en(m4.group(1)), _clean_en(m4.group(2))
        if _is_en_event_clause(a) and _is_en_event_clause(b):
            return (parse_english_ordered_clauses(a) or [a]) + (parse_english_ordered_clauses(b) or [b])

    parts = [_clean_en(p) for p in _EN_PAT5_SEQ.split(stripped)]
    parts = [p for p in parts if len(p) >= 2]
    if len(parts) >= 2:
        return parts
    return None


def english_cues(tokens_ascii: set[str]) -> tuple[bool, bool]:
    """Trả về `(has_en_speech_cue, has_en_ocr_cue)` cho trọng số kênh thích ứng CAIR."""
    return bool(tokens_ascii & _EN_SPEECH_CUES), bool(tokens_ascii & _EN_OCR_CUES)


@lru_cache(maxsize=2)
def _load_local_opus_mt(model_id: str):
    """Tải mô hình dịch cục bộ `Helsinki-NLP/opus-mt-en-vi` (CC-BY-4.0) CHỈ khi thư mục cache đã có sẵn trên đĩa."""
    from pathlib import Path
    import os

    hf_home = Path(os.environ.get("HF_HOME") or (Path.home() / ".cache" / "huggingface"))
    repo_dir = hf_home / "hub" / f"models--{model_id.replace('/', '--')}"
    if not repo_dir.is_dir():
        return None
    try:
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
        mdl = AutoModelForSeq2SeqLM.from_pretrained(model_id, local_files_only=True)
        mdl.eval()
        return tok, mdl
    except Exception:
        return None


def translate_en_to_vi_offline(text: str) -> str:
    """Chuyển từ khóa/cụm tiếng Anh sang tiếng Việt phục vụ mở rộng truy vấn FTS5 ngoại tuyến.

    Ưu tiên dùng từ điển cụm miền cục bộ (0 ms, 0 MB VRAM); nếu máy đã cài sẵn cache
    `Helsinki-NLP/opus-mt-en-vi` thì tự động dùng để dịch đầy đủ hơn mà không tải mạng.
    """
    low = " ".join(text.lower().split())
    matched_vi: list[str] = []
    for en_phrase, vi_phrase in _EN_TO_VI_GLOSSARY:
        if re.search(rf"\b{re.escape(en_phrase)}\b", low):
            if vi_phrase not in matched_vi:
                matched_vi.append(vi_phrase)

    mt_pair = _load_local_opus_mt("Helsinki-NLP/opus-mt-en-vi")
    if mt_pair is not None:
        try:
            import torch

            tok, mdl = mt_pair
            batch = tok([text], return_tensors="pt", truncation=True, max_length=128)
            with torch.no_grad():
                gen = mdl.generate(**batch, max_new_tokens=96)
            vi_mt = tok.decode(gen[0], skip_special_tokens=True).strip()
            if vi_mt:
                return f"{vi_mt} {' '.join(matched_vi)}".strip()
        except Exception as exc:
            _LOG.debug("Bỏ qua opus-mt-en-vi cục bộ: %s", exc)

    return " ".join(matched_vi)


def translate_vi_to_en_offline(text: str) -> str:
    """Chuyển cụm từ khóa tiếng Việt (có dấu hoặc không dấu) sang từ khóa tiếng Anh cho nhánh FTS5 song ngữ."""
    decomposed = unicodedata.normalize("NFD", text.replace("đ", "d").replace("Đ", "D"))
    ascii_low = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn").lower()
    ascii_low = " ".join(re.findall(r"[a-z0-9]+", ascii_low))
    if not ascii_low:
        return ""
    matched_en: list[str] = []
    for vi_phrase, en_phrase in _VI_TO_EN_GLOSSARY:
        if re.search(rf"\b{re.escape(vi_phrase)}\b", ascii_low):
            for tok in en_phrase.split():
                if tok not in matched_en:
                    matched_en.append(tok)
    return " ".join(matched_en).strip()


def expand_english_fts_variants(text: str) -> str:
    """Bổ sung dạng gốc/bất quy tắc nhẹ cho từ khóa tiếng Anh để SQLite FTS5 không trượt vì chia thì hoặc số nhiều."""
    toks = re.findall(r"[A-Za-z0-9'-]+", text)
    extras: list[str] = []
    seen = {t.lower() for t in toks}
    for tok in toks:
        exp = _EN_STEM_EXPANSIONS.get(tok.lower())
        if exp:
            for e_tok in exp.split():
                if e_tok not in seen:
                    seen.add(e_tok)
                    extras.append(e_tok)
    return f"{text} {' '.join(extras)}".strip() if extras else text
