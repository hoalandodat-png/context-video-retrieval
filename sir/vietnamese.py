"""Xử lý ngôn ngữ tiếng Việt, tách chuỗi N >= 2 sự kiện thời gian và dựng truy vấn FTS5.

Bao gồm:
1. Chuẩn hóa Unicode NFC, gấp không dấu NFD + `đ/Đ -> d`.
2. Tách âm tiết + sinh bigram nối gạch dưới (`bến_thành`, `sổ_xanh`) cho SQLite FTS5.
3. Sinh biểu thức FTS5 dạng `OR` an toàn (loại hư từ đầu câu để thẻ OCR ngắn không trượt 0 kết quả).
4. Nhận diện 5 mẫu cấu trúc thời gian tiếng Việt và tổng quát hóa đệ quy cho `k >= 2` sự kiện.
5. Phân tích dấu hiệu ngữ cảnh câu hỏi (CAIR / CONQUER) để điều chỉnh trọng số kênh RRF.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
import unicodedata


TOKENIZER_ID = "vi-syllable-bigram-v2"

_WORD_RE = re.compile(r"[0-9a-zA-ZÀ-ỹđĐ]+", re.UNICODE)
_NUMBER_CODE_RE = re.compile(r"\b[a-z]{0,4}\d+[a-z0-9]*(?:-[a-z0-9]+)*\b", re.UNICODE)
_QUOTED_RE = re.compile(r"[\"'“”‘’]([^\"'“”‘’]{1,80})[\"'“”‘’]")
_UPPER_ACRONYM_RE = re.compile(r"\b[A-ZÀÁẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬĐÈÉẺẼẸÊẾỀỂỄỆÌÍỈĨỊÒÓỎÕỌÔỐỒỔỖỘƠỚỜỞỠỢÙÚỦŨỤƯỨỪỬỮỰỲÝỶỸỴ]{2,}\b")

# Hư từ mở đầu câu truy vấn tự nhiên không xuất hiện trên thẻ chữ OCR hay lời thoại ngắn
LEADING_QUERY_STOPWORDS: frozenset[str] = frozenset(
    {
        "tìm",
        "tim",
        "đoạn",
        "doan",
        "cảnh",
        "canh",
        "video",
        "clip",
        "khúc",
        "khuc",
        "phần",
        "phan",
        "lúc",
        "luc",
        "khi",
        "có",
        "co",
        "hiện",
        "hien",
        "xuất",
        "xuat",
        "chữ",
        "chu",
        "thẻ",
        "the",
        "biển",
        "bien",
        "bảng",
        "bang",
        "người",
        "nguoi",
        "quay",
    }
)

CONTENT_FILLER_STOPWORDS: frozenset[str] = frozenset(
    {
        "tìm",
        "đoạn",
        "cảnh",
        "video",
        "clip",
        "lúc",
        "khi",
        "có",
        "với",
        "của",
        "trong",
        "trên",
        "dưới",
        "đang",
        "được",
        "rằng",
        "là",
        "và",
        "thì",
    }
)

SPEECH_CUE_WORDS: frozenset[str] = frozenset(
    {
        "nói",
        "nhắc",
        "đọc",
        "thông_báo",
        "hướng_dẫn",
        "giải_thích",
        "hỏi",
        "trả_lời",
        "thoại",
        "giọng",
        "kể",
        "báo",
    }
)

OCR_CUE_WORDS: frozenset[str] = frozenset(
    {
        "chữ",
        "thẻ",
        "nhãn",
        "biển",
        "bảng",
        "màn_hình",
        "tiêu_đề",
        "mã",
        "số",
        "ghi",
        "in",
    }
)


def normalize_nfc_lower(text: str) -> str:
    """Chuẩn hóa NFC và hạ chữ thường (dùng cho cả SigLIP 2 và bước tách âm tiết)."""
    return unicodedata.normalize("NFC", text).strip().lower()


def fold_vietnamese_ascii(text: str) -> str:
    """Tách dấu NFD và đổi tường minh `đ/Đ -> d` cho cột phụ `tokens_ascii`."""
    nfc = unicodedata.normalize("NFC", text).lower()
    nfc = nfc.replace("đ", "d").replace("Đ", "d")
    nfd = unicodedata.normalize("NFD", nfc)
    without_marks = "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")
    return unicodedata.normalize("NFC", without_marks)


def is_unaccented(text: str) -> bool:
    """Dấu ngoặc cong và dấu gạch dài không phải là dấu tiếng Việt."""
    return text.isascii() or fold_vietnamese_ascii(text) == unicodedata.normalize("NFC", text).lower()


_ASCII_SPEECH = frozenset(map(fold_vietnamese_ascii, SPEECH_CUE_WORDS))
_ASCII_OCR = frozenset(map(fold_vietnamese_ascii, OCR_CUE_WORDS))
# Giữ các từ đa nghĩa thường gặp trong mô tả hình ảnh như cửa, cờ, lá.
_ASCII_FILLERS = frozenset(map(fold_vietnamese_ascii, CONTENT_FILLER_STOPWORDS)) - {"cua", "co", "la"}


def extract_syllables(text: str) -> list[str]:
    """Tách danh sách âm tiết chuẩn hóa NFC chữ thường."""
    norm = normalize_nfc_lower(text)
    return [m.group(0) for m in _WORD_RE.finditer(norm)]


def tokenize_with_bigrams(text: str) -> tuple[str, str]:
    """Sinh chuỗi `tokens_nfc` và `tokens_ascii` gồm cả âm tiết đơn và bigram nối gạch dưới.

    Ví dụ: `"Ga Bến Thành"` ->
      - `tokens_nfc`:   `"ga bến thành ga_bến bến_thành"`
      - `tokens_ascii`: `"ga ben thanh ga_ben ben_thanh"`
    """
    syl_nfc = extract_syllables(text)
    if not syl_nfc:
        return "", ""
    syl_ascii = [fold_vietnamese_ascii(tok) for tok in syl_nfc]
    bigrams_nfc = [f"{syl_nfc[i]}_{syl_nfc[i + 1]}" for i in range(len(syl_nfc) - 1)]
    bigrams_ascii = [f"{syl_ascii[i]}_{syl_ascii[i + 1]}" for i in range(len(syl_ascii) - 1)]
    return " ".join(syl_nfc + bigrams_nfc), " ".join(syl_ascii + bigrams_ascii)


def extract_content_syllables(query: str) -> list[str]:
    """Lược bỏ hư từ mở đầu câu hỏi và từ đệm chức năng, giữ lại từ khóa nội dung."""
    syllables = extract_syllables(query)
    idx = 0
    while idx < len(syllables) and syllables[idx] in LEADING_QUERY_STOPWORDS:
        idx += 1
    trimmed = syllables[idx:] if idx < len(syllables) else syllables
    fillers = _ASCII_FILLERS if is_unaccented(query) else CONTENT_FILLER_STOPWORDS
    content = [t for t in trimmed if t not in fillers]
    return content if content else syllables


def extract_number_or_code_tokens(query: str) -> list[str]:
    """Giữ nguyên thứ tự và số lần lặp trong mã có gạch nối, ví dụ 9-1-1 khác 1-9-1."""
    norm = fold_vietnamese_ascii(query)
    return sorted({m.group(0) for m in _NUMBER_CODE_RE.finditer(norm)})


def build_fts5_or_query(query: str) -> str:
    """Chuyển câu truy vấn tự nhiên thành biểu thức FTS5 `OR` an toàn trên cả 2 cột NFC và ASCII.

    Khắc phục triệt để lỗi toán tử `AND` mặc định của SQLite FTS5 làm kênh OCR trả về 0 kết quả.
    """
    content_nfc = extract_content_syllables(query)
    if not content_nfc:
        return ""
    content_ascii = [fold_vietnamese_ascii(t) for t in content_nfc]
    bigrams_nfc = [f"{content_nfc[i]}_{content_nfc[i + 1]}" for i in range(len(content_nfc) - 1)]
    bigrams_ascii = [
        f"{content_ascii[i]}_{content_ascii[i + 1]}" for i in range(len(content_ascii) - 1)
    ]

    seen: set[str] = set()
    terms: list[str] = []
    # Đưa bigram lên trước rồi tới âm tiết đơn (cả có dấu và không dấu)
    for tok in bigrams_nfc + bigrams_ascii + content_nfc + content_ascii:
        clean = tok.strip("_ ")
        if clean and clean not in seen:
            seen.add(clean)
            terms.append(f'"{clean}"')
    return " OR ".join(terms)


# Mẫu câu thứ tự thời gian tiếng Việt (chuỗi k >= 2 sự kiện)

_PAT1_SAU_KHI_HEAD = re.compile(
    r"^\s*sau\s+khi\s+(.+?)\s*(?:,\s*(?:thì|rồi)\s+|,\s+|\s+(?:thì|rồi)\s+)(.+?)\s*$",
    re.IGNORECASE | re.UNICODE,
)
_PAT2_TRUOC_KHI_HEAD = re.compile(
    r"^\s*trước\s+khi\s+(.+?)\s*(?:,\s*thì\s+|,\s+|\s+thì\s+)(.+?)\s*$",
    re.IGNORECASE | re.UNICODE,
)
_PAT3_A_TRUOC_KHI_B = re.compile(
    r"^\s*(.+?)\s+trước\s+khi\s+(.+?)\s*$",
    re.IGNORECASE | re.UNICODE,
)
_PAT4_B_SAU_KHI_A = re.compile(
    r"^\s*(.+?)\s+sau\s+khi\s+(.+?)\s*$",
    re.IGNORECASE | re.UNICODE,
)
_PAT5_SEQ_CHAIN = re.compile(
    r"\s*(?:,\s*)?\b(?:xong\s+rồi|rồi\s+mới|rồi\s+tiếp\s+tục|rồi|sau\s+đó|tiếp\s+theo)\b\s*",
    re.IGNORECASE | re.UNICODE,
)
_LEADING_SEARCH_VERB = re.compile(
    r"^\s*(?:hãy\s+)?(?:tìm\s+)?(?:đoạn\s+|cảnh\s+|video\s+|khúc\s+|lúc\s+)+(?:người\s+quay\s+|người\s+đó\s+)?",
    re.IGNORECASE | re.UNICODE,
)
_SEARCH_REQUEST = re.compile(
    r"^\s*(?:hãy\s+)?tìm\s+(?:(?:đoạn|khúc)\s+(?:(?:video|clip)\s+)?|(?:video|clip)\s+)",
    re.IGNORECASE,
)


def _match_query(pattern: re.Pattern[str], text: str) -> re.Pattern[str]:
    """Chỉ dùng cú pháp không dấu khi toàn bộ câu viết không dấu, tránh nhầm 'rơi' với 'rồi'."""
    if is_unaccented(text):
        return re.compile(fold_vietnamese_ascii(pattern.pattern), pattern.flags)
    return pattern


def semantic_query_text(text: str) -> str:
    """Bỏ lời yêu cầu rõ ràng trước khi mã hóa, giữ các cụm mô tả như 'cảnh sát'."""
    content = _match_query(_SEARCH_REQUEST, text).sub("", text).strip()
    return content if extract_syllables(content) else text


def _clean_clause(text: str) -> str:
    cleaned = unicodedata.normalize("NFC", text).strip(" ,.;:!?\"'“”")
    return cleaned


def parse_ordered_clauses(query: str) -> list[str]:
    """Tách câu truy vấn thành danh sách các mệnh đề theo đúng trình tự thời gian `[E_1, E_2, ..., E_k]`.

    Hỗ trợ đủ 5 mẫu cú pháp tiếng Việt (đảm bảo không bao giờ gán ngược A/B khi trạng ngữ đứng đầu câu)
    và đệ quy tự nhiên cho chuỗi `k >= 2` sự kiện nối tiếp (`A rồi B rồi C`).
    Trả về `[query]` (độ dài 1) nếu là câu truy vấn đơn sự kiện.
    """
    raw = unicodedata.normalize("NFC", query).strip().rstrip(".!?")
    # Bóc tiền tố "Tìm đoạn..." nếu đứng trước "sau khi / trước khi" để nhận diện đúng mẫu đầu câu
    stripped_prefix = _match_query(_LEADING_SEARCH_VERB, raw).sub("", raw).strip()

    for candidate in (raw, stripped_prefix):
        # Mẫu 1: "Sau khi <A>, (thì|rồi) <B>" -> A trước B
        m1 = _match_query(_PAT1_SAU_KHI_HEAD, candidate).match(candidate)
        if m1:
            a, b = _clean_clause(m1.group(1)), _clean_clause(m1.group(2))
            if a and b:
                return parse_ordered_clauses(a) + parse_ordered_clauses(b)

        # Mẫu 2: "Trước khi <B>, (thì) <A>" -> A trước B (đảo vị trí vế!)
        m2 = _match_query(_PAT2_TRUOC_KHI_HEAD, candidate).match(candidate)
        if m2:
            b, a = _clean_clause(m2.group(1)), _clean_clause(m2.group(2))
            if a and b:
                return parse_ordered_clauses(a) + parse_ordered_clauses(b)

    # Mẫu 3: "<A> trước khi <B>" -> A trước B
    m3 = _match_query(_PAT3_A_TRUOC_KHI_B, stripped_prefix).match(stripped_prefix)
    if m3 and not stripped_prefix.lower().startswith(("trước khi ", "truoc khi ")):
        a, b = _clean_clause(m3.group(1)), _clean_clause(m3.group(2))
        if a and b:
            return parse_ordered_clauses(a) + parse_ordered_clauses(b)

    # Mẫu 4: "<B> sau khi <A>" -> A trước B (đảo vị trí vế!)
    m4 = _match_query(_PAT4_B_SAU_KHI_A, stripped_prefix).match(stripped_prefix)
    if m4 and not stripped_prefix.lower().startswith("sau khi "):
        b, a = _clean_clause(m4.group(1)), _clean_clause(m4.group(2))
        if a and b:
            return parse_ordered_clauses(a) + parse_ordered_clauses(b)

    # Mẫu 5: Chuỗi k >= 2 sự kiện "<E1> (rồi | xong rồi | sau đó | tiếp theo) <E2> [rồi <E3>...]"
    parts = [_clean_clause(p) for p in _match_query(_PAT5_SEQ_CHAIN, stripped_prefix).split(stripped_prefix)]
    parts = [p for p in parts if len(extract_syllables(p)) >= 1]
    if len(parts) >= 2:
        return parts

    return [_clean_clause(raw)]


@dataclass(frozen=True)
class QueryContextProfile:
    """Hồ sơ ngữ cảnh câu hỏi (CAIR / CONQUER) điều phối trọng số kênh RRF."""

    alpha_image: float
    alpha_asr: float
    alpha_ocr: float
    has_quotes_or_codes: bool
    has_speech_cue: bool
    has_ocr_cue: bool


def infer_query_context_weights(
    query: str,
    base_image: float = 2.0,
    base_asr: float = 1.0,
    base_ocr: float = 1.0,
) -> QueryContextProfile:
    """Suy luận trọng số kênh thích ứng từ dấu hiệu ngữ cảnh ngay trên câu hỏi tiếng Việt."""
    nfc_tokens_str, _ = tokenize_with_bigrams(query)
    tok_set = set(nfc_tokens_str.split())

    has_quotes = bool(_QUOTED_RE.search(query))
    # Bỏ chữ cái đầu câu khi xét cụm IN HOA (vd: "SỮA NGÔ", "ĐỀ SỐ 12", "BẾN THÀNH")
    tail_text = query[1:] if len(query) > 1 else ""
    # Cả câu dài viết hoa là một kiểu gõ. Cụm ngắn viết hoa vẫn có thể là nhãn trên hình.
    has_upper = bool(_UPPER_ACRONYM_RE.search(tail_text)) and (
        not query.isupper() or len(extract_syllables(query)) <= 4
    )
    has_numbers = bool(extract_number_or_code_tokens(query))
    has_quotes_or_codes = has_quotes or has_upper or has_numbers

    plain = is_unaccented(query)
    has_speech = bool(tok_set & (_ASCII_SPEECH if plain else SPEECH_CUE_WORDS))
    has_ocr = bool(tok_set & (_ASCII_OCR if plain else OCR_CUE_WORDS)) or has_quotes or has_upper

    if has_ocr and not has_speech:
        return QueryContextProfile(
            alpha_image=1.1,
            alpha_asr=0.8,
            alpha_ocr=2.4,
            has_quotes_or_codes=has_quotes_or_codes,
            has_speech_cue=has_speech,
            has_ocr_cue=has_ocr,
        )
    if has_speech and not has_ocr:
        return QueryContextProfile(
            alpha_image=1.1,
            alpha_asr=2.4,
            alpha_ocr=0.8,
            has_quotes_or_codes=has_quotes_or_codes,
            has_speech_cue=has_speech,
            has_ocr_cue=has_ocr,
        )
    if has_numbers:
        return QueryContextProfile(
            alpha_image=1.4,
            alpha_asr=1.6,
            alpha_ocr=2.0,
            has_quotes_or_codes=has_quotes_or_codes,
            has_speech_cue=has_speech,
            has_ocr_cue=has_ocr,
        )
    return QueryContextProfile(
        alpha_image=base_image,
        alpha_asr=base_asr,
        alpha_ocr=base_ocr,
        has_quotes_or_codes=has_quotes_or_codes,
        has_speech_cue=has_speech,
        has_ocr_cue=has_ocr,
    )
