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

from sir.bilingual import (
    detect_query_language,
    english_cues,
    extract_english_spoken_numbers,
    parse_english_ordered_clauses,
)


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
        "màn",
        "man",
        "hình",
        "hinh",
        "dòng",
        "dong",
        "tiêu",
        "tieu",
        "phụ",
        "phu",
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
        "nhận_xét",
        "chia_sẻ",
        "phát_biểu",
        "cho_biết",
        "khuyên",
        "tâm_sự",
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


_VN_LEAD_DIGITS_NFC: dict[str, int] = {
    "một": 1, "hai": 2, "ba": 3, "bốn": 4, "năm": 5,
    "sáu": 6, "bảy": 7, "bẩy": 7, "tám": 8, "chín": 9,
}
_VN_LEAD_DIGITS_ASCII: dict[str, int] = {
    "mot": 1, "hai": 2, "ba": 3, "bon": 4, "nam": 5,
    "sau": 6, "bay": 7, "tam": 8, "chin": 9,
}
_VN_UNIT_DIGITS_NFC: dict[str, int] = {
    **_VN_LEAD_DIGITS_NFC,
    "mốt": 1, "tư": 4, "lăm": 5, "nhăm": 5,
}
_VN_UNIT_DIGITS_ASCII: dict[str, int] = {
    **_VN_LEAD_DIGITS_ASCII,
    "tu": 4, "lam": 5, "nham": 5,
}
_CALENDAR_PREFIXES: frozenset[str] = frozenset({"tháng", "thang", "mùng", "mung", "thứ", "thu"})


def _extract_spoken_compound_numbers(text: str) -> set[str]:
    """Chuẩn hóa cụm số đếm tiếng Việt ghép (>= 10, vd 'ba mươi tám' -> '38', 'sáu chục' -> '60')."""
    plain = is_unaccented(text)
    syls = extract_syllables(text)
    lead_map = _VN_LEAD_DIGITS_ASCII if plain else _VN_LEAD_DIGITS_NFC
    unit_map = _VN_UNIT_DIGITS_ASCII if plain else _VN_UNIT_DIGITS_NFC
    out: set[str] = set()
    n = len(syls)
    i = 0

    def _parse_sub100(pos: int) -> tuple[int, int]:
        if pos >= n:
            return 0, pos
        w = syls[pos]
        if not plain and w == "mười":
            if pos + 1 < n and syls[pos + 1] in unit_map:
                return 10 + unit_map[syls[pos + 1]], pos + 2
            return 10, pos + 1
        if plain and w == "muoi" and pos + 1 < n and syls[pos + 1] in unit_map:
            return 10 + unit_map[syls[pos + 1]], pos + 2
        if w in lead_map and lead_map[w] >= 2 and pos + 1 < n:
            nxt = syls[pos + 1]
            if nxt in ("mươi", "muoi") if plain else (nxt == "mươi"):
                val = 10 * lead_map[w]
                end_p = pos + 2
                if end_p < n and syls[end_p] in unit_map:
                    val += unit_map[syls[end_p]]
                    end_p += 1
                return val, end_p
        if w in lead_map and pos + 1 < n:
            nxt = syls[pos + 1]
            if (not plain and nxt == "chục") or (plain and nxt == "chuc" and lead_map[w] >= 2):
                return 10 * lead_map[w], pos + 2
        return 0, pos

    while i < n:
        prev_w = syls[i - 1] if i > 0 else ""
        # Hàng trăm: <1..9> trăm [linh/lẻ <1..9> | <sub100>]
        if (
            syls[i] in lead_map
            and i + 1 < n
            and (syls[i + 1] == "trăm" or (plain and syls[i + 1] == "tram" and i + 2 < n and syls[i + 2] in ("linh", "le", "phan")))
        ):
            val = 100 * lead_map[syls[i]]
            j = i + 2
            if j + 1 < n and syls[j] in ("linh", "lẻ", "le") and syls[j + 1] in unit_map:
                val += unit_map[syls[j + 1]]
                j += 2
            else:
                sub, j2 = _parse_sub100(j)
                if j2 > j:
                    val += sub
                    j = j2
                elif not plain and j < n and syls[j] in unit_map:
                    val += unit_map[syls[j]]
                    j += 1
            out.add(str(val))
            i = j
            continue

        sub, j = _parse_sub100(i)
        if j > i:
            # Bỏ 'tháng mười', 'mùng mười' (ngày/tháng lịch) khi đứng lẻ ở mức 10
            if sub == 10 and (prev_w in _CALENDAR_PREFIXES or (j - i == 1)):
                i = j
                continue
            if prev_w in _CALENDAR_PREFIXES and sub < 20:
                i = j
                continue
            out.add(str(sub))
            i = j
            continue
        i += 1
    return out


def extract_number_or_code_tokens(query: str) -> list[str]:
    """Giữ nguyên thứ tự mã có gạch nối và chuẩn hóa số đếm ghép tiếng Việt & tiếng Anh."""
    norm = fold_vietnamese_ascii(query)
    tokens = {m.group(0) for m in _NUMBER_CODE_RE.finditer(norm)}
    tokens.update(_extract_spoken_compound_numbers(query))
    tokens.update(extract_english_spoken_numbers(query))
    return sorted(tokens)


def build_fts5_or_query(query: str) -> str:
    """Chuyển câu truy vấn tự nhiên thành biểu thức FTS5 `OR` trên cả hai cột NFC và ASCII.

    Tránh toán tử `AND` mặc định của SQLite FTS5 làm kênh OCR trả về 0 kết quả khi thiếu từ.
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

        # Mẫu 2: "Trước khi <B>, (thì) <A>" -> A trước B (đảo vị trí vế)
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

    # Mẫu 4: "<B> sau khi <A>" -> A trước B (đảo vị trí vế)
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

    # Mẫu song ngữ tiếng Anh ("After A, B", "Before B, A", "A then B", "A followed by B")
    en_parts = parse_english_ordered_clauses(raw)
    if en_parts and len(en_parts) >= 2:
        return en_parts

    return [_clean_clause(raw)]


@dataclass(frozen=True)
class QueryContextProfile:
    """Trọng số kênh thích ứng suy ra từ dấu hiệu trong câu truy vấn."""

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
    lang = detect_query_language(query)
    en_speech, en_ocr = english_cues({fold_vietnamese_ascii(t) for t in tok_set})
    if lang == "en":
        has_speech = en_speech
        has_ocr = en_ocr or has_quotes or has_upper
    else:
        has_speech = bool(tok_set & (_ASCII_SPEECH if plain else SPEECH_CUE_WORDS)) or en_speech
        has_ocr = bool(tok_set & (_ASCII_OCR if plain else OCR_CUE_WORDS)) or has_quotes or has_upper or en_ocr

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
