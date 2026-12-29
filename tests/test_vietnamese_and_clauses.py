"""Kiểm thử xử lý tiếng Việt, FTS5 OR query, 5 mẫu thứ tự + chuỗi k >= 2 sự kiện, CAIR và VAD."""

from sir.encoders import plan_vad_segments_with_overlap
from sir.vietnamese import (
    build_fts5_or_query,
    extract_number_or_code_tokens,
    fold_vietnamese_ascii,
    infer_query_context_weights,
    parse_ordered_clauses,
    tokenize_with_bigrams,
)


def test_fold_vietnamese_and_bigrams() -> None:
    assert fold_vietnamese_ascii("Đường đến Ga Bến Thành") == "duong den ga ben thanh"
    nfc_tok, asc_tok = tokenize_with_bigrams("Ga Bến Thành")
    assert "bến_thành" in nfc_tok.split()
    assert "ben_thanh" in asc_tok.split()


def test_fts5_or_query_strips_leading_stopwords_for_short_ocr() -> None:
    expr = build_fts5_or_query("Tìm đoạn có thẻ chữ LỊCH ÔN TẬP trên bàn")
    assert " OR " in expr
    assert '"lịch_ôn"' in expr
    assert '"ôn_tập"' in expr
    assert '"tìm"' not in expr
    assert '"đoạn"' not in expr


def test_five_vietnamese_ordering_patterns_and_k_event_chain() -> None:
    # Mẫu 1: Sau khi A, thì B -> [A, B]
    assert parse_ordered_clauses("Sau khi mở sổ xanh, thì kẹp tờ giấy vàng") == [
        "mở sổ xanh",
        "kẹp tờ giấy vàng",
    ]
    # Mẫu 2: Trước khi B, thì A -> [A, B] (giữ đúng chiều thời gian)
    assert parse_ordered_clauses("Trước khi kẹp tờ giấy vàng, thì mở sổ xanh") == [
        "mở sổ xanh",
        "kẹp tờ giấy vàng",
    ]
    # Mẫu 3: A trước khi B -> [A, B]
    assert parse_ordered_clauses("Tìm đoạn mở sổ xanh trước khi kẹp tờ giấy vàng") == [
        "mở sổ xanh",
        "kẹp tờ giấy vàng",
    ]
    # Mẫu 4: B sau khi A -> [A, B]
    assert parse_ordered_clauses("Kẹp tờ giấy vàng sau khi mở sổ xanh") == [
        "mở sổ xanh",
        "Kẹp tờ giấy vàng",
    ]
    # Mẫu 5: Chuỗi k = 3 sự kiện nối tiếp
    assert parse_ordered_clauses("Mở sổ xanh rồi kẹp tờ giấy vàng sau đó đóng sổ lại") == [
        "Mở sổ xanh",
        "kẹp tờ giấy vàng",
        "đóng sổ lại",
    ]


def test_cair_query_context_adaptive_weights_and_numbers() -> None:
    ocr_prof = infer_query_context_weights('Cảnh hiện thẻ "ĐỀ SỐ 12" trên bàn')
    assert ocr_prof.alpha_ocr > ocr_prof.alpha_image
    assert extract_number_or_code_tokens('Cảnh hiện thẻ "ĐỀ SỐ 12"') == ["12"]

    asr_prof = infer_query_context_weights("Đoạn người quay nhắc lịch học buổi chiều")
    assert asr_prof.alpha_asr > asr_prof.alpha_ocr

    vis_prof = infer_query_context_weights("Cảnh rót nước vào cốc thủy tinh")
    assert vis_prof.alpha_image == 2.0


def test_ordering_without_diacritics_and_hyphenated_codes() -> None:
    assert parse_ordered_clauses("Tim doan mo so roi viet bai sau do dong so") == [
        "mo so", "viet bai", "dong so"
    ]
    assert parse_ordered_clauses("Truoc khi dong so, thi viet bai") == ["viet bai", "dong so"]
    assert parse_ordered_clauses("dong so sau khi viet bai") == ["viet bai", "dong so"]
    assert parse_ordered_clauses("Quả bóng rơi xuống sàn") == ["Quả bóng rơi xuống sàn"]
    assert extract_number_or_code_tokens("9-1-1, 1-9-1 và 877-ASK-LAPD") == [
        "1-9-1", "877-ask-lapd", "9-1-1"
    ]


def test_vad_chunking_with_1s_overlap_and_audio_offset() -> None:
    # Đoạn nói liền mạch 15 giây với audio_stream_start_ms = 250 ms
    chunks = plan_vad_segments_with_overlap(
        [(0, 15000)],
        hard_cap_ms=10000,
        overlap_ms=1000,
        audio_stream_start_ms=250,
    )
    assert len(chunks) == 2
    assert (chunks[0].start_ms, chunks[0].end_ms) == (250, 10250)
    # Gối đầu đúng 1.000 ms (bắt đầu ở 9.000 + 250 = 9.250 ms)
    assert (chunks[1].start_ms, chunks[1].end_ms) == (9250, 15250)
