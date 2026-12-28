"""Kiểm tra khôi phục dấu bằng mô hình giả, không cần mạng hay GPU."""

from sir import diacritics
from sir.contracts import QueryLabel
from scripts.check_search_variants import generate_typing_variants
from sir.vietnamese import (
    extract_content_syllables,
    fold_vietnamese_ascii,
    infer_query_context_weights,
    parse_ordered_clauses,
    semantic_query_text,
)


def test_plain_query_cues_fillers_and_unicode_punctuation():
    assert infer_query_context_weights("nguoi noi huong dan su dung").has_speech_cue
    assert infer_query_context_weights("man hinh xuat hien tieu de").has_ocr_cue
    assert not infer_query_context_weights("người ngồi trên ghế").has_speech_cue
    assert extract_content_syllables("Tim doan dat but va giay tren ban") == ["dat", "but", "giay", "ban"]
    assert "cua" in extract_content_syllables("dong cua")
    assert parse_ordered_clauses("Tim doan “mo cua” roi bat den") == ["mo cua", "bat den"]
    assert parse_ordered_clauses("Chìa khóa rơi trên bàn") == ["Chìa khóa rơi trên bàn"]


def test_long_uppercase_requests_and_short_ocr_labels():
    assert not infer_query_context_weights("HAI BAN TRE DAP XE QUA CONG").has_ocr_cue
    assert infer_query_context_weights("GA BẾN THÀNH").has_ocr_cue
    assert infer_query_context_weights("MÀN HÌNH HIỆN TÊN NHÀ GA").has_ocr_cue
    assert infer_query_context_weights("trên toa xe ghi chữ ABC").has_ocr_cue
    assert semantic_query_text("TIM DOAN VIDEO hai ban tre dap xe") == "hai ban tre dap xe"
    assert semantic_query_text("Hãy tìm đoạn cảnh sát giao thông") == "cảnh sát giao thông"
    assert semantic_query_text("Tìm video") == "Tìm video"
    assert semantic_query_text("tim dap nhanh") == "tim dap nhanh"


def test_typing_variants_keep_case_codes_and_negatives():
    label = QueryLabel(qid="EXT99", split="ext", kind="none", query="Đường số AB123", answers=[])
    suites = generate_typing_variants([label])
    assert suites["upper"][0].query == "DUONG SO AB123"
    assert suites["preserve_case"][0].query == "Duong so AB123"
    assert suites["prefix"][0].query == "tim doan video duong so ab123"
    assert all(items[0].qid == label.qid and not items[0].answers for items in suites.values())


def test_model_cannot_edit_codes_or_acronyms(monkeypatch):
    class Stub:
        def predict(self, text):
            return text.translate(str.maketrans("ado", "áđỏ"))

    monkeypatch.setattr(diacritics, "_load", lambda device: Stub())
    raw = "Mo do ABC 877-ASK-LAPD DB13 9-1-1"
    clauses, status = diacritics.restore_clauses([raw], "cpu")
    assert status == "restored"
    assert clauses == ["Mỏ đỏ ABC 877-ASK-LAPD DB13 9-1-1"]
    assert fold_vietnamese_ascii(clauses[0]) == raw.lower()


def test_already_accented_and_isolated_codes_skip_loading(monkeypatch):
    def unexpected(device):
        raise AssertionError("Không được nạp mô hình")

    monkeypatch.setattr(diacritics, "_load", unexpected)
    raw = ["Mở cửa", "9-1-1", "A12", "bưu dien", "taxi"]
    assert diacritics.restore_clauses(raw, "cpu") == (raw, "skipped")


def test_unavailable_model_and_invalid_prediction_use_original(monkeypatch):
    raw = ["bat den"]
    monkeypatch.setattr(diacritics, "_load", lambda device: None)
    assert diacritics.restore_clauses(raw, "cpu") == (raw, "unavailable")

    class Stub:
        def predict(self, text):
            return "bút đen"

    monkeypatch.setattr(diacritics, "_load", lambda device: Stub())
    assert diacritics.restore_clauses(raw, "cpu") == (raw, "unchanged")
