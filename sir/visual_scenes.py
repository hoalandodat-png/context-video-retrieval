"""Ghép các cảnh ngắn cùng mô tả một hoạt động trong tìm kiếm một sự kiện."""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from statistics import fmean

Interval = tuple[int, int]
CaptionSpans = dict[str, list[Interval]]


@dataclass(frozen=True)
class VisualScene:
    start_ms: int
    end_ms: int
    phrases: frozenset[str] = frozenset()


def _persistent_phrases(shots: list[Interval], captions: CaptionSpans) -> list[set[str]]:
    """Chỉ tính một lần phần thời gian trùng giữa các hộp OCR của cùng cụm."""
    supports: list[set[str]] = [set() for _ in shots]
    ends = [end for _, end in shots]
    for phrase, spans in captions.items():
        covered: dict[int, int] = {}
        last_end = -1
        for start, end in sorted(spans):
            start = max(start, last_end)
            if start >= end:
                continue
            last_end = end
            i = bisect_right(ends, start)
            while i < len(shots) and shots[i][0] < end:
                lo, hi = shots[i]
                covered[i] = covered.get(i, 0) + min(hi, end) - max(lo, start)
                i += 1
        for i, duration in covered.items():
            if 2 * duration >= shots[i][1] - shots[i][0]:
                supports[i].add(phrase)
    return supports


def visual_scenes(
    shots: list[Interval],
    frames: list[tuple[int, int, str]],
    frame_scores: dict[int, float],
    captions: CaptionSpans,
    *,
    floor: float,
    strong: float,
    window_ms: int,
) -> list[VisualScene]:
    """Tìm chuỗi cảnh sát nhau có ảnh nổi bật hoặc cùng được OCR xác nhận.

    Ghép khi đa số khung hình khớp mạnh, hoặc khi điểm ảnh trung bình đủ cao
    và có hai cặp từ của truy vấn lặp lại trong từng cảnh. Giới hạn độ dài
    để tránh kéo dài theo một băng chữ chạy xuyên cả video.
    """
    if len(shots) < 2 or not frames:
        return []
    supports = _persistent_phrases(shots, captions)
    frames = sorted(frames, key=lambda frame: frame[1])
    salient: list[bool] = []
    pos = 0
    for i, (start, end) in enumerate(shots):
        scores = []
        while pos < len(frames) and frames[pos][1] < end:
            fid, pts, _ = frames[pos]
            if pts >= start and fid in frame_scores:
                scores.append(frame_scores[fid])
            pos += 1
        if not scores or fmean(scores) < floor:
            supports[i].clear()
        # Một khung lấy mẫu ngay khi cắt cảnh có thể thuộc cảnh kế tiếp.
        salient.append(sum(score >= strong for score in scores) * 2 > len(scores))

    scenes = []
    for use_ocr in (True, False):
        first = 0
        while first < len(shots):
            common = supports[first] if use_ocr else set()
            eligible = len(common) >= 2 if use_ocr else salient[first]
            if not eligible:
                first += 1
                continue
            last = first
            while last + 1 < len(shots) and shots[last][1] == shots[last + 1][0]:
                if use_ocr:
                    shared = common & supports[last + 1]
                    if len(shared) < 2:
                        break
                    common = shared
                elif not salient[last + 1]:
                    break
                last += 1
            start, end = shots[first][0], shots[last][1]
            # Giới hạn thời lượng chuỗi thao tác ở ba cửa sổ.
            if first < last and window_ms < end - start <= 3 * window_ms:
                scenes.append(VisualScene(start, end, frozenset(common)))
            first = last + 1
    return scenes
