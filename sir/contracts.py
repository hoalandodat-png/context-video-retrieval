"""Hợp đồng dữ liệu, cấu hình thí nghiệm và giao ước REST API (Pydantic v2).

Mọi khoảng thời gian nội bộ đều dùng mili-giây nguyên nửa mở `[start_ms, end_ms)`
với `0 <= start_ms < end_ms <= duration_ms`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal
import yaml
from pydantic import BaseModel, Field, field_validator, model_validator


SplitName = Literal["dev", "test", "ext"]
QueryKind = Literal["image", "speech", "ocr", "order", "none"]
QueryLanguage = Literal["vi", "en", "mixed"]
EvidenceKind = Literal["image", "ASR", "OCR", "ASR_SEM", "ASR+SEM", "CAPTION"]
DiagnosticReason = Literal[
    "ok",
    "no_candidates",
    "excluded_by_ordering",
    "missing_number_token",
    "low_primary_score",
    "low_confidence_margin",
]


class GroundTruthSpan(BaseModel):
    """Một khoảng đáp án chuẩn trong `labels/*.jsonl`."""

    vid: str = Field(..., min_length=1)
    start_ms: int = Field(..., ge=0)
    end_ms: int = Field(..., gt=0)
    events_ms: list[tuple[int, int]] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_intervals(self) -> "GroundTruthSpan":
        if self.start_ms >= self.end_ms:
            raise ValueError(f"Khoảng không hợp lệ [{self.start_ms}, {self.end_ms})")
        for idx, (ev_s, ev_e) in enumerate(self.events_ms):
            if ev_s >= ev_e:
                raise ValueError(f"Sự kiện {idx} không hợp lệ [{ev_s}, {ev_e})")
            if ev_s < self.start_ms or ev_e > self.end_ms:
                raise ValueError(
                    f"Sự kiện [{ev_s}, {ev_e}) nằm ngoài đoạn bao [{self.start_ms}, {self.end_ms})"
                )
        return self


class QueryLabel(BaseModel):
    """Một dòng nhãn chuẩn trong `labels/dev.jsonl` hoặc `labels/test.jsonl`."""

    qid: str = Field(..., min_length=2)
    split: SplitName
    kind: QueryKind
    query: str = Field(..., min_length=1)
    pair_id: str | None = None
    answers: list[GroundTruthSpan] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_kind_vs_answers(self) -> "QueryLabel":
        if self.kind == "none" and self.answers:
            raise ValueError(f"Câu âm {self.qid} không được chứa answers")
        if self.kind != "none" and not self.answers:
            raise ValueError(f"Câu dương {self.qid} bắt buộc có ít nhất 1 đáp án")
        if self.kind == "order":
            for ans in self.answers:
                if len(ans.events_ms) < 2:
                    raise ValueError(
                        f"Câu thứ tự {self.qid} bắt buộc có >= 2 khoảng sự kiện trong events_ms"
                    )
        return self


class ExperimentConfig(BaseModel):
    """Cấu hình khóa cứng cho từng thí nghiệm (A1..A3, B1..B4, C1..C2, D1)."""

    config_id: str = Field(..., min_length=2)
    description: str = ""

    # Bật/tắt hẳn từng nhánh (khi tắt ở B2-B4 là gỡ khỏi danh sách chạy, không chỉ đặt trọng số 0)
    enable_image: bool = True
    enable_asr: bool = True
    enable_ocr: bool = True
    enable_hybrid_asr: bool = False  # Bật thêm nhánh nhúng ngữ nghĩa câu thoại cho truy vấn diễn đạt lại

    # Tham số cửa sổ & vành đai ngữ cảnh lân cận (Contextual Window Halo)
    window_ms: int = Field(default=8000, gt=0)
    stride_ms: int = Field(default=4000, gt=0)
    halo_ms: int = Field(default=4000, ge=0)
    halo_weight: float = Field(default=0.35, ge=0.0, le=1.0)

    # Tham số RRF & Ngữ cảnh câu hỏi (CAIR / CONQUER)
    rrf_k: int = Field(default=60, gt=0)
    top_windows_per_channel: int = Field(default=50, gt=0)
    alpha_image: float = Field(default=1.0, ge=0.0)
    alpha_asr: float = Field(default=1.0, ge=0.0)
    alpha_ocr: float = Field(default=1.0, ge=0.0)
    alpha_asr_sem: float = Field(default=0.65, ge=0.0)
    adaptive_query_weights: bool = False
    restore_diacritics: bool = False
    plateau_neighbor_boost: float = Field(default=0.0, ge=0.0, le=0.5)

    # Tham số quy hoạch động thứ tự N >= 2 sự kiện (C1) và tinh chỉnh biên kẹp cảnh (C2)
    enable_temporal_dp: bool = False
    max_event_gap_ms: int = Field(default=30000, gt=0)
    gap_penalty_lambda: float = Field(default=0.012, ge=0.0)
    enable_boundary_refine: bool = False
    group_visual_shots: bool = False
    clamp_shot_boundaries: bool = True
    boundary_cosine_ratio: float = Field(default=0.82, gt=0.0, le=1.0)

    # Gỡ đoạn trùng & Bộ lọc từ chối câu âm 2 tầng (D1)
    dedup_tiou_threshold: float = Field(default=0.7, gt=0.0, le=1.0)
    enable_rejection: bool = False
    require_number_match: bool = True
    min_lexical_coverage: float = Field(default=0.34, ge=0.0, le=1.0)
    min_image_cosine: float = Field(default=0.11, ge=-1.0, le=1.0)
    min_rrf_score: float = Field(default=0.012, ge=0.0)
    min_peak_to_median_margin: float = Field(default=0.0025, ge=0.0)
    use_learned_reranker: bool = False
    reranker_path: str = "configs/reranker_d1.json"

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ExperimentConfig":
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls.model_validate(data)


class ChannelVote(BaseModel):
    """Điểm đóng góp và thứ hạng của từng kênh cho một đoạn kết quả."""

    channel: str
    rank: int = Field(..., ge=1)
    raw_score: float
    alpha: float
    rrf_score: float
    in_halo: bool = False


class StageTimings(BaseModel):
    """Thời gian chạy từng bước tìm kiếm (mili-giây)."""

    parse_ms: float = 0.0
    diacritics_ms: float = 0.0
    image_ms: float = 0.0
    fts5_ms: float = 0.0
    hybrid_asr_ms: float = 0.0
    fusion_dp_ms: float = 0.0
    post_gate_ms: float = 0.0
    total_ms: float = 0.0


class SandboxOverrides(BaseModel):
    """Tham số ghi đè tạm thời theo phiên truy vấn trên giao diện Web (không sửa tệp YAML)."""

    enable_image: bool | None = None
    enable_asr: bool | None = None
    enable_ocr: bool | None = None
    enable_hybrid_asr: bool | None = None
    halo_ms: int | None = Field(default=None, ge=0, le=16000)
    halo_weight: float | None = Field(default=None, ge=0.0, le=1.0)
    rrf_k: int | None = Field(default=None, ge=1, le=200)
    alpha_image: float | None = Field(default=None, ge=0.0, le=5.0)
    alpha_asr: float | None = Field(default=None, ge=0.0, le=5.0)
    alpha_ocr: float | None = Field(default=None, ge=0.0, le=5.0)
    alpha_asr_sem: float | None = Field(default=None, ge=0.0, le=5.0)
    adaptive_query_weights: bool | None = None
    restore_diacritics: bool | None = None
    plateau_neighbor_boost: float | None = Field(default=None, ge=0.0, le=0.5)
    enable_temporal_dp: bool | None = None
    max_event_gap_ms: int | None = Field(default=None, ge=1000, le=120000)
    enable_boundary_refine: bool | None = None
    group_visual_shots: bool | None = None
    clamp_shot_boundaries: bool | None = None
    enable_rejection: bool | None = None
    use_learned_reranker: bool | None = None


class EvidenceItem(BaseModel):
    """Bằng chứng giải thích vì sao đoạn video được xếp hạng."""

    kind: EvidenceKind
    at_ms: int = Field(..., ge=0)
    end_ms: int | None = None
    raw_score: float
    snippet: str = ""
    bbox: list[float] | None = None
    in_halo: bool = False


class FilmstripFrame(BaseModel):
    """Khung hình trong dải phim ngữ cảnh Trước (-4s) - Đoạn khớp - Sau (+4s)."""

    frame_id: int
    pts_ms: int
    role: Literal["before", "anchor", "after"]
    thumb: str


class SearchHit(BaseModel):
    """Một kết quả đoạn video trả về cho người dùng hoặc bộ chấm."""

    vid: str
    start_ms: int = Field(..., ge=0)
    end_ms: int = Field(..., gt=0)
    rank: int = Field(..., ge=1)
    score: float
    anchors_ms: list[int] = Field(default_factory=list)
    anchor_frame_id: int | None = None
    thumb: str = ""
    evidence: list[EvidenceItem] = Field(default_factory=list)
    channel_votes: list[ChannelVote] = Field(default_factory=list)
    filmstrip: list[FilmstripFrame] = Field(default_factory=list)


class SearchRequest(BaseModel):
    """Yêu cầu tìm kiếm 1 lượt không trạng thái (`POST /api/search`)."""

    query: str = Field(..., min_length=1, max_length=500)
    k: int = Field(default=5, ge=1, le=20)
    config_id: str | None = None
    overrides: SandboxOverrides | None = None

    @field_validator("query")
    @classmethod
    def _non_blank_query(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("Câu truy vấn không được để trống")
        return cleaned


class SearchResponse(BaseModel):
    """Phản hồi chuẩn của `POST /api/search`."""

    status: Literal["ok", "no_match"]
    index: str
    config_id: str
    elapsed_ms: float
    timings: StageTimings = Field(default_factory=StageTimings)
    effective_weights: dict[str, float] = Field(default_factory=dict)
    clauses: list[str] = Field(default_factory=list)
    restored_clauses: list[str] = Field(default_factory=list)
    diacritics_status: Literal["disabled", "skipped", "unavailable", "unchanged", "restored"] = "disabled"
    query_language: QueryLanguage = "vi"
    pre_gate_top_videos: list[str] = Field(default_factory=list)
    diagnostic_reason: DiagnosticReason = "ok"
    hits: list[SearchHit] = Field(default_factory=list)


class ABCompareRequest(BaseModel):
    """So sánh đối chứng song song 2 cấu hình thí nghiệm trên cùng 1 câu truy vấn (`POST /api/ab-compare`)."""

    query: str = Field(..., min_length=1, max_length=500)
    left_config_id: str = Field(default="A1")
    right_config_id: str = Field(default="D1")
    right_overrides: SandboxOverrides | None = None
    k: int = Field(default=5, ge=1, le=10)

    @field_validator("query")
    @classmethod
    def _non_blank_ab_query(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("Câu truy vấn không được để trống")
        return cleaned


class ABCompareResponse(BaseModel):
    query: str
    left: SearchResponse
    right: SearchResponse
    diff_summary: list[str] = Field(default_factory=list)


class RefineRequest(BaseModel):
    """Truy vấn lọc tiếp lượt 2 kết hợp phản hồi Rocchio và neo ảnh + chữ (`POST /api/refine`)."""

    base_query: str = Field(..., min_length=1, max_length=500)
    followup_query: str = Field(default="", max_length=500)
    positive_frame_ids: list[int] = Field(default_factory=list)
    negative_frame_ids: list[int] = Field(default_factory=list)
    anchor_image_base64: str | None = None
    image_weight: float = Field(default=0.55, ge=0.0, le=1.0)
    restrict_vids: list[str] = Field(default_factory=list)
    k: int = Field(default=5, ge=1, le=20)

    @field_validator("base_query")
    @classmethod
    def _non_blank_base(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("base_query không được để trống")
        return cleaned


class SimilarFrameHit(BaseModel):
    """Kết quả tìm cảnh tương tự bằng tích vô hướng trực tiếp trên ma trận mmap (0 MB VRAM)."""

    frame_id: int
    vid: str
    pts_ms: int
    cosine: float
    thumb: str


class ImageSearchRequest(BaseModel):
    """Truy vấn ngược bằng ảnh ngoài hoặc khung neo, tùy chọn kết hợp mô tả chữ (`POST /api/search/by-image`)."""

    image_base64: str | None = None
    frame_id: int | None = Field(default=None, ge=0)
    text_modifier: str = Field(default="", max_length=500)
    ocr_text: str = Field(default="", max_length=300)
    image_weight: float = Field(default=0.75, ge=0.0, le=1.0)
    restrict_vids: list[str] = Field(default_factory=list)
    exclude_same_window_ms: int = Field(default=0, ge=0, le=60000)
    k: int = Field(default=5, ge=1, le=20)

    @model_validator(mode="after")
    def _require_image_source(self) -> "ImageSearchRequest":
        has_b64 = bool(self.image_base64 and self.image_base64.strip())
        if not has_b64 and self.frame_id is None:
            raise ValueError("Cần cung cấp image_base64 hoặc frame_id")
        return self


class ClipSearchRequest(BaseModel):
    """Truy vấn ngược bằng đoạn video nội bộ hoặc chuỗi khung mẫu 1 fps (`POST /api/search/by-clip`)."""

    vid: str | None = None
    start_ms: int | None = Field(default=None, ge=0)
    end_ms: int | None = Field(default=None, gt=0)
    frames_base64: list[str] = Field(default_factory=list)
    restrict_vids: list[str] = Field(default_factory=list)
    exclude_self: bool = True
    k: int = Field(default=5, ge=1, le=20)

    @model_validator(mode="after")
    def _validate_clip_source(self) -> "ClipSearchRequest":
        has_internal = self.vid is not None and self.start_ms is not None and self.end_ms is not None
        has_frames = len(self.frames_base64) >= 1
        if not has_internal and not has_frames:
            raise ValueError("Cần cung cấp (vid, start_ms, end_ms) hoặc frames_base64")
        if has_internal and self.start_ms is not None and self.end_ms is not None:
            if self.start_ms >= self.end_ms:
                raise ValueError("start_ms phải nhỏ hơn end_ms")
        if len(self.frames_base64) > 30:
            raise ValueError("Tối đa 30 khung hình mẫu mỗi lần tìm clip")
        return self


class SegmentExplainRequest(BaseModel):
    """Yêu cầu trích xuất hồ sơ bằng chứng cho một đoạn video (`POST /api/explain-segment`)."""

    vid: str = Field(..., min_length=1)
    start_ms: int = Field(..., ge=0)
    end_ms: int = Field(..., gt=0)
    similar_k: int = Field(default=6, ge=1, le=20)

    @model_validator(mode="after")
    def _validate_span(self) -> "SegmentExplainRequest":
        if self.start_ms >= self.end_ms:
            raise ValueError("start_ms phải nhỏ hơn end_ms")
        return self


class SceneCaptionRecord(BaseModel):
    """Mô tả có cấu trúc cho một cảnh video."""

    scene_id: int = Field(..., ge=0)
    vid: str
    start_ms: int = Field(..., ge=0)
    end_ms: int = Field(..., gt=0)
    caption_vi: str
    caption_en: str = ""
    actions: list[str] = Field(default_factory=list)
    entities: list[str] = Field(default_factory=list)
    asr_text: str = ""
    ocr_text: str = ""
    source: Literal["extractive", "vlm"] = "extractive"
    keyframe_thumbs: list[str] = Field(default_factory=list)


class VideoChapter(BaseModel):
    """Chương gom nhóm các cảnh liên quan theo trục thời gian."""

    chapter_index: int = Field(..., ge=1)
    title_vi: str
    title_en: str = ""
    start_ms: int = Field(..., ge=0)
    end_ms: int = Field(..., gt=0)
    summary_vi: str = ""
    summary_en: str = ""
    scene_ids: list[int] = Field(default_factory=list)


class SegmentExplanation(BaseModel):
    """Hồ sơ bằng chứng ngược cho một khoảng `[start_ms, end_ms)`."""

    index: str
    vid: str
    start_ms: int
    end_ms: int
    shots: list[dict[str, int]] = Field(default_factory=list)
    asr_segments: list[dict[str, object]] = Field(default_factory=list)
    ocr_lines: list[dict[str, object]] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)
    suggested_queries: list[str] = Field(default_factory=list)
    similar_frames: list[SimilarFrameHit] = Field(default_factory=list)
    scene_captions: list[SceneCaptionRecord] = Field(default_factory=list)


class DescribeVideoRequest(BaseModel):
    """Yêu cầu sinh mô tả cảnh và phân chương cho một video (`POST /api/describe/{vid}`)."""

    mode: Literal["auto", "extractive", "vlm"] = "auto"
    vlm_endpoint: str | None = None
    vlm_model: str | None = None
    force_refresh: bool = False
    max_scenes: int = Field(default=24, ge=1, le=200)


class VideoDescriptionResponse(BaseModel):
    """Kết quả mô tả 2 tầng (cảnh + chương + tóm tắt toàn video)."""

    index: str
    vid: str
    duration_ms: int
    mode_used: Literal["extractive", "vlm"]
    model_used: str
    cached: bool = False
    summary_vi: str
    summary_en: str = ""
    chapters: list[VideoChapter] = Field(default_factory=list)
    scenes: list[SceneCaptionRecord] = Field(default_factory=list)
    elapsed_ms: float = 0.0


class DescribeUploadRequest(BaseModel):
    """Sinh mô tả từ tệp video cục bộ tải lên qua các khung hình đại diện (`POST /api/describe/upload`)."""

    frames_base64: list[str] = Field(..., min_length=1, max_length=12)
    filename: str = Field(default="uploaded_video.mp4", max_length=200)
    duration_ms: int = Field(default=0, ge=0)
    mode: Literal["auto", "extractive", "vlm"] = "auto"
    vlm_endpoint: str | None = None
    vlm_model: str | None = None
    k: int = Field(default=5, ge=1, le=20)


class UploadedFrameNote(BaseModel):
    """Mô tả ngắn và khung đối chiếu gần nhất cho một khung mẫu của video tải lên."""

    frame_index: int = Field(..., ge=1)
    approx_ms: int = Field(..., ge=0)
    tag_vi: str
    tag_en: str
    tag_score: float = 0.0
    nearest_vid: str = ""
    nearest_pts_ms: int = 0
    nearest_cosine: float = 0.0


class DescribeUploadResponse(BaseModel):
    """Kết quả phân tích Video -> Mô tả cho tệp video tải lên từ máy."""

    index: str
    filename: str
    duration_ms: int
    frame_count: int
    mode_used: Literal["extractive", "vlm"]
    model_used: str
    summary_vi: str
    summary_en: str
    detected_tags_vi: list[str] = Field(default_factory=list)
    detected_tags_en: list[str] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)
    suggested_search_query: str = ""
    frame_notes: list[UploadedFrameNote] = Field(default_factory=list)
    matching_hits: list[SearchHit] = Field(default_factory=list)
    elapsed_ms: float = 0.0


class DescriptionSearchRequest(BaseModel):
    """Tìm đoạn video từ đoạn mô tả ngắn hoặc nhiều câu (`POST /api/search/by-description`)."""

    description: str = Field(..., min_length=2, max_length=2000)
    config_id: str | None = None
    restrict_vids: list[str] = Field(default_factory=list)
    k: int = Field(default=5, ge=1, le=20)

    @field_validator("description")
    @classmethod
    def _non_blank_desc(cls, v: str) -> str:
        cleaned = v.strip()
        if len(cleaned) < 2:
            raise ValueError("Mô tả không được để trống")
        return cleaned


class RandomRoundsRequest(BaseModel):
    """Sinh chuỗi nhiều lượt video/truy vấn ngẫu nhiên mỗi lần chạy (`POST /api/random-rounds`)."""

    rounds: int = Field(default=6, ge=1, le=20)
    language: Literal["all", "vi", "en"] = "all"
    mode: Literal["search", "clips"] = "search"
    clip_duration_s: int = Field(default=6, ge=3, le=20)
    config_id: str | None = None
    seed: int | None = None


class RandomRoundItem(BaseModel):
    """Một lượt video trong chuỗi chạy ngẫu nhiên nhiều lượt."""

    round_index: int = Field(..., ge=1)
    vid: str
    video_lang: Literal["vi", "en"]
    query: str
    start_ms: int = Field(..., ge=0)
    end_ms: int = Field(..., gt=0)
    anchors_ms: list[int] = Field(default_factory=list)
    score: float = 0.0
    snippet: str = ""
    thumb: str = ""


class RandomRoundsResponse(BaseModel):
    """Danh sách các lượt chạy ngẫu nhiên mới được xáo trộn."""

    index: str
    mode: Literal["search", "clips"]
    language: Literal["all", "vi", "en"]
    total_rounds: int
    available_vi_videos: int
    available_en_videos: int
    items: list[RandomRoundItem] = Field(default_factory=list)
