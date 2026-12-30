"""Ứng dụng FastAPI phục vụ tìm kiếm đoạn video và phát luồng MP4 cục bộ."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import threading

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from PIL import Image
from pydantic import BaseModel

from sir import __version__
from sir.contracts import (
    ABCompareRequest,
    ABCompareResponse,
    ClipSearchRequest,
    DescribeUploadRequest,
    DescribeUploadResponse,
    DescribeVideoRequest,
    DescriptionSearchRequest,
    ExperimentConfig,
    ImageSearchRequest,
    RandomRoundsRequest,
    RandomRoundsResponse,
    RefineRequest,
    SearchRequest,
    SearchResponse,
    SegmentExplainRequest,
    SegmentExplanation,
    SimilarFrameHit,
    VideoDescriptionResponse,
)
from sir.describe import (
    CaptionCacheStore,
    default_caption_cache_path,
    describe_uploaded_clip,
    describe_video,
    search_by_description,
)
from sir.drive_media import (
    DriveMediaError,
    ensure_thumbs_archive_cached,
    get_drive_cache_status,
    get_external_media_cache_dir,
    resolve_or_fetch_thumb,
    resolve_or_fetch_video,
)
from sir.encoders import (
    DeterministicBagEncoder,
    QueryEncoderProtocol,
    Siglip2Encoder,
    TextSemanticEncoderProtocol,
    VietnameseTextEncoder,
)
from sir.evaluate import ABLATION_CONFIG_IDS, aggregate_scores, load_labels_jsonl, score_single_query
from sir.reverse import explain_segment, generate_random_rounds, search_by_clip, search_by_image
from sir.search import (
    apply_sandbox_overrides,
    compare_configs_ab,
    refine_session_search,
    search_index,
    search_similar_frames,
)
from sir.storage import IndexIntegrityError, IndexStore
from sir.vietnamese import fold_vietnamese_ascii


class SwitchIndexRequest(BaseModel):
    index_name: str


def _infer_data_root_for_index(project_root: Path, index_name: str, explicit_data: str | Path | None = None) -> Path:
    if explicit_data:
        return Path(explicit_data)
    if (
        index_name.startswith("public-vn")
        or index_name.startswith("ext-vn")
        or index_name.startswith("bilingual")
    ) and (project_root / "data" / "public_vn").is_dir():
        return project_root / "data" / "public_vn"
    if index_name == "demo-smoke" and (project_root / "data" / "demo_smoke").is_dir():
        return project_root / "data" / "demo_smoke"
    return project_root / "data"


def _resolve_default_index_and_data(
    project_root: Path,
    index_dir: str | Path | None,
    data_root: str | Path | None,
) -> tuple[Path, Path]:
    env_idx = os.environ.get("SIR_INDEX_DIR", "").strip()
    env_data = os.environ.get("SIR_DATA_ROOT", "").strip()

    if index_dir is not None or env_idx:
        chosen_idx = Path(index_dir or env_idx)
        chosen_data = _infer_data_root_for_index(
            project_root, chosen_idx.name, data_root or (env_data if env_data else None)
        )
        return chosen_idx, chosen_data

    for cand_name in (
        "dev-v1",
        "test-v1",
        "bilingual-so400m-vlm",
        "bilingual-vi-en",
        "ext-vn-24",
        "ext-vn-12",
        "public-vn-v1",
        "demo-smoke",
    ):
        cand_idx = project_root / "index" / cand_name
        if (cand_idx / "manifest.json").is_file():
            chosen_data = _infer_data_root_for_index(
                project_root, cand_name, data_root or (env_data if env_data else None)
            )
            return cand_idx, chosen_data

    return project_root / "index" / "dev-v1", _infer_data_root_for_index(
        project_root, "dev-v1", data_root or (env_data if env_data else None)
    )


@dataclass
class AppRuntime:
    project_root: Path
    index_dir: Path
    data_root: Path
    default_config: ExperimentConfig
    configs: dict[str, ExperimentConfig]
    store: IndexStore | None = None
    image_encoder: QueryEncoderProtocol | None = None
    text_encoder: TextSemanticEncoderProtocol | None = None
    startup_error: str | None = None

    def ensure_ready(self) -> IndexStore:
        if self.startup_error or self.store is None:
            detail = self.startup_error or "Chỉ mục chưa sẵn sàng"
            raise HTTPException(status_code=503, detail=detail)
        return self.store

    def list_available_indexes(self) -> list[str]:
        idx_root = self.project_root / "index"
        if not idx_root.is_dir():
            return []
        return sorted(
            d.name
            for d in idx_root.iterdir()
            if d.is_dir() and not d.name.startswith(".") and (d / "manifest.json").is_file()
        )

    def mount_index(
        self,
        new_idx_dir: Path,
        new_data_root: Path,
        *,
        explicit_img_enc: QueryEncoderProtocol | None = None,
        explicit_txt_enc: TextSemanticEncoderProtocol | None = None,
    ) -> IndexStore:
        expected_enc = explicit_img_enc.encoder_id if explicit_img_enc is not None else None
        new_store = IndexStore.open(new_idx_dir, expected_encoder_id=expected_enc)

        # Dùng lại bộ mã hóa đã nạp trên GPU nếu cùng model_id; giải phóng VRAM cũ khi đổi mô hình ảnh.
        enc_id = str(new_store.manifest["encoder_id"])
        if explicit_img_enc is not None:
            img_enc = explicit_img_enc
        elif self.image_encoder is not None and self.image_encoder.encoder_id == enc_id:
            img_enc = self.image_encoder
        elif enc_id.startswith("mock/"):
            img_enc = DeterministicBagEncoder(dim=new_store.dim, encoder_id=enc_id)
        else:
            if self.image_encoder is not None:
                self.image_encoder = None
                import gc
                gc.collect()
                try:
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass
            img_enc = Siglip2Encoder(model_id=enc_id)

        txt_enc: TextSemanticEncoderProtocol | None = None
        t_id = str(new_store.manifest.get("text_encoder_id") or "")
        if explicit_txt_enc is not None:
            txt_enc = explicit_txt_enc
        elif t_id:
            if self.text_encoder is not None and self.text_encoder.model_id == t_id:
                txt_enc = self.text_encoder
            elif t_id.startswith("mock/"):
                txt_enc = DeterministicBagEncoder(
                    dim=int(new_store.manifest.get("text_dim", 64)), encoder_id=t_id
                )
            else:
                txt_enc = VietnameseTextEncoder(model_id=t_id)

        if self.store is not None:
            self.store.close()
        self.index_dir = new_idx_dir
        self.data_root = new_data_root
        self.store = new_store
        self.image_encoder = img_enc
        self.text_encoder = txt_enc
        self.startup_error = None
        return new_store


def create_app(
    *,
    index_dir: str | Path | None = None,
    data_root: str | Path | None = None,
    config_path: str | Path | None = None,
    project_root: str | Path | None = None,
    image_encoder: QueryEncoderProtocol | None = None,
    text_encoder: TextSemanticEncoderProtocol | None = None,
) -> FastAPI:
    project_root = Path(project_root).resolve() if project_root is not None else Path(__file__).resolve().parent.parent
    idx_path, d_root = _resolve_default_index_and_data(project_root, index_dir, data_root)
    cfg_file = Path(config_path or os.environ.get("SIR_CONFIG_PATH", project_root / "configs" / "D1.yaml"))

    configs: dict[str, ExperimentConfig] = {}
    cfg_dir = project_root / "configs"
    if cfg_dir.is_dir():
        for yml in sorted(cfg_dir.glob("*.yaml")):
            try:
                loaded = ExperimentConfig.from_yaml(yml)
                configs[loaded.config_id] = loaded
            except Exception:
                continue

    if cfg_file.is_file():
        default_cfg = ExperimentConfig.from_yaml(cfg_file)
    else:
        default_cfg = ExperimentConfig(
            config_id="D1",
            enable_image=True,
            enable_asr=True,
            enable_ocr=True,
            enable_hybrid_asr=True,
            adaptive_query_weights=True,
            plateau_neighbor_boost=0.12,
            enable_temporal_dp=True,
            enable_boundary_refine=True,
            enable_rejection=True,
        )
    configs[default_cfg.config_id] = default_cfg

    runtime = AppRuntime(
        project_root=project_root,
        index_dir=idx_path,
        data_root=d_root,
        default_config=default_cfg,
        configs=configs,
    )

    try:
        runtime.mount_index(
            idx_path,
            d_root,
            explicit_img_enc=image_encoder,
            explicit_txt_enc=text_encoder,
        )
    except (IndexIntegrityError, FileNotFoundError, OSError) as exc:
        runtime.startup_error = str(exc)

    api = FastAPI(
        title="Context Video Retrieval API",
        version=__version__,
        description="Truy xuất khoảnh khắc video song ngữ Việt–Anh cục bộ theo hình ảnh, lời thoại và chữ trên hình, hỗ trợ tìm ngược ảnh/clip và chuyển đổi hai chiều Video ↔ Mô tả.",
    )
    api.state.runtime = runtime

    static_html = Path(__file__).resolve().parent / "static" / "index.html"

    @api.get("/", response_class=HTMLResponse)
    def serve_ui() -> HTMLResponse:
        if static_html.is_file():
            return HTMLResponse(static_html.read_text(encoding="utf-8"))
        return HTMLResponse("<h1>Context Video Retrieval</h1>")

    @api.get("/health")
    def health() -> dict[str, object]:
        store = runtime.ensure_ready()
        cache = get_external_media_cache_dir()
        local_count = sum(
            (runtime.data_root / v.rel_path).is_file() or (cache / v.rel_path).is_file()
            for v in store.videos.values()
        )
        return {
            "status": "ready",
            "index": store.version,
            "split": store.manifest.get("split"),
            "encoder_id": store.manifest.get("encoder_id"),
            "hybrid_text_encoder": store.manifest.get("text_encoder_id") or None,
            "counts": store.manifest.get("counts", {}),
            "local_video_count": local_count,
            "default_config": runtime.default_config.config_id,
            "available_configs": sorted(runtime.configs.keys()),
            "available_indexes": runtime.list_available_indexes(),
            "configs_detail": {k: v.model_dump() for k, v in runtime.configs.items()},
            "drive_media": get_drive_cache_status(project_root),
        }

    @api.get("/api/drive-status")
    def drive_status() -> dict[str, object]:
        return get_drive_cache_status(project_root)

    @api.post("/api/drive-prefetch")
    def drive_prefetch(vid: str = "") -> dict[str, object]:
        store = runtime.ensure_ready()
        try:
            ensure_thumbs_archive_cached(project_root)
            targets = [vid.strip()] if vid.strip() else list(store.videos.keys())
            fetched = []
            for v_id in targets:
                vrec = store.videos.get(v_id)
                local_cands = [runtime.data_root / vrec.rel_path] if vrec else []
                p = resolve_or_fetch_video(v_id, project_root=project_root, local_candidates=local_cands)
                if p is not None:
                    fetched.append(v_id)
            st = get_drive_cache_status(project_root)
            st["fetched_now"] = fetched
            return st
        except DriveMediaError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @api.post("/api/switch-index")
    def switch_index(req: SwitchIndexRequest) -> dict[str, object]:
        target_idx = project_root / "index" / req.index_name.strip()
        if not (target_idx / "manifest.json").is_file():
            raise HTTPException(status_code=404, detail=f"Không tìm thấy chỉ mục '{req.index_name}'")
        target_data = _infer_data_root_for_index(project_root, target_idx.name)
        try:
            store = runtime.mount_index(target_idx, target_data)
        except Exception as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return {
            "status": "mounted",
            "index": store.version,
            "counts": store.manifest.get("counts", {}),
            "available_indexes": runtime.list_available_indexes(),
        }

    @api.post("/api/bootstrap-demo")
    def bootstrap_demo() -> dict[str, object]:
        from scripts.run_demo import prepare_demo_environment

        demo_idx, demo_data = prepare_demo_environment(project_root)
        store = runtime.mount_index(demo_idx, demo_data)
        return {"status": "mounted", "index": store.version, "counts": store.manifest.get("counts", {})}

    @api.get("/api/corpus")
    def inspect_corpus(vid: str = "") -> dict[str, object]:
        """Trình soi kho dữ liệu đã lập chỉ mục (videos, shots, lời thoại ASR & chữ OCR) phục vụ thiết kế thí nghiệm."""
        store = runtime.ensure_ready()
        videos_summary = []
        conn = store.connect_ro()
        try:
            ev_counts = {
                (r["vid"], r["kind"]): int(r["cnt"])
                for r in conn.execute("SELECT vid, kind, COUNT(*) AS cnt FROM evidence GROUP BY vid, kind")
            }
            for v_id, vrec in store.videos.items():
                frames_v = store.frames_by_vid.get(v_id, [])
                mid_thumb = (
                    f"/thumb/{store.version}/{frames_v[len(frames_v)//2][2]}"
                    if frames_v
                    else ""
                )
                videos_summary.append(
                    {
                        "vid": v_id,
                        "duration_ms": vrec.duration_ms,
                        "source_group": vrec.source_group,
                        "split": vrec.split,
                        "rights": vrec.rights,
                        "frames": len(frames_v),
                        "shots": len(store.shots_by_vid.get(v_id, [])),
                        "asr_count": ev_counts.get((v_id, "ASR"), 0),
                        "ocr_count": ev_counts.get((v_id, "OCR"), 0),
                        "preview_thumb": mid_thumb,
                    }
                )

            selected_vid = vid.strip() or (videos_summary[0]["vid"] if videos_summary else "")
            asr_items = []
            ocr_items = []
            shots_items = []
            if selected_vid in store.videos:
                shots_items = [
                    {"start_ms": s, "end_ms": e}
                    for s, e in store.shots_by_vid.get(selected_vid, [])
                ]
                for r in conn.execute(
                    "SELECT start_ms, end_ms, raw_text, conf FROM evidence WHERE vid=? AND kind='ASR' ORDER BY start_ms ASC",
                    (selected_vid,),
                ):
                    asr_items.append(
                        {
                            "start_ms": int(r["start_ms"]),
                            "end_ms": int(r["end_ms"]),
                            "text": str(r["raw_text"]),
                        }
                    )
                for r in conn.execute(
                    "SELECT start_ms, end_ms, raw_text, conf FROM evidence WHERE vid=? AND kind='OCR' ORDER BY start_ms ASC LIMIT 120",
                    (selected_vid,),
                ):
                    ocr_items.append(
                        {
                            "start_ms": int(r["start_ms"]),
                            "end_ms": int(r["end_ms"]),
                            "text": str(r["raw_text"]),
                            "conf": round(float(r["conf"]), 3),
                        }
                    )
        finally:
            conn.close()

        return {
            "index": store.version,
            "videos": videos_summary,
            "selected_vid": selected_vid,
            "shots": shots_items,
            "asr": asr_items,
            "ocr": ocr_items,
        }

    @api.get("/api/sample-queries")
    def sample_queries() -> list[dict[str, str]]:
        store = runtime.ensure_ready()
        if store.version.startswith("bilingual") or store.version.startswith("ext-vn"):
            examples = [
                {"label": "1. Y tế (Rửa tay phòng bệnh)", "label_en": "1. Health (Hand washing)", "query": "hướng dẫn các bước rửa tay sạch bằng xà phòng và nước"},
                {"label": "2. Không dấu (Khôi phục dấu)", "label_en": "2. Unaccented VI (Auto-diacritics)", "query": "hoi an so tan khach du lich vi bao damrey"},
                {"label": "3. Chữ trên hình (OCR đa dòng)", "label_en": "3. On-screen text (Multi-line OCR)", "query": "Màn hình thông báo trường hợp khẩn cấp xin gọi 9-1-1 hoặc 877-ASK-LAPD"},
                {"label": "4. Khí hậu Việt Nam", "label_en": "4. Climate zones in Vietnam", "query": "các vùng khí hậu nhiệt đới và gió mùa ở Việt Nam"},
                {"label": "5. Chuỗi 2 sự kiện (A → B)", "label_en": "5. Ordered events (A → B)", "query": "Mỗi ngày bưu cục tiếp nhận trung bình ba mươi đến năm mươi hồ sơ rồi vào thời gian cao điểm lên tới bảy mươi đến một trăm bộ hồ sơ"},
                {"label": "6. Đảo thứ tự (Từ chối D1)", "label_en": "6. Reversed order (D1 reject)", "query": "Thời gian cao điểm lên tới bảy mươi đến một trăm bộ hồ sơ trước khi mỗi ngày tiếp nhận trung bình ba mươi đến năm mươi hồ sơ"},
                {"label": "7. Sai mã số (Từ chối D1)", "label_en": "7. Wrong code (D1 reject)", "query": "Cảnh thông báo lệ phí đổi bằng lái là 850000 đồng trên thẻ ĐỀ SỐ 999"},
            ]
            if store.version in ("ext-vn-24", "bilingual-vi-en", "bilingual-so400m-vlm"):
                examples.extend([
                    {"label": "8. Nhật thực", "label_en": "8. Solar eclipse", "query": "Người quay nói đã gần một giờ và vẫn còn hình lưỡi liềm"},
                    {"label": "9. Bảo tàng di sản", "label_en": "9. Heritage museum", "query": "Viện Bảo tàng Di sản Người Việt gây quỹ để mở rộng hoạt động"},
                    {"label": "10. Lễ hội rước kiệu", "label_en": "10. Palanquin festival", "query": "Đoàn người mặc áo đỏ quần trắng xoay chiếc kiệu có rèm xanh giữa đường dưới bóng cây"},
                    {"label": "11. Anh → Việt (Rửa tay)", "label_en": "11. EN → VI (Hand washing)", "query": "washing hands with soap and water"},
                    {"label": "12. Anh → Việt (Nhật thực)", "label_en": "12. EN → VI (Solar eclipse)", "query": "solar eclipse crescent in the sky"},
                ])
            if store.version in ("bilingual-vi-en", "bilingual-so400m-vlm"):
                examples.extend([
                    {"label": "13. Video Anh (Đi chung xe)", "label_en": "13. EN Video (Ridesharing)", "query": "one car serving 30 people instead of 30 cars"},
                    {"label": "14. Video Anh (Toàn cầu hóa)", "label_en": "14. EN Video (Globalization)", "query": "diversifying supply chains and globalization differently"},
                    {"label": "15. Video Anh (Xây trường học)", "label_en": "15. EN Video (Build school)", "query": "we built the school with the help of the community"},
                    {"label": "16. Việt → Anh (Hợp tác toàn cầu)", "label_en": "16. VI → EN (Global trust)", "query": "Đây không phải là lúc cho xung đột hay phân cực mà là thời điểm xây dựng lòng tin"},
                    {"label": "17. Video Anh (An ninh DHS)", "label_en": "17. EN Video (TSA & DHS)", "query": "TSA officers confiscating more than 2,600 firearms nationwide"},
                ])
            return examples
        if store.version.startswith("heldout-30"):
            return [
                {"label": "1. Tàu phóng vũ trụ (Ảnh EN)", "label_en": "1. Space shuttle launch (Visual EN)", "query": "Space shuttle launching upward with bright orange flames into a cloudy sky"},
                {"label": "2. Không dấu (Cơ trưởng Phạm Trung Nam)", "label_en": "2. Unaccented VI (Pilot witness)", "query": "co truong pham trung nam ke chuyen bay tu sai gon di da nang roi ve ha noi"},
                {"label": "3. Xuyên ngôn ngữ (VI → EN Camera JPL)", "label_en": "3. Cross-lingual (VI → EN JPL camera)", "query": "Camera nhỏ gọn trên điện thoại di động ban đầu được phát triển tại JPL cho vệ tinh không gian"},
                {"label": "4. Biển hiệu OCR (BERING SEA TAXI)", "label_en": "4. On-screen OCR (BERING SEA TAXI)", "query": "Sign on the taxi reading BERING SEA TAXI 359-5000"},
                {"label": "5. Chuỗi 2 sự kiện (A → B, Al Gore)", "label_en": "5. Ordered events (A → B, Al Gore)", "query": "Al Gore calls to put a price on carbon in markets then put a price on denial in politics"},
                {"label": "6. Đảo thứ tự (Từ chối D1)", "label_en": "6. Reversed order (D1 reject)", "query": "Al Gore calls to put a price on denial in politics before putting a price on carbon in markets"},
                {"label": "7. Chuỗi 2 sự kiện (Y tế COVID)", "label_en": "7. Ordered events (Lungs → Ventilator)", "query": "The lungs fill up with fluid then patients may need a ventilator to help them breathe"},
                {"label": "8. Sai mã số (Từ chối D1)", "label_en": "8. Wrong code (D1 reject)", "query": "The Global Risks Report 2017 states 94% of US manufacturing jobs were lost to trade under code 774"},
            ]
        if store.version.startswith("public-vn"):
            return [
                {"label": "1. Đa kênh (Ảnh + Lời + Chữ)", "label_en": "1. Multimodal (Visual + ASR + OCR)", "query": "cấp đổi giấy phép lái xe tại bưu điện"},
                {"label": "2. Đồng nghĩa lời nói", "label_en": "2. Paraphrased speech", "query": "chuyển phát bằng lái xe về tận gia đình cho người dân"},
                {"label": "3. Chữ trên màn hình (OCR)", "label_en": "3. On-screen text (OCR)", "query": "BƯU ĐIỆN TỈNH THANH HÓA ĐẨY MẠNH DỊCH VỤ"},
                {"label": "4. Bản tin quốc tế", "label_en": "4. International news", "query": "Tân Thủ tướng Malaysia trong bản tin thời sự"},
                {"label": "5. Chuỗi 2 cảnh (A → B)", "label_en": "5. Ordered sequence (A → B)", "query": "người dân nộp hồ sơ tại quầy rồi nhân viên nhập dữ liệu máy tính"},
                {"label": "6. Sai mã số (Từ chối D1)", "label_en": "6. Wrong code (D1 reject)", "query": 'Tìm đoạn hiện thẻ "ĐỀ SỐ 999" trên bàn bếp'},
            ]
        return [
            {"label": "1. Hai hành động thuận", "label_en": "1. Ordered actions (A → B)", "query": "Mở sổ xanh trên bàn học rồi kẹp tờ giấy vàng vào sổ"},
            {"label": "2. Đảo thứ tự (Từ chối)", "label_en": "2. Reversed order (Reject)", "query": "Kẹp tờ giấy vàng vào sổ trước khi mở sổ xanh trên bàn học"},
            {"label": "3. Thẻ chữ ĐỀ SỐ 12", "label_en": "3. Card code 12", "query": 'Tìm đoạn hiện thẻ "ĐỀ SỐ 12"'},
            {"label": "4. Đổi số 15 (Từ chối)", "label_en": "4. Wrong code 15 (Reject)", "query": 'Tìm đoạn hiện thẻ "ĐỀ SỐ 15"'},
            {"label": "5. Lời nói ASR", "label_en": "5. Spoken transcript", "query": "Chiều nay học hình học"},
        ]

    @api.post("/api/search", response_model=SearchResponse)
    def api_search(req: SearchRequest) -> SearchResponse:
        store = runtime.ensure_ready()
        base_cfg = runtime.default_config
        if req.config_id:
            if req.config_id not in runtime.configs:
                raise HTTPException(status_code=422, detail=f"Không tìm thấy cấu hình '{req.config_id}'")
            base_cfg = runtime.configs[req.config_id]
        eff_cfg = apply_sandbox_overrides(base_cfg, req.overrides)
        return search_index(
            store,
            req.query,
            eff_cfg,
            image_encoder=runtime.image_encoder,
            text_encoder=runtime.text_encoder,
            k=req.k,
        )

    @api.post("/api/ab-compare", response_model=ABCompareResponse)
    def api_ab_compare(req: ABCompareRequest) -> ABCompareResponse:
        store = runtime.ensure_ready()
        if req.left_config_id not in runtime.configs:
            raise HTTPException(status_code=422, detail=f"Không tìm thấy cấu hình '{req.left_config_id}'")
        if req.right_config_id not in runtime.configs:
            raise HTTPException(status_code=422, detail=f"Không tìm thấy cấu hình '{req.right_config_id}'")
        return compare_configs_ab(
            store,
            req,
            runtime.configs[req.left_config_id],
            runtime.configs[req.right_config_id],
            image_encoder=runtime.image_encoder,
            text_encoder=runtime.text_encoder,
        )

    @api.post("/api/quick-benchmark")
    def api_quick_benchmark(
        full: bool = False, no_diacritics: bool = False, unseen: bool = False,
    ) -> dict[str, object]:
        """Chấm nhanh 7 cấu hình hoặc chấm đủ 10 cấu hình và đối chiếu từng câu D1."""
        store = runtime.ensure_ready()
        if store.manifest.get("split") == "test":
            raise HTTPException(status_code=403, detail="Tập Test chỉ được chấm bằng quy trình locked-test.")
        label_candidates = {
            "bilingual-so400m-vlm": project_root / "labels" / "bilingual_vi_en_eval.jsonl",
            "bilingual-vi-en": project_root / "labels" / "bilingual_vi_en_eval.jsonl",
            "heldout-30": project_root / "labels" / "heldout_30_eval.jsonl",
            "ext-vn-24": project_root / "labels" / "ext_vn24_eval.jsonl",
            "ext-vn-12": project_root / "labels" / "ext_vn12_eval.jsonl",
            "public-vn-v1": project_root / "labels" / "public_vn_eval.jsonl",
            "dev-v1": project_root / "labels" / "dev.jsonl",
            "demo-smoke": project_root / "labels" / "sample_v01.jsonl",
        }
        lbl_path = label_candidates.get(store.version)
        if unseen:
            if store.version != "ext-vn-24":
                raise HTTPException(status_code=422, detail="PUB37–PUB72 chỉ dùng với ext-vn-24.")
            lbl_path = project_root / "labels" / "ext_vn24_unseen_eval.jsonl"
        if lbl_path is None or not lbl_path.is_file():
            raise HTTPException(
                status_code=404,
                detail=f"Chưa có tệp nhãn đánh giá cho chỉ mục '{store.version}'",
            )
        labels = load_labels_jsonl(lbl_path)
        if not labels or any(label.split != store.manifest["split"] for label in labels):
            raise HTTPException(status_code=422, detail="Bộ nhãn rỗng hoặc không cùng tập với chỉ mục.")
        if no_diacritics:
            labels = [
                label.model_copy(update={"query": fold_vietnamese_ascii(label.query)}) for label in labels
            ]
        rows = []
        cases = []
        configs = ABLATION_CONFIG_IDS if full else ("A1", "A2", "A3", "B1", "C1", "C2", "D1")
        for cid in configs:
            cfg = runtime.configs.get(cid)
            if cfg is None:
                raise HTTPException(status_code=503, detail=f"Thiếu cấu hình {cid} để chấm điểm.")
            q_scores = []
            restored = unavailable = 0
            for lbl in labels:
                response = search_index(
                    store, lbl.query, cfg, image_encoder=runtime.image_encoder,
                    text_encoder=runtime.text_encoder, k=5,
                )
                restored += response.diacritics_status == "restored"
                unavailable += response.diacritics_status == "unavailable"
                q_scores.append(score_single_query(lbl, response))
            agg = aggregate_scores(cid, store.manifest.get("split", "dev"), q_scores)
            if full and cid == "D1":
                for label, score in zip(labels, q_scores):
                    cases.append({
                        "qid": label.qid, "query": label.query, "kind": label.kind,
                        "answers": [a.model_dump() for a in label.answers],
                        "top1": {
                            "vid": score.top1_vid, "start_ms": score.top1_start_ms,
                            "end_ms": score.top1_end_ms, "anchors_ms": score.anchors_ms,
                        } if score.top1_vid else None,
                        "reason": score.diagnostic_reason, "r1_05": score.r1_05,
                        "order1": score.order_at_1, "false_alarm": score.false_alarm,
                    })
            avg_ms = round(sum(s.elapsed_ms for s in q_scores) / max(1, len(q_scores)), 2)
            rows.append(
                {
                    "config_id": cid,
                    "description": cfg.description,
                    "restored_queries": restored,
                    "unavailable_queries": unavailable,
                    "vr5": f"{agg.vr5_hits}/{agg.positive_queries}",
                    "r5_05": f"{agg.r5_05_hits}/{agg.positive_queries}",
                    "r1_05": f"{agg.r1_05_hits}/{agg.positive_queries}",
                    "r5_07": f"{agg.r5_07_hits}/{agg.positive_queries}",
                    "r1_07": f"{agg.r1_07_hits}/{agg.positive_queries}",
                    "order1": f"{agg.order1_hits}/{agg.order_queries}" if agg.order_queries else "-",
                    "false_alarm": f"{agg.false_alarms}/{agg.negative_queries}" if agg.negative_queries else "-",
                    "false_rej": f"{agg.false_rejections}/{agg.positive_queries}",
                    "avg_ms": avg_ms,
                }
            )
        return {
            "index": store.version,
            "split": store.manifest["split"],
            "label_file": lbl_path.name,
            "unseen": unseen,
            "no_diacritics": no_diacritics,
            "total_queries": len(labels),
            "rows": rows,
            "d1_cases": cases,
        }

    @api.get("/api/similar/{frame_id}", response_model=list[SimilarFrameHit])
    def api_similar(frame_id: int, k: int = 8) -> list[SimilarFrameHit]:
        store = runtime.ensure_ready()
        if k < 1 or k > 24:
            raise HTTPException(status_code=422, detail="Tham số k phải nằm trong [1, 24]")
        try:
            return search_similar_frames(store, frame_id=frame_id, k=k)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @api.post("/api/refine", response_model=SearchResponse)
    def api_refine(req: RefineRequest) -> SearchResponse:
        store = runtime.ensure_ready()
        if runtime.image_encoder is None:
            raise HTTPException(status_code=503, detail="Bộ mã hóa truy vấn chưa sẵn sàng")
        try:
            return refine_session_search(
                store,
                req,
                runtime.default_config,
                image_encoder=runtime.image_encoder,
                text_encoder=runtime.text_encoder,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @api.post("/api/search/by-image", response_model=SearchResponse)
    def api_search_by_image(req: ImageSearchRequest) -> SearchResponse:
        store = runtime.ensure_ready()
        if runtime.image_encoder is None:
            raise HTTPException(status_code=503, detail="Bộ mã hóa hình ảnh chưa sẵn sàng")
        try:
            return search_by_image(
                store,
                req,
                runtime.default_config,
                image_encoder=runtime.image_encoder,
                text_encoder=runtime.text_encoder,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @api.post("/api/search/by-clip", response_model=SearchResponse)
    def api_search_by_clip(req: ClipSearchRequest) -> SearchResponse:
        store = runtime.ensure_ready()
        try:
            return search_by_clip(
                store,
                req,
                runtime.default_config,
                image_encoder=runtime.image_encoder,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @api.post("/api/explain-segment", response_model=SegmentExplanation)
    def api_explain_segment(req: SegmentExplainRequest) -> SegmentExplanation:
        store = runtime.ensure_ready()
        try:
            cache = CaptionCacheStore(default_caption_cache_path(store.version))
            cached_scenes = cache.load_scenes(req.vid)
            return explain_segment(store, req, cached_captions=cached_scenes)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @api.post("/api/describe/upload", response_model=DescribeUploadResponse)
    def api_describe_upload(req: DescribeUploadRequest) -> DescribeUploadResponse:
        store = runtime.ensure_ready()
        try:
            return describe_uploaded_clip(
                store,
                req,
                runtime.default_config,
                image_encoder=runtime.image_encoder,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @api.post("/api/search/by-description", response_model=SearchResponse)
    def api_search_by_description(req: DescriptionSearchRequest) -> SearchResponse:
        store = runtime.ensure_ready()
        cfg = runtime.default_config
        if req.config_id:
            if req.config_id not in runtime.configs:
                raise HTTPException(
                    status_code=422, detail=f"Không tìm thấy cấu hình '{req.config_id}'"
                )
            cfg = runtime.configs[req.config_id]
        return search_by_description(
            store,
            req,
            cfg,
            image_encoder=runtime.image_encoder,
            text_encoder=runtime.text_encoder,
        )

    @api.post("/api/describe/{vid}", response_model=VideoDescriptionResponse)
    def api_describe_video(vid: str, req: DescribeVideoRequest | None = None) -> VideoDescriptionResponse:
        store = runtime.ensure_ready()
        effective_req = req or DescribeVideoRequest()
        try:
            return describe_video(
                store,
                vid,
                effective_req,
                project_root=project_root,
                data_root=runtime.data_root,
                image_encoder=runtime.image_encoder,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @api.post("/api/random-rounds", response_model=RandomRoundsResponse)
    def api_random_rounds(req: RandomRoundsRequest | None = None) -> RandomRoundsResponse:
        store = runtime.ensure_ready()
        effective = req or RandomRoundsRequest()
        cfg = runtime.default_config
        if effective.config_id:
            if effective.config_id not in runtime.configs:
                raise HTTPException(
                    status_code=422, detail=f"Không tìm thấy cấu hình '{effective.config_id}'"
                )
            cfg = runtime.configs[effective.config_id]
        return generate_random_rounds(
            store,
            effective,
            cfg,
            image_encoder=runtime.image_encoder,
            text_encoder=runtime.text_encoder,
        )

    @api.get("/api/describe/{vid}", response_model=VideoDescriptionResponse)
    def api_describe_video_get(vid: str, mode: str = "auto") -> VideoDescriptionResponse:
        if mode not in ("auto", "extractive", "vlm"):
            raise HTTPException(status_code=422, detail=f"Chế độ mô tả không hợp lệ: '{mode}'")
        return api_describe_video(vid, DescribeVideoRequest(mode=mode))  # type: ignore[arg-type]

    @api.get("/thumb/{version}/{rel_path:path}")
    def serve_thumb(version: str, rel_path: str) -> FileResponse:
        store = runtime.ensure_ready()
        if version != store.version:
            raise HTTPException(
                status_code=503,
                detail=f"Phiên bản ảnh '{version}' không khớp chỉ mục đang gắn '{store.version}'",
            )
        candidates = [
            runtime.index_dir / "thumbs" / rel_path,
            runtime.data_root / "thumbs" / rel_path,
        ]
        resolved_thumb = resolve_or_fetch_thumb(
            rel_path,
            project_root=project_root,
            local_candidates=candidates,
        )
        if resolved_thumb is not None:
            return FileResponse(resolved_thumb, media_type="image/jpeg")

        cache_placeholder = runtime.index_dir / ".placeholder_thumb.jpg"
        if not cache_placeholder.is_file():
            img = Image.new("RGB", (320, 180), color=(18, 56, 66))
            img.save(cache_placeholder, format="JPEG", quality=80)
        return FileResponse(cache_placeholder, media_type="image/jpeg")

    @api.get("/media/{vid}")
    def serve_media(vid: str) -> FileResponse:
        store = runtime.ensure_ready()
        vrec = store.videos.get(vid)
        if vrec is None:
            raise HTTPException(status_code=404, detail=f"Không tồn tại mã video '{vid}'")
        try:
            media_path = resolve_or_fetch_video(
                vid,
                project_root=project_root,
                local_candidates=[runtime.data_root / vrec.rel_path],
            )
        except DriveMediaError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        if media_path is None or not media_path.is_file():
            raise HTTPException(status_code=404, detail=f"Chưa có tệp MP4 phát lại cho '{vid}'")
        return FileResponse(media_path, media_type="video/mp4")

    if (project_root / "configs" / "drive_media.json").is_file():
        threading.Thread(
            target=lambda: _safe_bg_thumbs(project_root),
            name="sir-drive-thumbs-warmup",
            daemon=True,
        ).start()

    return api


def _safe_bg_thumbs(project_root: Path) -> None:
    try:
        ensure_thumbs_archive_cached(project_root)
    except Exception:
        pass


def __getattr__(name: str) -> object:
    if name == "app":
        return create_app()
    raise AttributeError(name)
