"""Công cụ gán nhãn mốc thời gian video trên trình duyệt (`python -m sir.labeler`).

- Nạp danh sách mã câu (`D001–D048`, `T001–T072`), video gợi ý, nhóm câu và cờ gán lại 48h.
- Hỗ trợ 3 chế độ ghi tách biệt: `dev` (`labels/dev.jsonl`), `test` (`labels/test.jsonl`),
  và `relabel_48h` (`labels/relabel_48h.jsonl`, ẩn mốc gán lần đầu để đo độ đồng thuận `tIoU`).
- Phát video MP4 qua HTTP 206 Byte-Range.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET
import zipfile

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse
import uvicorn

from sir import __version__
from sir.contracts import QueryKind, QueryLabel
from sir.ingest import probe_media_info
from sir.drive_media import (
    DriveMediaError,
    DriveMediaManifest,
    default_drive_manifest_path,
    resolve_or_fetch_video,
)


EXCEL_KIND_MAP: dict[str, QueryKind] = {
    "Thứ tự": "order",
    "Hình ảnh": "image",
    "Lời nói": "speech",
    "Chữ": "ocr",
    "Câu âm": "none",
}


@dataclass(frozen=True)
class QuerySlotSpec:
    qid: str
    split: str          # 'dev' hoặc 'test'
    suggested_vid: str  # 'V01'..'V30' hoặc 'Toàn kho'
    kind: QueryKind
    kind_vi: str
    guide: str
    review_rule: str    # 'Kiểm tra mốc' | 'Gán lại sau 48 giờ' | 'Rà cả kho cùng tập'
    pair_id: str | None
    relabel_48h: bool


@dataclass(frozen=True)
class SceneScriptInfo:
    vid: str
    split: str
    context_name: str
    ordered_actions: str
    ocr_card: str
    speech_line: str


def _load_specs_from_json_schema(schema_path: Path) -> tuple[list[QuerySlotSpec], dict[str, SceneScriptInfo]]:
    raw = json.loads(schema_path.read_text(encoding="utf-8"))
    scenes: dict[str, SceneScriptInfo] = {}
    for vid, sc in (raw.get("scenes") or {}).items():
        scenes[str(vid)] = SceneScriptInfo(
            vid=str(sc["vid"]),
            split=str(sc["split"]),
            context_name=str(sc.get("context_name", "")),
            ordered_actions=str(sc.get("ordered_actions", "")),
            ocr_card=str(sc.get("ocr_card", "")),
            speech_line=str(sc.get("speech_line", "")),
        )
    slots: list[QuerySlotSpec] = []
    for sp in raw.get("slots") or []:
        slots.append(
            QuerySlotSpec(
                qid=str(sp["qid"]),
                split=str(sp["split"]),
                suggested_vid=str(sp["suggested_vid"]),
                kind=sp["kind"],
                kind_vi=str(sp["kind_vi"]),
                guide=str(sp.get("guide", "")),
                review_rule=str(sp.get("review_rule", "")),
                pair_id=sp.get("pair_id"),
                relabel_48h=bool(sp.get("relabel_48h", False)),
            )
        )
    return slots, scenes


def load_specs_from_excel(xlsx_path: Path) -> tuple[list[QuerySlotSpec], dict[str, SceneScriptInfo]]:
    """Đọc danh sách mã câu và kịch bản cảnh từ tệp `.xlsx` (hoặc `thesis_brain/*.xlsx`),
    lùi về `configs/labeler_slots_schema.json` khi không có tệp bảng tính.
    """
    candidates = [
        xlsx_path,
        xlsx_path.parent / "thesis_brain" / xlsx_path.name,
        xlsx_path.parent / "thesis_brain" / "Theo-doi-Scene-Intelligence-Retrieval.xlsx",
    ]
    actual_xlsx = next((p for p in candidates if p.is_file()), None)
    if actual_xlsx is None:
        schema_cand = xlsx_path.parent / "configs" / "labeler_slots_schema.json"
        if schema_cand.is_file():
            return _load_specs_from_json_schema(schema_cand)
        return [], {}
    xlsx_path = actual_xlsx

    ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    rel_attr = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"

    with zipfile.ZipFile(xlsx_path, "r") as zf:
        ss_root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
        shared = ["".join(si.itertext()) for si in ss_root.findall("s:si", ns)]

        wb = ET.fromstring(zf.read("xl/workbook.xml"))
        rels = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
        rmap = {
            r.attrib["Id"]: (
                r.attrib["Target"].lstrip("/")
                if r.attrib["Target"].startswith("/")
                else "xl/" + r.attrib["Target"]
            )
            for r in rels
        }
        sheet_paths = {
            sh.attrib["name"]: rmap[sh.attrib[rel_attr]] for sh in wb.findall(".//s:sheet", ns)
        }

        def _read_row_dict(sheet_xml_bytes: bytes, min_row: int, max_row: int) -> list[dict[str, str]]:
            root = ET.fromstring(sheet_xml_bytes)
            rows_out: list[dict[str, str]] = []
            for row_el in root.findall(".//s:sheetData/s:row", ns):
                r_idx = int(row_el.attrib.get("r", "0"))
                if not (min_row <= r_idx <= max_row):
                    continue
                vals: dict[str, str] = {}
                for c in row_el.findall("s:c", ns):
                    ref = c.attrib.get("r", "")
                    col = "".join(ch for ch in ref if ch.isalpha())
                    t_attr = c.attrib.get("t", "")
                    v_el = c.find("s:v", ns)
                    if t_attr == "s" and v_el is not None and v_el.text is not None:
                        vals[col] = shared[int(v_el.text)]
                    elif t_attr == "inlineStr":
                        vals[col] = "".join(c.itertext())
                    elif v_el is not None and v_el.text is not None:
                        vals[col] = v_el.text
                if vals.get("B"):
                    rows_out.append(vals)
            return rows_out

        scenes: dict[str, SceneScriptInfo] = {}
        if "Cảnh quay" in sheet_paths:
            for r in _read_row_dict(zf.read(sheet_paths["Cảnh quay"]), 7, 36):
                vid = r.get("B", "").strip()
                if vid:
                    scenes[vid] = SceneScriptInfo(
                        vid=vid,
                        split=r.get("C", "").strip().lower(),
                        context_name=r.get("D", "").strip(),
                        ordered_actions=r.get("E", "").strip(),
                        ocr_card=r.get("F", "").strip(),
                        speech_line=r.get("G", "").strip(),
                    )

        slots: list[QuerySlotSpec] = []
        if "Gán nhãn" in sheet_paths:
            for r in _read_row_dict(zf.read(sheet_paths["Gán nhãn"]), 7, 126):
                qid = r.get("B", "").strip()
                split_str = r.get("C", "").strip().lower()
                vid_hint = r.get("D", "").strip()
                kind_vi = r.get("E", "").strip()
                guide = r.get("F", "").strip()
                review = r.get("G", "").strip()
                pair_raw = r.get("J", "").strip()
                if not qid or kind_vi not in EXCEL_KIND_MAP:
                    continue
                pair_id = pair_raw if pair_raw and pair_raw != "—" else None
                slots.append(
                    QuerySlotSpec(
                        qid=qid,
                        split=split_str,
                        suggested_vid=vid_hint,
                        kind=EXCEL_KIND_MAP[kind_vi],
                        kind_vi=kind_vi,
                        guide=guide,
                        review_rule=review,
                        pair_id=pair_id,
                        relabel_48h=("48" in review),
                    )
                )

    return slots, scenes


def _read_existing_jsonl_map(path: Path) -> dict[str, dict[str, object]]:
    if not path.is_file():
        return {}
    out: dict[str, dict[str, object]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        obj = json.loads(s)
        out[str(obj["qid"])] = obj
    return out


def _write_jsonl_atomic(path: Path, records_by_qid: dict[str, dict[str, object]], ordered_qids: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".jsonl.tmp")
    lines: list[str] = []
    seen: set[str] = set()
    for qid in ordered_qids:
        if qid in records_by_qid:
            lines.append(json.dumps(records_by_qid[qid], ensure_ascii=False))
            seen.add(qid)
    for qid, rec in sorted(records_by_qid.items()):
        if qid not in seen:
            lines.append(json.dumps(rec, ensure_ascii=False))
    tmp.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    os.replace(tmp, path)


def create_labeler_app(
    *,
    project_root: str | Path | None = None,
    xlsx_path: str | Path | None = None,
    data_root: str | Path | None = None,
    labels_dir: str | Path | None = None,
) -> FastAPI:
    root = Path(project_root or Path(__file__).resolve().parent.parent).resolve()
    wb_path = Path(xlsx_path or (root / "Theo-doi-Context-Video-Retrieval.xlsx")).resolve()
    d_root = Path(data_root or (root / "data")).resolve()
    l_dir = Path(labels_dir or (root / "labels")).resolve()

    slots, scenes = load_specs_from_excel(wb_path)
    slot_map = {s.qid: s for s in slots}
    ordered_by_mode: dict[str, list[str]] = {
        "dev": [s.qid for s in slots if s.split == "dev"],
        "test": [s.qid for s in slots if s.split == "test"],
        "relabel_48h": [s.qid for s in slots if s.relabel_48h],
    }

    def _target_jsonl(mode: str) -> Path:
        if mode == "dev":
            return l_dir / "dev.jsonl"
        if mode == "test":
            return l_dir / "test.jsonl"
        if mode == "relabel_48h":
            return l_dir / "relabel_48h.jsonl"
        raise HTTPException(status_code=422, detail=f"Chế độ không hợp lệ: {mode}")

    app = FastAPI(title="SIR Labeler", version=__version__)
    html_path = Path(__file__).resolve().parent / "static" / "labeler.html"

    @app.get("/", response_class=HTMLResponse)
    def serve_labeler_ui() -> HTMLResponse:
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    @app.get("/api/labeler/state")
    def get_state(mode: str = "dev") -> dict[str, object]:
        target_file = _target_jsonl(mode)
        saved_map = _read_existing_jsonl_map(target_file)

        # Chế độ gán lại mù sau 48 giờ: giữ lại nội dung câu hỏi gốc nếu đã nhập,
        # nhưng bỏ trống answers để người gán không nhìn thấy mốc thời gian cũ.
        blind_prompts: dict[str, str] = {}
        if mode == "relabel_48h":
            for src_file in (l_dir / "dev.jsonl", l_dir / "test.jsonl"):
                for qid, obj in _read_existing_jsonl_map(src_file).items():
                    blind_prompts[qid] = str(obj.get("query", ""))

        mode_slots: list[dict[str, object]] = []
        for qid in ordered_by_mode.get(mode, []):
            sp = slot_map[qid]
            item = asdict(sp)
            if qid in saved_map:
                item["saved"] = saved_map[qid]
            elif mode == "relabel_48h" and qid in blind_prompts:
                item["blind_query_only"] = blind_prompts[qid]
            mode_slots.append(item)

        # Liệt kê danh sách tệp video thực tế hiện có trong `data/playback`, `data/raw` hoặc trên Google Drive
        available_videos: list[str] = []
        local_self_vids: set[str] = set()
        for sub in ("playback", "raw"):
            folder = d_root / sub
            if folder.is_dir():
                for vid_f in sorted(folder.iterdir()):
                    if vid_f.is_file() and vid_f.suffix.lower() in (".mp4", ".mov", ".mkv", ".webm"):
                        if vid_f.stem not in available_videos:
                            available_videos.append(vid_f.stem)
                        if vid_f.stem in scenes:
                            local_self_vids.add(vid_f.stem)
        drive_mf = DriveMediaManifest.load(default_drive_manifest_path(root))
        for d_vid in sorted(drive_mf.videos.keys()):
            if d_vid not in available_videos:
                available_videos.append(d_vid)

        dev_vids_expected = {k for k, sc in scenes.items() if sc.split == "dev"}
        test_vids_expected = {k for k, sc in scenes.items() if sc.split == "test"}
        recording_progress = {
            "total_expected": len(scenes),
            "recorded_total": len(local_self_vids),
            "dev_recorded": len(local_self_vids & dev_vids_expected),
            "dev_expected": len(dev_vids_expected),
            "test_recorded": len(local_self_vids & test_vids_expected),
            "test_expected": len(test_vids_expected),
        }

        return {
            "mode": mode,
            "target_file": str(target_file.relative_to(root)) if target_file.is_relative_to(root) else str(target_file),
            "total_slots": len(mode_slots),
            "completed_slots": len(saved_map),
            "available_videos": available_videos,
            "recording_progress": recording_progress,
            "scenes": {k: asdict(v) for k, v in scenes.items()},
            "slots": mode_slots,
        }

    @app.post("/api/labeler/save")
    def save_label(payload: dict[str, object]) -> dict[str, object]:
        mode = str(payload.get("mode", "dev"))
        record_raw = payload.get("record")
        if not isinstance(record_raw, dict):
            raise HTTPException(status_code=422, detail="Thiếu trường record")

        try:
            validated = QueryLabel.model_validate(record_raw)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Nhãn chưa hợp lệ: {exc}") from exc

        if validated.qid in slot_map:
            expected_slot = slot_map[validated.qid]
            if validated.split != expected_slot.split or validated.kind != expected_slot.kind:
                raise HTTPException(
                    status_code=422,
                    detail=f"Mã {validated.qid} bắt buộc thuộc tập '{expected_slot.split}', nhóm '{expected_slot.kind}' theo sổ Excel",
                )
            if validated.pair_id != expected_slot.pair_id:
                raise HTTPException(
                    status_code=422,
                    detail=f"Mã {validated.qid} bắt buộc có pair_id={expected_slot.pair_id!r} theo sổ Excel",
                )

        target_file = _target_jsonl(mode)
        saved_map = _read_existing_jsonl_map(target_file)
        saved_map[validated.qid] = validated.model_dump(mode="json")
        _write_jsonl_atomic(target_file, saved_map, ordered_by_mode.get(mode, []))
        return {"status": "saved", "qid": validated.qid, "completed_slots": len(saved_map)}

    @app.post("/api/labeler/upload/{vid}")
    async def upload_raw_video(vid: str, request: Request, filename: str = "video.mp4") -> dict[str, object]:
        vid_clean = vid.strip().upper()
        if vid_clean not in scenes:
            raise HTTPException(status_code=422, detail=f"Mã video '{vid}' không thuộc danh sách V01-V30")
        ext = Path(filename or "video.mp4").suffix.lower()
        if ext not in (".mp4", ".mov", ".mkv", ".webm"):
            raise HTTPException(status_code=422, detail=f"Định dạng '{ext}' chưa hỗ trợ (dùng .mp4, .mov, .mkv, .webm)")

        raw_dir = d_root / "raw"
        raw_dir.mkdir(parents=True, exist_ok=True)
        for old_ext in (".mp4", ".mov", ".mkv", ".webm"):
            old_p = raw_dir / f"{vid_clean}{old_ext}"
            if old_p.is_file() and old_ext != ext:
                old_p.unlink()

        dst = raw_dir / f"{vid_clean}{ext}"
        tmp = raw_dir / f".{vid_clean}{ext}.tmp"
        total_bytes = 0
        try:
            with tmp.open("wb") as out_f:
                async for chunk in request.stream():
                    if chunk:
                        out_f.write(chunk)
                        total_bytes += len(chunk)
            if total_bytes == 0:
                raise HTTPException(status_code=422, detail="Tệp video tải lên bị rỗng")
            os.replace(tmp, dst)
        finally:
            if tmp.exists():
                tmp.unlink(missing_ok=True)

        duration_s: float | None = None
        duration_ok: bool | None = None
        has_audio: bool | None = None
        warning = ""
        try:
            info = probe_media_info(dst)
            duration_s = round(info.duration_ms / 1000.0, 1)
            duration_ok = 180_000 <= info.duration_ms <= 300_000
            has_audio = bool(info.has_audio)
            if not duration_ok:
                warning = f"Thời lượng {duration_s}s nằm ngoài chuẩn 180-300s (3-5 phút)."
            elif not has_audio:
                warning = "Video không có luồng âm thanh."
        except Exception as exc:
            warning = f"Chưa đọc được thông số ffprobe ({exc})."

        return {
            "status": "uploaded",
            "vid": vid_clean,
            "path": str(dst.relative_to(root)) if dst.is_relative_to(root) else str(dst),
            "duration_s": duration_s,
            "duration_ok": duration_ok,
            "has_audio": has_audio,
            "warning": warning,
        }

    @app.get("/media/{vid}")
    def serve_video(vid: str) -> FileResponse:
        cands = [
            (d_root / sub / f"{vid}{ext}").resolve()
            for sub in ("playback", "raw")
            for ext in (".mp4", ".mov", ".webm", ".mkv")
        ]
        try:
            resolved = resolve_or_fetch_video(vid, project_root=root, local_candidates=cands)
        except DriveMediaError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        if resolved is not None and resolved.is_file():
            media_t = "video/mp4" if resolved.suffix.lower() in (".mp4", ".mov") else "application/octet-stream"
            return FileResponse(resolved, media_type=media_t)
        raise HTTPException(
            status_code=404,
            detail=f"Chưa tìm thấy {vid}.mp4 trong data/raw/ hoặc data/playback/",
        )

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Chạy công cụ gán nhãn mốc thời gian trên 127.0.0.1")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8010)
    args = parser.parse_args()

    app = create_labeler_app()
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
