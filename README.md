# Context Video Retrieval

Local bilingual (Vietnamese–English) video moment retrieval across visual frames, speech transcripts, and on-screen text. Vietnamese guide: [README_VI.md](README_VI.md).

Given a Vietnamese (with or without diacritics), English, or mixed VI–EN query describing visual actions, paraphrased speech, on-screen codes, or ordered event sequences (`"A rồi B"`, `"Trước khi B, thì A"`, `"After A, B"`), the system locates `[start_ms, end_ms)` segments across a video collection. It returns `no_match` when an event sequence is reversed or a required code/number is absent.

## Bilingual High-Tier & Standard Indexes (`bilingual-so400m-vlm` & `bilingual-vi-en`, 30 videos)

The repository ships two ready-to-use 30-video bilingual indexes (`EXT01–EXT24` Vietnamese + `EN01–EN06` English, [`docs/Nguon-video-Bilingual-VI-EN.md`](docs/Nguon-video-Bilingual-VI-EN.md)), both selectable directly from the web header:

1. **`index/bilingual-so400m-vlm` (default high-tier VLM index, `17.5 MB`):** Encodes all 2,971 frames at `384×384` with `google/siglip2-so400m-patch14-384` (1,152-d, FP16) plus **166 bilingual scene captions** generated offline by `Qwen2.5-VL-7B-Instruct` (`4-bit NF4` on RTX 2070, embedded alongside 416 speech segments via `intfloat/multilingual-e5-base`). On pure visual retrieval (`A1`, `Ext-VN-24`), `SO400M-384` improves `R@5@0.5` from `23/60` to `27/60` (`+6.7 pp`) and solves silent visual scenes missed by `Base-224` (e.g., `PUB55` dashcam `EXT16` reaches `R@1 >= 0.7`), while serving pre-indexed `Qwen2.5-VL-7B` descriptions directly in `Video ↔ Description` without loading a VLM at inference time (~`2.9 GB` VRAM, `159.8 ms` `p95`, `20/20` `VR@5`, `18/20` `R@1@0.5`, `14/20` `R@1@0.7`, `2/2` `Order@1`, `0/4` false alarms on [`labels/bilingual_vi_en_eval.jsonl`](labels/bilingual_vi_en_eval.jsonl), `27/30` = `90.0%` on unseen `Ext-VN-24`). Full comparison: [`docs/Bao-cao-Nang-tang-SO400M-VLM.md`](docs/Bao-cao-Nang-tang-SO400M-VLM.md), [`benchmarks/bilingual_so400m_vlm/`](benchmarks/bilingual_so400m_vlm/).
2. **`index/bilingual-vi-en` (lightweight Base-224 tier, `12.6 MB`):** Uses `google/siglip2-base-patch16-224` (768-d) + `intfloat/multilingual-e5-base` (~`1.7 GB` VRAM, `113.9 ms` `p95`). On [`labels/bilingual_vi_en_eval.jsonl`](labels/bilingual_vi_en_eval.jsonl) with frozen `Ext-VN-12` weights, `D1` reaches `20/20` (`100%`) `VR@5`, `19/20` (`95.0%`) `R@1@0.5`, `14/20` (`70.0%`) `R@1@0.7`, `2/2` `Order@1`, `0/4` false alarms, and `0/20` false rejections ([`docs/Bao-cao-Thu-nghiem-Bilingual-VI-EN.md`](docs/Bao-cao-Thu-nghiem-Bilingual-VI-EN.md), [`benchmarks/bilingual_vi_en/`](benchmarks/bilingual_vi_en/)).

## Independent Held-Out Evaluation on `Heldout-30` (30 disjoint videos, 60 queries)

To test true zero-shot generalization without modifying code, thresholds, or reranker weights, [`index/heldout-30`](index/heldout-30) indexes 30 completely disjoint Wikimedia Commons videos (`HO01–HO30`, 0/30 overlap with `EXT01–EXT24` and `EN01–EN06`, [`docs/Nguon-video-Heldout-30.md`](docs/Nguon-video-Heldout-30.md)) evaluated once on a balanced 60-query set ([`labels/heldout_30_eval.jsonl`](labels/heldout_30_eval.jsonl): 12 each of `image`, `speech`, `ocr`, `order`, and `none`, including 6 reversed-order pairs `HO_P01–HO_P06`):

| Tier (frozen `Ext-VN-12` weights) | Config | VR@5 | R@5 (≥0.5) | R@1 (≥0.5) | R@1 (≥0.7) | Order@1 | False Alarm | False Rej. | `p95` |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Base-224` (`index/heldout-30`, accented) | `C2` | 46/48 | 40/48 | 33/48 | 17/48 | 10/12 | 9/12 | 0/48 | - |
| `Base-224` (`index/heldout-30`, accented) | `D1` | **46/48** (`95.8%`) | 35/48 | 28/48 | 14/48 | 8/12 | **2/12** | 5/48 | `99.1 ms` |
| `Base-224` (`index/heldout-30`, unaccented) | `D1` | **46/48** (`95.8%`) | 33/48 | 27/48 | 15/48 | 8/12 | **2/12** | 6/48 | `111.9 ms` |
| `SO400M-384` (`runs/heldout-30-so400m`, accented) | `D1` | **47/48** (`97.9%`) | 34/48 | **29/48** | **16/48** | **9/12** | **1/12** | 5/48 | `126.5 ms` |
| `SO400M-384` (`runs/heldout-30-so400m`, unaccented) | `D1` | **47/48** (`97.9%`) | 34/48 | **29/48** | **18/48** | **9/12** | **1/12** | 6/48 | `140.2 ms` |

All 6/6 wrong-number and absent-topic negatives were rejected (`0/6` false alarms on both tiers). All 5/5 `D1` false rejections stem from one un-tuned formatting gap (`1400` vs `"1,400"` / `"3.000"` thousands separators in `missing_number_token`). Full tables and error analysis: [`docs/Bao-cao-Thu-nghiem-Heldout-30.md`](docs/Bao-cao-Thu-nghiem-Heldout-30.md), [`benchmarks/heldout_30/`](benchmarks/heldout_30/).

## Public Evaluation on `Ext-VN-24` (24 videos, 72 queries)

The Vietnamese benchmark index (`index/ext-vn-24`) spans 24 Wikimedia Commons videos (42m 22s total), 2,541 frames at 1 fps, 620 sliding windows, 612 `PySceneDetect` shots, 338 `PhoWhisper` speech segments, and 2,360 `VietOCR` text lines. The web benchmark can score all 72 queries ([`labels/ext_vn24_eval.jsonl`](labels/ext_vn24_eval.jsonl)) or only the 36 new queries on `EXT13–EXT24` ([`labels/ext_vn24_unseen_eval.jsonl`](labels/ext_vn24_unseen_eval.jsonl)). Both runs search all 24 videos using `D1` with frozen weights trained on `Ext-VN-12`.

| Evaluation set (`D1`, frozen `Ext-VN-12` weights) | Accented `R@1 ≥ 0.5` | Unaccented `R@1 ≥ 0.5` | Accented `R@1 ≥ 0.7` | Order@1 | False alarms | False rej. | `p95` (acc / plain) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 36 new queries (`PUB37–PUB72`) | 27/30 (`90.0%`) | 24/30 (`80.0%`) | 19/30 (`63.3%`) | 6/6 | 0/6 | 0/30 | `126.3 / 136.7 ms` |
| All 72 queries (`PUB01–PUB72`) | 57/60 (`95.0%`) | 54/60 (`90.0%`) | 45/60 (`75.0%`) | 12/12 | 0/12 | 0/60 | `130.7 / 150.6 ms` |

`R@1` requires matching the target video with `tIoU >= 0.5` (or `0.7`) over positive queries. New annotations on `EXT13–EXT24` were drafted with 1 fps frames and ASR/OCR transcripts and have not yet gone through independent blind relabeling. Full 10-configuration tables, error notes, and 24-fold `LOVO-CV` results are in [`docs/Bao-cao-Thu-nghiem-Ext-VN-24.md`](docs/Bao-cao-Thu-nghiem-Ext-VN-24.md), [`benchmarks/ext_vn24/`](benchmarks/ext_vn24/), and [`docs/Nguon-video-Ext-VN-24.md`](docs/Nguon-video-Ext-VN-24.md).

![Web search interface and 10-configuration ablation table](assets/ui_benchmark_bilingual.png)

## 10-Configuration Ablation on `Ext-VN-12` (12 videos, 36 queries)

`Ext-VN-12` (`EXT01–EXT12`, 21.5 min, 30 positive + 6 negative queries) was used to develop the retrieval pipeline and fit the 10-feature pairwise linear reranker (`configs/reranker_d1.json`). On the first untouched run over `EXT05–EXT12` (`24` queries), `D1` scored `24/30` `R@1@0.5` (`14/20` on the 8 new videos) with 1 false alarm. After adding multi-card subtitle chaining, spoken Vietnamese compound-number normalization (`>= 10`), shot-clamp vote discounting, and L2-regularized pairwise reranking, 12-fold Leave-One-Video-Out cross-validation (`benchmarks/ext_vn12/reranker_cv_report.json`) reached `48/48` (`100%`) out-of-fold `R@1@0.5` (`41/48` at `tIoU >= 0.7`) on single-event queries.

Measured on Windows 11, Python 3.12.14, NVIDIA GeForce RTX 2070 (8 GB VRAM), 3 shuffled passes after 5 warmup queries ([`docs/Bao-cao-Thu-nghiem-Ext-VN-12.md`](docs/Bao-cao-Thu-nghiem-Ext-VN-12.md), [`benchmarks/ext_vn12/`](benchmarks/ext_vn12/)):

| Config | Components | VR@5 | R@5 (≥0.5) | R@1 (≥0.5) | R@1 (≥0.7) | Order@1 | False Alarm | False Rej. | `p95` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `A1` | Visual only (`SigLIP 2`, `8s/4s`) | 26/30 | 13/30 (`43.3%`) | 6/30 (`20.0%`) | 2/30 (`6.7%`) | 0/6 | 6/6 | 0/30 | - |
| `A2` | Speech only (`FTS5` + `±4s` halo) | 25/30 | 17/30 (`56.7%`) | 6/30 (`20.0%`) | 1/30 (`3.3%`) | 0/6 | 6/6 | 0/30 | - |
| `A3` | Scene text only (`PP-OCRv5 + VietOCR`) | 21/30 | 13/30 (`43.3%`) | 9/30 (`30.0%`) | 4/30 (`13.3%`) | 0/6 | 6/6 | 0/30 | - |
| `B1` | Uniform 3-channel RRF (`1:1:1`) | 29/30 | 15/30 (`50.0%`) | 8/30 (`26.7%`) | 1/30 (`3.3%`) | 0/6 | 6/6 | 0/30 | - |
| `C1` | Query-adaptive RRF + semantic ASR + `O(k·T)` DP | 30/30 | 29/30 (`96.7%`) | 27/30 (`90.0%`) | 17/30 (`56.7%`) | 6/6 | 4/6 | 0/30 | - |
| `C2` | `C1` + `PySceneDetect` boundary refinement | 30/30 | 30/30 (`100%`) | 30/30 (`100%`) | 26/30 (`86.7%`) | 6/6 | 4/6 | 0/30 | - |
| `D1` | `C2` + 2-stage abstention + pairwise reranker (accented) | 30/30 | 30/30 (`100%`) | 30/30 (`100%`) | 26/30 (`86.7%`) | 6/6 | 0/6 | 0/30 | `120.6 ms` |
| `D1` (ASCII) | `D1` on unaccented queries + `Claví vi-VN` | 30/30 | 30/30 (`100%`) | 30/30 (`100%`) | 27/30 (`90.0%`) | 6/6 | 0/6 | 0/30 | `142.3 ms` |

Recording manifests (`data/dev.csv`, `data/test.csv`), the browser labeler (`python -m sir.labeler`), and 48-hour blind relabeling validation (`scripts/validate_corpus_and_labels.py`) are included separately for the 30-video self-recorded thesis split (`V01–V30`). Public `Ext-VN-*` benchmarks do not replace that locked `Test` split.

## Architecture

### Offline indexing (`python -m sir.ingest`)

1. **Normalization and shot detection:** `FFmpeg` transcodes inputs to 30 fps CFR H.264 (`-g 30 -sc_threshold 0 -movflags +faststart`) for sub-0.5s HTTP 206 seeking, extracts 1 fps thumbnails using `showinfo` `pts_time`, and detects shot boundaries with `PySceneDetect`.
2. **Visual embeddings:** `google/siglip2-base-patch16-224` encodes 1 fps frames into L2-normalized `float32` vectors (`vectors.f32.npy`, loaded read-only via `mmap`).
3. **Speech (`ASR`):** `ffprobe` reads `audio_stream_start_ms`; `Silero-VAD` segments 16 kHz mono audio for `PhoWhisper-small` (CTranslate2 FP16). Transcripts are indexed both lexically in SQLite FTS5 and semantically with `dangvantuan/vietnamese-document-embedding` (`text_vectors.f32.npy`).
4. **Scene text (`OCR`):** `PP-OCRv5_mobile_det` runs in an isolated `.venv-ocr` process (grouping batches by frame dimensions for mixed `16:9` / `4:3` inputs), followed by `VietOCR` (`vgg_seq2seq` on GPU) for Vietnamese diacritics. Static banners/logos appearing on `> 60%` of text-bearing timestamps in a video are removed after ASCII folding.
5. **Atomic SQLite FTS5 storage:** `evidence_fts` stores NFC syllables + underscore bigrams (`ga_bến`, `bến_thành`) alongside ASCII-folded equivalents (`ga_ben`, `ben_thanh`), written via `.tmp` -> `os.replace` with SHA-256 verification (`python -m sir.check`).

### Online retrieval (`sir.search`)

1. **Clause splitting, bilingual routing, and diacritic restoration:** Queries detect language (`vi`, `en`, or `mixed` in `sir.bilingual`) and split across both 5 Vietnamese temporal patterns (`sau khi`, `trước khi`, `rồi / sau đó / tiếp theo`) and English temporal patterns (`after`, `before`, `then`, `followed by`) into `k >= 1` ordered clauses before diacritic restoration. English clauses bypass `Claví vi-VN v3`, while mixed VI–EN queries keep English tokens untouched and restore only Vietnamese words.
2. **Sliding-window fusion and reranking:** 8-second windows (4-second stride) combine frame cosine (`SigLIP 2`, natively bilingual), FTS5 `ASR` and `OCR` (with a `±4s` neighbor halo at `0.35`, `window_coverage` normalization, multi-card subtitle chaining, and an offline EN-to-VI glossary/MT bridge for English queries), and semantic `ASR_SEM`. `D1` reranks single-event candidates with a 10-feature L2-regularized pairwise linear model (`sir.reranker`, `scripts/train_reranker.py`).
3. **Temporal ordering and boundary refinement:** Multi-clause queries (`k >= 2`) link in `O(k·T)` via monotone-queue dynamic programming with a `30,000 ms` gap ceiling. Boundaries refine at 1-second resolution clamped to `PySceneDetect` cuts while grouping consecutive shots sharing a visual caption (`SCENE_OCR`).
4. **Abstention gate (`D1`):** Candidates failing code/number verification (`missing_number_token`, covering digits plus compound spoken numbers `>= 10` in both Vietnamese and English, checked strictly against `ASR`/`OCR` and never `CAPTION`), temporal ordering (`excluded_by_ordering`), or minimum confidence floors return `status="no_match"`. `VR@5` is recorded before the gate.
5. **Reverse retrieval and bidirectional Video ↔ Description (`sir.reverse`, `sir.describe`):** Supports searching by external image or frame anchor with optional text modifiers (`POST /api/search/by-image`), ordered sequence alignment for short clips (`POST /api/search/by-clip`), reverse segment explanation (`POST /api/explain-segment`), 2-tier scene captioning + chaptering for indexed or uploaded clips (`POST /api/describe/{vid}`, `POST /api/describe/upload`, extractive 0-VRAM default or local Ollama/OpenAI-compatible VLM via contact sheets, cached in sidecar SQLite), and multi-sentence free-form description search (`POST /api/search/by-description`).

### External Google Drive media cache (`sir.drive_media`)

Video files and frame thumbnails are kept outside Git and mapped by file ID and SHA-256 in [`configs/drive_media.json`](configs/drive_media.json). On playback or `scripts/sync_drive_media.py --prefetch`, files cache locally under `%LOCALAPPDATA%\ContextVideoRetrieval\media_cache` (overridable via `SIR_MEDIA_CACHE_DIR`) and stream through FastAPI with `HTTP 206 Partial Content`.

![HTTP 206 video playback on bilingual-so400m-vlm with Qwen2.5-VL caption evidence and RRF votes](assets/ui_search_playback.png)

## Known Limitations

1. **Tight boundaries (`tIoU >= 0.7`) on continuous visual actions:** Long uncut visual shots (e.g., `PUB26` 30s satellite map animation) or rapid B-roll cuts without shared OCR cues (`PUB27`, `PUB58`, `PUB65`) can match the right video at `tIoU = 0.49–0.56` without clearing `0.7`.
2. **Single-digit spoken numbers (`< 10`):** Spoken-number normalization intentionally targets compound cardinals `>= 10` (`mười + digit`, `digit + mươi/chục/trăm`) to avoid false rejections on common Vietnamese homographs (`"một"` as article, `"không"` as negation, `"năm"` as `"year"`).
3. **Ambiguous unaccented words outside corpus bigrams:** When an unaccented word pair appears fewer than twice in indexed ASR/OCR text, `Claví vi-VN` can pick an unintended diacritic (`"Đà Nẵng"` -> `"đã nâng"` in `PUB37`, `"kiệu có rèm"` -> `"kiệu cỏ rèm"` in `PUB59`). Lexical FTS5 still matches via `tokens_ascii`, and the UI displays the restored text.

## Setup and Usage (Windows PowerShell)

Requires Python 3.11 or 3.12.

```powershell
git clone https://github.com/hoalandodat-png/context-video-retrieval.git
cd context-video-retrieval

uv venv --python 3.12 .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev,ml]"

# Optional: download offline Clavi vi-VN weights (~22 MB) for unaccented queries
.\.venv\Scripts\python.exe -m sir.diacritics --download

# Verify environment and run CPU tests
.\.venv\Scripts\python.exe -m sir.diagnostics --env
.\.venv\Scripts\pytest.exe -v
```

### Run the web app on `bilingual-so400m-vlm` / `bilingual-vi-en` / `Ext-VN-24`

The app selects `index/bilingual-so400m-vlm` (`SigLIP2-SO400M-384` + 166 `Qwen2.5-VL-7B` captions, ~2.9 GB VRAM) by default when present; `bilingual-vi-en` (`Base-224`, ~1.7 GB VRAM), `heldout-30`, `ext-vn-24`, `ext-vn-12`, and `public-vn-v1` remain selectable in the header bar (and switching models automatically frees GPU VRAM). See [`docs/Huong-dan-Chay-Du-an.md`](docs/Huong-dan-Chay-Du-an.md) for Drive cache setup and fallback download from Wikimedia Commons.

```powershell
# Inspect Drive manifest registrations and local cache counts
.\.venv\Scripts\python.exe scripts\sync_drive_media.py --status

# Optional fallback if Drive is unavailable (rebuilds playback MP4s and thumbs via FFmpeg)
# .\.venv\Scripts\python.exe scripts\build_public_vn_corpus.py --subset 24 --extract-thumbs

# Start FastAPI on http://127.0.0.1:8000
.\.venv\Scripts\python.exe -m uvicorn sir.api:app --host 127.0.0.1 --port 8000
```

For an offline synthetic smoke check without GPU weights or network access:

```powershell
.\.venv\Scripts\python.exe scripts\run_demo.py
```

### Reproduce CLI evaluations

Stop the web server first (`.\scripts\stop_web.ps1`) so GPU memory and latency timings are uncontested:

```powershell
# Ext-VN-24 (36 new queries or all 72 queries)
.\.venv\Scripts\python.exe scripts\run_experiments.py --mode ext-ablation `
  --index index\ext-vn-24 --labels labels\ext_vn24_unseen_eval.jsonl `
  --out-dir runs\ext_vn24_unseen_accented

.\.venv\Scripts\python.exe scripts\run_experiments.py --mode ext-ablation `
  --index index\ext-vn-24 --labels labels\ext_vn24_eval.jsonl `
  --no-diacritics --out-dir runs\ext_vn24_full_plain

# Retrain and cross-validate the D1 pairwise reranker on Ext-VN-12
.\.venv\Scripts\python.exe scripts\train_reranker.py `
  --out-weights runs\retrained12.json --out-report runs\cv12.json
```

## HTTP API

- `GET /health`: active index metadata, encoder IDs, config list (`A1..D1`), and external Drive cache status.
- `POST /api/search`: moment search with per-stage timings, channel RRF votes, filmstrip frames, and optional session parameter overrides.
- `POST /api/ab-compare`: side-by-side comparison of two configs on the same query with top-1 diff summary.
- `POST /api/quick-benchmark`: run `A1..D1` (`?full=true&no_diacritics=true`, plus `&unseen=true` on `ext-vn-24` for `PUB37–PUB72`).
- `GET /api/corpus`: inspect indexed `PySceneDetect` shots, `PhoWhisper` segments, and `VietOCR` lines per video.
- `GET /api/similar/{frame_id}`: nearest-neighbor frame lookup over `mmap` vectors.
- `POST /api/search/by-image`: reverse search from an uploaded image or anchor frame with optional composed text modifier and OCR hint.
- `POST /api/search/by-clip`: ordered temporal sequence alignment from an internal segment or sampled 1 fps clip frames.
- `POST /api/explain-segment`: reverse evidence summary (shots, ASR, OCR, keywords, suggested queries, similar scenes) for any `[start_ms, end_ms)`.
- `POST /api/describe/{vid}` / `GET /api/describe/{vid}`: 2-tier scene captions, chapters, and video summary (extractive or local VLM HTTP, cached in sidecar SQLite).
- `POST /api/describe/upload`: generate bilingual description, SigLIP 2 scene tags, and matching archive moments from uploaded local video frames (`Video → Description`).
- `POST /api/search/by-description`: retrieve ranked video moments from free-form single- or multi-sentence descriptions (`Description → Video`).
- `POST /api/random-rounds`: shuffle a fresh multi-round playlist across Vietnamese, English, or mixed videos (`search` or `clips` mode) with non-consecutive video scheduling.
- `POST /api/refine`: multi-turn refinement with positive/negative frame Rocchio feedback and optional composed anchor image.
- `GET /media/{vid}`: `HTTP 206 Partial Content` (`416` on out-of-range) MP4 streaming from local or Drive-cached media.

## Repository Layout

```text
├── .github/workflows/ci.yml   # Pytest on Ubuntu & Windows (Python 3.12)
├── assets/                    # UI screenshots
├── benchmarks/                # Bilingual-VI-EN, Heldout-30, Ext-VN-12, and Ext-VN-24 tables, hashes, CV reports
├── configs/                   # A1..D1 YAMLs, reranker weights, canary specs, Drive manifest
├── data/                      # Video corpus CSV manifests
├── docs/                      # Setup guide, source credits, and evaluation reports
├── experiments/               # Isolated VinAI_Translate (AGPL-3.0) comparison
├── index/                     # Pre-built SQLite FTS5 + float32 mmap indexes
├── labels/                    # Evaluation queries (JSONL)
├── scripts/                   # Drive sync, isolated PP-OCRv5 worker, evaluation runners
├── sir/                       # Core package, FastAPI app, and browser labeler
└── tests/                     # Unit and integration tests
```

## License

Apache License 2.0. See [LICENSE](LICENSE), [NOTICE](NOTICE) for third-party model and library licenses, and [CITATION.cff](CITATION.cff). Copyleft translation comparison scripts are kept in [`experiments/`](experiments/README.md) and are not imported by `sir/`.
