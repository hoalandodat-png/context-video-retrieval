# Scene Intelligence Retrieval

Local video moment retrieval for Vietnamese archives across visual frames, speech transcripts, and on-screen scene text. Tiếng Việt: [README_VI.md](README_VI.md).

Given a Vietnamese query—typed with or without diacritics, describing visual actions, paraphrased speech, on-screen text/codes, or ordered multi-event sequences (`"A rồi B"`, `"Trước khi B, thì A"`)—the system returns `[start_ms, end_ms)` segments across a video collection, or abstains when an event sequence is reversed or a required number/code is absent.

## Ext-VN-24 · 24 videos, 72 queries

The default public index includes 2,541 frames, 338 speech segments and 2,360 OCR records. The web benchmark can score all 72 queries or just [the 36 new queries](labels/ext_vn24_unseen_eval.jsonl) about EXT13–EXT24. Both runs search all 24 videos.

| D1 with frozen Ext-VN-12 weights | Accented R@1 | Unaccented R@1 | False alarms per run |
|---|---:|---:|---:|
| New 36 | 25/30 | 22/30 | 0/6 |
| All 72, including development queries | 55/60 | 52/60 | 0/12 |

R@1 uses tIoU ≥ 0.5 over positive queries. New annotations used 1 fps frames and ASR/OCR output and await independent review. See the [evaluation and reproduction guide](docs/Bao-cao-Thu-nghiem-Ext-VN-24.md), [ten-configuration results](benchmarks/ext_vn24/) and [source credits](docs/Nguon-video-Ext-VN-24.md).

## Historical Ext-VN-12 baseline and thesis protocol

- **Evaluated public benchmark (`Ext-VN-12`):** 12 open-licensed (`CC BY 3.0`, `CC BY 4.0`, `Public Domain`) Vietnamese HD videos from Wikimedia Commons (`1,287s` / 21.5 min across 7 topics, mixed `16:9` and `4:3` aspect ratios) with 36 annotated queries ([`labels/ext_vn12_eval.jsonl`](labels/ext_vn12_eval.jsonl): 30 positive across `OCR`, `Speech`, `Image`, `Order` and 6 adversarial negatives).
- **Zero-shot pass vs. Leave-One-Video-Out (`LOVO-CV`) refinement:** On the initial untouched pass over the 8 new videos (`EXT05–EXT12`, 24 queries in [`labels/ext_vn12_unseen_eval.jsonl`](labels/ext_vn12_unseen_eval.jsonl)), `D1` scored `R@1@0.5 = 24/30` (`14/20` unseen), `R@5@0.5 = 27/30`, `FA = 1/6`, `FR = 1/30`. Error analysis surfaced multi-card broadcast subtitle splitting, spoken Vietnamese compound numbers, and cross-shot speech vote bleeding; addressing those mechanisms and training an L2-regularized pairwise linear reranker (`sir.reranker`, [`configs/reranker_d1.json`](configs/reranker_d1.json)) reaches `48/48` (`100%`) out-of-fold `R@1@0.5` (`41/48` at `tIoU>=0.7`) across 12 held-out video folds and `30/30` (`100%`) end-to-end on `Ext-VN-12`.
- **Self-recorded thesis corpus (`V01–V30`):** Recording manifests (`data/dev.csv`, `data/test.csv`), the browser labeling tool (`python -m sir.labeler`), and 48-hour blind relabeling checks (`scripts/validate_corpus_and_labels.py`) are included for the 30-video `Dev`/`Test` protocol; `Ext-VN-12` is an open-video development/generalization benchmark and does not replace that locked test split.

![Web search interface and 10-configuration ablation table](assets/workbench_ablation.png)

## How It Works

### Offline indexing (`python -m sir.ingest`)

1. **Playback normalization & shots:** `FFmpeg` transcodes inputs to 30 fps CFR H.264 (`-g 30 -sc_threshold 0 -movflags +faststart`) for sub-0.5s HTTP byte-range seeking, extracts 1 fps thumbnails with `showinfo` `pts_time`, and detects hard shot cuts via `PySceneDetect`.
2. **Visual embeddings:** `google/siglip2-base-patch16-224` encodes 1 fps frames into L2-normalized `float32` vectors (`vectors.f32.npy`, opened read-only via `mmap`).
3. **Speech (`ASR`):** `ffprobe` reads `audio_stream_start_ms`; `Silero-VAD` segments 16 kHz mono audio for `PhoWhisper-small` (CTranslate2 FP16). Transcripts are indexed both lexically in SQLite FTS5 and semantically with `dangvantuan/vietnamese-document-embedding` (`text_vectors.f32.npy`).
4. **Scene text (`OCR`):** `PP-OCRv5_mobile_det` runs in an isolated `.venv-ocr` worker (partitioning batches by frame resolution so mixed `16:9` and `4:3` corpora do not fail `np.stack`), followed by `VietOCR` (`vgg_seq2seq` on GPU) for full Vietnamese diacritics. Repeated banners/logos appearing on `> 60%` of text-bearing timestamps in a video are filtered out after ASCII folding.
5. **Dual-column Vietnamese FTS5:** `evidence_fts` stores both NFC syllables + underscore bigrams (`ga_bến`, `bến_thành`) and ASCII-folded equivalents (`ga_ben`, `ben_thanh`), written atomically (`.tmp` -> `os.replace`) with SHA-256 manifest verification (`python -m sir.check`).

### Online search (`sir.search`)

1. **Clause splitting & diacritic restoration:** Queries are split across 5 Vietnamese temporal patterns (`sau khi`, `trước khi`, `rồi / sau đó / tiếp theo`) into `k >= 1` ordered clauses *before* diacritic restoration so ASCII connectors are preserved. Unaccented clauses pass through an offline `Claví vi-VN v3` character BiLSTM (`sir.diacritics`) refined by corpus bigram consensus when at least two indexed lines agree on spelling.
2. **Sliding-window fusion & pairwise reranker:** 8-second windows (4-second stride) are scored across frame cosine, FTS5 `ASR` and `OCR` (with a `±4s` neighbor halo weighted at `0.35`, `window_coverage` normalization, and mutual-complementarity chaining across consecutive multi-card broadcast subtitles or `< 1.2s` breath-split VAD clauses), and semantic `ASR_SEM`. `D1` applies a 10-feature L2-regularized pairwise logistic reranker (`sir.reranker`, trained via `scripts/train_reranker.py` around the analytical RRF prior $w_0$ with primary-channel scale preservation).
3. **Temporal ordering & shot-clamped boundaries:** Multi-clause queries (`k >= 2`) are linked in `O(k·T)` time using monotone-queue dynamic programming with gap penalty and a `30,000 ms` max inter-event horizon. Boundaries are refined at 1-second resolution clamped to `PySceneDetect` cuts (spanning across B-roll cuts for multi-card subtitles and speech utterances, and discounting non-halo text votes severed by shot clamping), while consecutive visual shots sharing an on-screen caption are grouped (`SCENE_OCR`).
4. **Abstention gate (`D1`):** Candidates failing number/code verification (`missing_number_token`, supporting both digit codes and compound spoken Vietnamese numbers `>= 10` such as `"ba mươi tám"` -> `"38"`, `"sáu chục"` -> `"60"`), temporal ordering (`excluded_by_ordering`), or minimum RRF / channel confidence floors return `status="no_match"` with a diagnostic reason. `VR@5` is recorded prior to the gate.

### External Google Drive media cache (`sir.drive_media`)

To keep `.mp4` videos and frame thumbnails out of Git, registered media files are mapped by file ID and SHA-256 in [`configs/drive_media.json`](configs/drive_media.json). On playback or `scripts/sync_drive_media.py --prefetch`, files download outside the repository tree to `%LOCALAPPDATA%\SceneIntelligenceRetrieval\media_cache` (overridable via `SIR_MEDIA_CACHE_DIR`) and stream through FastAPI with `HTTP 206 Partial Content`.

![HTTP 206 video playback from external Drive cache and per-channel RRF breakdown](assets/workbench_drive_stream.png)

## Results on `Ext-VN-12`

Measured on Windows 11, CPython 3.12.14, NVIDIA GeForce RTX 2070 (8 GB VRAM). Latency (`p95`) is computed over 108 shuffled timed runs (3 passes x 36 queries) after 5 warmup queries, measuring query encoding + local index search after model load. Per-config summaries are in [`benchmarks/ext_vn12/`](benchmarks/ext_vn12/) and [`docs/Bao-cao-Thu-nghiem-Ext-VN-12.md`](docs/Bao-cao-Thu-nghiem-Ext-VN-12.md).

| Config | Description | VR@5 | R@5 (tIoU≥0.5) | R@1 (tIoU≥0.5) | R@1 (tIoU≥0.7) | Order@1 | False Alarm | False Rej. | p95 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `A1` | Visual only (`SigLIP 2`, `8s/4s`) | 26/30 | 13/30 (`43.3%`) | 6/30 (`20.0%`) | 2/30 (`6.7%`) | 0/6 | 6/6 | 0/30 | — |
| `A2` | Speech only (`FTS5` + `±4s` halo) | 25/30 | 17/30 (`56.7%`) | 6/30 (`20.0%`) | 1/30 (`3.3%`) | 0/6 | 6/6 | 0/30 | — |
| `A3` | Scene text only (`PP-OCRv5 + VietOCR`) | 21/30 | 13/30 (`43.3%`) | 9/30 (`30.0%`) | 4/30 (`13.3%`) | 0/6 | 6/6 | 0/30 | — |
| `B1` | Uniform 3-channel RRF (`1:1:1`) | 29/30 | 15/30 (`50.0%`) | 8/30 (`26.7%`) | 1/30 (`3.3%`) | 0/6 | 6/6 | 0/30 | — |
| `C1` | Query-adaptive RRF + semantic ASR + `O(k·T)` DP | 30/30 | 29/30 (`96.7%`) | 27/30 (`90.0%`) | 17/30 (`56.7%`) | 6/6 | 4/6 | 0/30 | — |
| `C2` | `C1` + `PySceneDetect` boundary refinement | 30/30 | 30/30 (`100%`) | 30/30 (`100%`) | 26/30 (`86.7%`) | 6/6 | 4/6 | 0/30 | — |
| `D1` | `C2` + 2-stage abstention + pairwise reranker (accented) | 30/30 | 30/30 (`100%`) | 30/30 (`100%`) | 26/30 (`86.7%`) | 6/6 | 0/6 | 0/30 | `120.6 ms` |
| `D1` (ASCII) | `D1` on unaccented queries + `Claví vi-VN` | 30/30 | 30/30 (`100%`) | 30/30 (`100%`) | 27/30 (`90.0%`) | 6/6 | 0/6 | 0/30 | `142.3 ms` |

Under 12-fold Leave-One-Video-Out cross-validation ([`benchmarks/ext_vn12/reranker_cv_report.json`](benchmarks/ext_vn12/reranker_cv_report.json)), single-event out-of-fold accuracy across the 48 accented + unaccented query instances is `48/48` (`100%`) at `tIoU >= 0.5` and `41/48` (`85.4%`) at `tIoU >= 0.7`. Details on unaccented query behavior are documented in [`docs/Bao-cao-Tim-kiem-Khong-dau.md`](docs/Bao-cao-Tim-kiem-Khong-dau.md).

## Limitations and Remaining Tight-Boundary (`tIoU >= 0.7`) Misses

1. **Fine-grained `tIoU >= 0.7` boundaries on continuous visual shots (`PUB25`, `PUB26`, `PUB27`) and multi-shot title cards (`PUB18`):** All 30 positive queries pass `tIoU >= 0.5` at Rank #1, while 4 accented queries (3 unaccented) land between `0.50` and `0.69` `tIoU`. For example, in `EXT08` (`PUB26`, a single uncut 30-second satellite map animation) and `EXT10` (`PUB27`, four quick B-roll boat cuts without repeated query bigrams on screen), an 8-second visual window covers roughly half of the annotated `13–16s` activity (`tIoU = 0.50–0.56`).
2. **Single-digit Vietnamese number words (`< 10`):** To avoid false abstentions on Vietnamese homographs and articles (`"một"` as indefinite article `"a/an"`, `"không"` as negation `"not"`, `"năm"` as `"year"`), spoken-number normalization deliberately targets compound cardinal expressions `>= 10` (`mười + digit`, `digit + mươi`, `digit + chục`, `digit + trăm`), leaving standalone single-digit words (`1..9`) unforced by the numeric gate.
3. **Ambiguous unaccented words without index bigram support:** When an unaccented word pair does not appear at least twice in ASR/OCR text, `Claví vi-VN` relies solely on sentence context and can pick the wrong tone or vowel mark (e.g., `"thang gỗ"` -> `"thắng gỗ"` in `PUB23`, `"dân cử"` -> `"dân cư"` in `PUB09`). Lexical FTS5 still matches via `tokens_ascii`, and the UI displays the restored query so users can inspect it.

## Setup and Usage

Commands below use Windows PowerShell (Python 3.11 or 3.12).

```powershell
git clone https://github.com/hoalandodat-png/scene-intelligence-retrieval.git
cd scene-intelligence-retrieval

uv venv --python 3.12 .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev,ml]"

# Optional: download offline Clavi vi-VN weights (~22 MB) for unaccented queries
.\.venv\Scripts\python.exe -m sir.diacritics --download

# Check environment and run the CPU tests
.\.venv\Scripts\python.exe -m sir.diagnostics --env
.\.venv\Scripts\pytest.exe -v
```

### Run the web interface on `Ext-VN-24`

The repository ships three public indexes. The web app selects `ext-vn-24` when no explicit index or local Dev/Test index takes precedence. The original 12-video index remains available from the selector. Playback uses an external cache. The Drive manifest lists registered files and [the source table](docs/Nguon-video-Ext-VN-24.md) lists the source and license for each video.

```powershell
# Check Drive registrations and local cache status
.\.venv\Scripts\python.exe scripts\sync_drive_media.py --status

# Optional fallback if Drive is unavailable. Uncomment to rebuild playback files
# and thumbnails with FFmpeg from Commons. This refreshes the CSV manifests.
# .\.venv\Scripts\python.exe scripts\build_public_vn_corpus.py --subset 24 --extract-thumbs

# Start FastAPI at http://127.0.0.1:8000
.\.venv\Scripts\python.exe -m uvicorn sir.api:app --host 127.0.0.1 --port 8000
```

For an offline synthetic smoke test requiring neither GPU weights nor network access:

```powershell
.\.venv\Scripts\python.exe scripts\run_demo.py
```

### Reproduce the historical Ext-VN-12 runs

Stop the web server first (`.\scripts\stop_web.ps1`) so GPU memory and latency measurements are uncontested:

```powershell
.\.venv\Scripts\python.exe scripts\run_experiments.py --mode ext-ablation `
  --index index\ext-vn-12 --labels labels\ext_vn12_eval.jsonl `
  --out-dir runs\ext_vn12_repeat

# Re-train and run 12-fold Leave-One-Video-Out cross-validation for the D1 pairwise reranker
.\.venv\Scripts\python.exe scripts\train_reranker.py --out-weights runs/retrained12.json --out-report runs/cv12.json

# Evaluate the same queries stripped of Vietnamese diacritics
.\.venv\Scripts\python.exe scripts\run_experiments.py --mode ext-ablation `
  --index index\ext-vn-12 --labels labels\ext_vn12_eval.jsonl `
  --no-diacritics --out-dir runs\ext_vn12_repeat_plain
```

## HTTP Endpoints

- `GET /health` — active index metadata, encoder IDs, config list (`A1..D1`), and external Drive cache counts.
- `POST /api/search` — moment search with stage timings, channel RRF votes, filmstrip frames, and optional session parameter overrides.
- `POST /api/ab-compare` — run two configs side-by-side on the same query and diff their top-1 spans.
- `POST /api/quick-benchmark` — run `A1..D1` (`?full=true&no_diacritics=true`) on the active public index. Add `&unseen=true` on `ext-vn-24` for PUB37–PUB72.
- `GET /api/corpus` — inspect indexed `PySceneDetect` shots, `PhoWhisper` segments, and `VietOCR` lines per video.
- `GET /api/similar/{frame_id}` — nearest-neighbor frame lookup over `mmap` vectors.
- `POST /api/refine` — multi-turn query refinement with positive/negative frame Rocchio feedback.
- `GET /media/{vid}` — `HTTP 206 Partial Content` (`416` on out-of-range) MP4 streaming from local or Drive-cached media.

## Repository Layout

```text
├── .github/workflows/ci.yml   # Pytest on Ubuntu & Windows (Python 3.12)
├── assets/                    # UI screenshots
├── benchmarks/                # Ext-VN-12 and Ext-VN-24 summaries and SHA-256 hashes
├── configs/                   # Locked A1..D1 YAMLs, canary checks, Drive media manifest
├── data/                      # Video corpus CSV manifests
├── docs/                      # Vietnamese setup guide and experiment reports
├── experiments/               # Isolated VinAI_Translate (AGPL-3.0) baseline comparison
├── index/                     # Pre-built SQLite FTS5 + float32 mmap indexes
├── labels/                    # Evaluation queries (JSONL)
├── scripts/                   # Drive sync, isolated PP-OCRv5 worker, experiment runners
├── sir/                       # Core Python package, FastAPI server, and browser labeler
└── tests/                     # Unit and integration tests
```

## License

Apache License 2.0 — see [LICENSE](LICENSE), [NOTICE](NOTICE) for third-party model/library licenses, and [CITATION.cff](CITATION.cff). Copyleft translation comparison scripts are isolated under [`experiments/`](experiments/README.md) and are not imported by `sir/`.
