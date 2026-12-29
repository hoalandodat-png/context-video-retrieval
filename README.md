# Scene Intelligence Retrieval

Local video moment retrieval for Vietnamese archives across visual frames, speech transcripts, and on-screen scene text. Tiếng Việt: [README_VI.md](README_VI.md).

Given a Vietnamese query—typed with or without diacritics, describing visual actions, paraphrased speech, on-screen text/codes, or ordered multi-event sequences (`"A rồi B"`, `"Trước khi B, thì A"`)—the system returns `[start_ms, end_ms)` segments across a video collection, or abstains when an event sequence is reversed or a required number/code is absent.

## Scope and Current Evaluation

- **Evaluated public benchmark (`Ext-VN-12`):** 12 open-licensed (`CC BY 3.0`, `CC BY 4.0`, `Public Domain`) Vietnamese HD videos from Wikimedia Commons (`1,287s` / 21.5 min across 7 topics, mixed `16:9` and `4:3` aspect ratios) with 36 annotated queries ([`labels/ext_vn12_eval.jsonl`](labels/ext_vn12_eval.jsonl): 30 positive across `OCR`, `Speech`, `Image`, `Order` and 6 adversarial negatives).
- **Held-out split within `Ext-VN-12`:** Configurations `A1..D1` were tuned on the initial 4 videos (`EXT01–EXT04`, 12 queries) and run unchanged on the remaining 8 videos (`EXT05–EXT12`, 24 queries in [`labels/ext_vn12_unseen_eval.jsonl`](labels/ext_vn12_unseen_eval.jsonl)).
- **Self-recorded thesis corpus (`V01–V30`):** Recording manifests (`data/dev.csv`, `data/test.csv`), the browser labeling tool (`python -m sir.labeler`), and 48-hour blind relabeling checks (`scripts/validate_corpus_and_labels.py`) are included for the 30-video `Dev`/`Test` protocol; `Ext-VN-12` does not replace that locked test split.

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
2. **Sliding-window fusion:** 8-second windows (4-second stride) are scored across frame cosine, FTS5 `ASR` and `OCR` (with a `±4s` neighbor halo weighted at `0.35` and `window_coverage` normalization), and semantic `ASR_SEM`. Query cues adjust channel weights (`configs/C1.yaml..D1.yaml`), and a `±1` step neighbor term favors sustained plateaus over isolated single-frame peaks.
3. **Temporal ordering & shot-clamped boundaries:** Multi-clause queries (`k >= 2`) are linked in `O(k·T)` time using monotone-queue dynamic programming with gap penalty and a `30,000 ms` max inter-event horizon. Boundaries are refined at 1-second resolution clamped to `PySceneDetect` cuts, while consecutive visual shots sharing an on-screen caption are grouped (`SCENE_OCR`).
4. **Abstention gate (`D1`):** Candidates failing number/code verification (`missing_number_token`), temporal ordering (`excluded_by_ordering`), or minimum RRF / channel confidence floors return `status="no_match"` with a diagnostic reason. `VR@5` is recorded prior to the gate.

### External Google Drive media cache (`sir.drive_media`)

To keep `.mp4` videos and frame thumbnails out of Git (`data/` is ~1.2 MB of CSV manifests), media files are hosted in a Google Drive folder and mapped by file ID and SHA-256 in [`configs/drive_media.json`](configs/drive_media.json). On playback or `scripts/sync_drive_media.py --prefetch`, files download outside the repository tree to `%LOCALAPPDATA%\SceneIntelligenceRetrieval\media_cache` (overridable via `SIR_MEDIA_CACHE_DIR`) and stream through FastAPI with `HTTP 206 Partial Content`.

![HTTP 206 video playback from external Drive cache and per-channel RRF breakdown](assets/workbench_drive_stream.png)

## Results on `Ext-VN-12`

Measured on Windows 11, CPython 3.12.14, NVIDIA GeForce RTX 2070 (8 GB VRAM). Latency (`p95`) is computed over 108 shuffled timed runs (3 passes x 36 queries) after 5 warmup queries, measuring query encoding + local index search after model load. Full per-config tables and JSONL predictions are in [`benchmarks/ext_vn12/`](benchmarks/ext_vn12/) and [`docs/Bao-cao-Thu-nghiem-Ext-VN-12.md`](docs/Bao-cao-Thu-nghiem-Ext-VN-12.md).

| Config | Description | VR@5 | R@5 (tIoU≥0.5) | R@1 (tIoU≥0.5) | R@1 (tIoU≥0.7) | Order@1 | False Alarm | False Rej. | p95 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `A1` | Visual only (`SigLIP 2`, `8s/4s`) | 26/30 | 13/30 (`43.3%`) | 6/30 (`20.0%`) | 2/30 (`6.7%`) | 0/6 | 6/6 | 0/30 | — |
| `A2` | Speech only (`FTS5` + `±4s` halo) | 26/30 | 17/30 (`56.7%`) | 6/30 (`20.0%`) | 1/30 (`3.3%`) | 0/6 | 6/6 | 0/30 | — |
| `A3` | Scene text only (`PP-OCRv5 + VietOCR`) | 21/30 | 13/30 (`43.3%`) | 9/30 (`30.0%`) | 4/30 (`13.3%`) | 0/6 | 6/6 | 0/30 | — |
| `B1` | Uniform 3-channel RRF (`1:1:1`) | 29/30 | 14/30 (`46.7%`) | 8/30 (`26.7%`) | 1/30 (`3.3%`) | 0/6 | 6/6 | 0/30 | — |
| `C1` | Query-adaptive RRF + semantic ASR + `O(k·T)` DP | 30/30 | 28/30 (`93.3%`) | 24/30 (`80.0%`) | 14/30 (`46.7%`) | 6/6 | 4/6 | 0/30 | — |
| `C2` | `C1` + `PySceneDetect` boundary refinement | 30/30 | 29/30 (`96.7%`) | 25/30 (`83.3%`) | 20/30 (`66.7%`) | 6/6 | 4/6 | 0/30 | — |
| `D1` | `C2` + 2-stage abstention gate (accented) | 30/30 | 27/30 (`90.0%`) | 24/30 (`80.0%`) | 20/30 (`66.7%`) | 6/6 | 1/6 | 1/30 | `123.6 ms` |
| `D1` (ASCII) | `D1` on unaccented queries + `Claví vi-VN` | 30/30 | 28/30 (`93.3%`) | 24/30 (`80.0%`) | 22/30 (`73.3%`) | 6/6 | 1/6 | 1/30 | `135.0 ms` |

On the 24 held-out queries alone (`EXT05–EXT12`), `D1` reaches `VR@5 = 20/20`, `R@5 (tIoU≥0.5) = 17/20` (`18/20` unaccented), `R@1 (tIoU≥0.5) = 14/20`, `Order@1 = 4/4`, `False Alarm = 1/4`, `False Rejection = 1/20`, and `p95 = 117.5 ms`. Details on unaccented query behavior are documented in [`docs/Bao-cao-Tim-kiem-Khong-dau.md`](docs/Bao-cao-Tim-kiem-Khong-dau.md).

## Limitations and Known Failure Modes

1. **Sentences split across consecutive broadcast subtitle cards (`PUB15`, `PUB16`, `PUB17` on `EXT10`):** In *VOA 60 Asia* (`EXT10`), one long news sentence is displayed across three consecutive ~4-second subtitle cards (`[29s..35s]`, `[35s..39s]`, `[39s..43s]`). An 8-second retrieval window locks onto the central card (`[33s..39s]`), yielding `tIoU = 0.438` against the full `13.7s` event annotation—just below the `0.5` threshold. In `PUB17`, the number `"18"` only appears on the middle card `[47s..51s]`, causing `require_number_match` to reject an outer span that misses that card (`1/30` false rejection).
2. **Spoken Vietnamese number words in adversarial reversals (`PUB34` on `EXT08`):** Two reversed pairs (`PUB11`, `PUB33`) are rejected as `excluded_by_ordering`. `PUB34` reverses two climate clauses differing mainly by spelled-out temperatures (`"ba mươi tám độ"` vs `"ba mươi lăm độ"`) while sharing 10/11 syllables. Because `extract_number_or_code_tokens` matches digit/code tokens (`35`, `38`) rather than Vietnamese number words, one clause cross-matches the other segment (`1/6` false alarm).
3. **Ambiguous unaccented words without index bigram support:** When an unaccented word pair does not appear at least twice in ASR/OCR text, `Claví vi-VN` relies solely on sentence context and can pick the wrong tone or vowel mark (e.g., `"đứng"` -> `"dựng"` in `PUB07`, `"dân cử"` -> `"dân cư"` in `PUB09`). Lexical FTS5 still matches via `tokens_ascii`, and the UI displays the restored query so users can inspect it.

## Setup and Usage

Commands below use Windows PowerShell (Python 3.11 or 3.12).

```powershell
git clone https://github.com/hoalandodat-png/scene-intelligence-retrieval.git
cd scene-intelligence-retrieval

uv venv --python 3.12 .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev,ml]"

# Optional: download offline Clavi vi-VN weights (~22 MB) for unaccented queries
.\.venv\Scripts\python.exe -m sir.diacritics --download

# Check environment and run the 40 CPU-deterministic tests
.\.venv\Scripts\python.exe -m sir.diagnostics --env
.\.venv\Scripts\pytest.exe -v
```

### Run the web interface on `Ext-VN-12`

Pre-built indexes (`index/ext-vn-12` and `index/public-vn-v1`) are committed in `index/`. Video files and thumbnails are cached outside the workspace from Google Drive ([`configs/drive_media.json`](configs/drive_media.json)):

```powershell
# Check external cache status (add --prefetch to download all 12 MP4s + thumbnails upfront)
.\.venv\Scripts\python.exe scripts\sync_drive_media.py --status

# Start FastAPI server at http://127.0.0.1:8000 (auto-mounts index/ext-vn-12)
.\.venv\Scripts\python.exe -m uvicorn sir.api:app --host 127.0.0.1 --port 8000
```

For an offline synthetic smoke test requiring neither GPU weights nor network access:

```powershell
.\.venv\Scripts\python.exe scripts\run_demo.py
```

### Reproduce CLI ablation runs

Stop the web server first (`.\scripts\stop_web.ps1`) so GPU memory and latency measurements are uncontested:

```powershell
.\.venv\Scripts\python.exe scripts\run_experiments.py --mode ext-ablation `
  --index index\ext-vn-12 --labels labels\ext_vn12_eval.jsonl `
  --out-dir runs\ext_vn12_repeat

# Evaluate the same queries stripped of Vietnamese diacritics
.\.venv\Scripts\python.exe scripts\run_experiments.py --mode ext-ablation `
  --index index\ext-vn-12 --labels labels\ext_vn12_eval.jsonl `
  --no-diacritics --out-dir runs\ext_vn12_repeat_plain
```

## HTTP Endpoints

- `GET /health` — active index metadata, encoder IDs, config list (`A1..D1`), and external Drive cache counts.
- `POST /api/search` — moment search with stage timings, channel RRF votes, filmstrip frames, and optional session parameter overrides.
- `POST /api/ab-compare` — run two configs side-by-side on the same query and diff their top-1 spans.
- `POST /api/quick-benchmark` — run `A1..D1` (`?full=true&no_diacritics=true`) on the active public index.
- `GET /api/corpus` — inspect indexed `PySceneDetect` shots, `PhoWhisper` segments, and `VietOCR` lines per video.
- `GET /api/similar/{frame_id}` — nearest-neighbor frame lookup over `mmap` vectors.
- `POST /api/refine` — multi-turn query refinement with positive/negative frame Rocchio feedback.
- `GET /media/{vid}` — `HTTP 206 Partial Content` (`416` on out-of-range) MP4 streaming from local or Drive-cached media.

## Repository Layout

```text
├── .github/workflows/ci.yml   # Pytest on Ubuntu & Windows (Python 3.12)
├── assets/                    # UI screenshots
├── benchmarks/ext_vn12/       # Saved A1..D1 evaluation summaries and SHA-256 hashes
├── configs/                   # Locked A1..D1 YAMLs, canary checks, Drive media manifest
├── data/                      # Video corpus CSV manifests
├── docs/                      # Vietnamese setup guide and experiment reports
├── experiments/               # Isolated VinAI_Translate (AGPL-3.0) baseline comparison
├── index/                     # Pre-built SQLite FTS5 + float32 mmap indexes
├── labels/                    # Evaluation queries (JSONL)
├── scripts/                   # Drive sync, isolated PP-OCRv5 worker, experiment runners
├── sir/                       # Core Python package, FastAPI server, and browser labeler
└── tests/                     # Unit and integration tests (40 tests)
```

## License

Apache License 2.0 — see [LICENSE](LICENSE), [NOTICE](NOTICE) for third-party model/library licenses, and [CITATION.cff](CITATION.cff). Copyleft translation comparison scripts are isolated under [`experiments/`](experiments/README.md) and are not imported by `sir/`.
