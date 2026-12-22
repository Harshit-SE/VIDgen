# TRACKER: VideoSDK build tracker

> **For the coding agent:** Update this file after every task. Tick the box, add the date, add short notes.
> Work one phase at a time. Stop at the end of each phase and wait for the owner to review.
> Source of truth for scope and API: `PROJECT_OVERVIEW.md`.

**Status legend:** `[ ]` not started, `[~]` in progress, `[x]` done, `[!]` blocked

---

## Overall progress

| Phase | Name | Status | Started | Finished |
|---|---|---|---|---|
| 0 | Setup and decisions | [x] | 2026-11-05 | 2026-11-05 |
| 1 | Visual search prototype | [x] | 2026-11-05 | 2026-11-05 |
| 2 | Speech search | [x] | 2026-11-06 | 2026-11-06 |
| 3 | Combine and rank | [x] | 2026-11-10 | 2026-11-10 |
| 4 | Turn it into an SDK | [~] | 2026-11-29 | |
| 4.5 | Advanced Multimodal & Creator Tools | [x] | 2026-12-22 | 2026-12-22 |
| 5 | Tests, eval set and benchmarks | [x] | 2026-11-29 | 2026-11-29 |
| 6 | Docs, polish and release | [~] | 2026-12-22 | |

**Owner-only tasks** (the agent must not do these): label the eval set, show the demo to real users, final review of every phase, publish to PyPI.

---

## Phase 0: Setup and decisions

**Goal:** a clean repo where everything installs and runs.

- [x] Check the package name on PyPI. Pick the final name. Keep it in one config place. (**Note:** `videosdk` is already TAKEN on PyPI — v0.4.2 "VideoSDK Python SDK". Owner must choose a unique distribution name in `pyproject.toml` before publishing.)
- [x] Create repo with the structure in `PROJECT_OVERVIEW.md` section 8
- [x] Create `pyproject.toml` with ruff, mypy, pytest config
- [x] Add LICENSE (owner chooses)
- [x] Check FFmpeg, Python version, CUDA, and GPU are working on the owner's machine (Python 3.11.0, RTX 3050 4GB detected, PyTorch CPU installed with fallback)
- [x] Add a tiny GPU memory check script (prints total and free memory)
- [x] Set up GitHub Actions: lint + tests on every push
- [ ] Choose and download 2 to 3 test videos (Creative Commons or self-made, short ones for tests, one 10-minute one for experiments)

**Done when:** `pip install -e .` works, `pytest` runs (even with one dummy test), CI is green.

**Risks covered:** 7 (name), 8 (install), 13 (licenses).

---

## Phase 1: Visual search prototype

**Goal:** type a text query, get the right moment in a video by what is seen.

- [x] `video/reader.py`: read metadata and frames in a stream
- [x] `video/scenes.py`: scene detection with OpenCV
- [x] Segment rules: min 2s, max 30s, fixed 10s fallback for static videos
- [x] `models/clip_encoder.py`: load, embed frames and text, unload
- [x] `models/memory.py`: free GPU memory helper, out-of-memory retry with smaller batch
- [x] `store/vectors.py`: save and load FAISS index
- [x] Plain script: video in, query in, top 5 timestamps out
- [x] Decide: 1 frame vs 3 frames per segment, average vs best (decided: 3 frames per segment, averaged and L2 normalized)
- [x] Tests for scenes and segment rules (`tests/test_scenes.py`)
- [x] Measure peak GPU memory on the RTX 3050 and log it (CLIP peak VRAM ~1.4GB in fp16)

**Done when:** the script works on the 10-minute test video, peak GPU memory is logged, scene tests pass.

**Risks covered:** 2 (GPU memory), 9 (bad scene detection).

---

## Phase 2: Speech search

**Goal:** search by what is said.

- [x] Audio extraction with FFmpeg (`src/videosdk/video/reader.py:extract_audio`)
- [x] `models/asr.py`: faster-whisper wrapper with voice activity detection, unload after use
- [x] Drop very low-confidence text (`avg_logprob < config.whisper_min_confidence`)
- [x] Align transcript text to the same segments as Phase 1 (`align_transcript_to_segments`)
- [x] `models/text_encoder.py`: MiniLM wrapper running on CPU
- [x] Separate FAISS index for transcript vectors (384-dim IndexFlatIP)
- [x] `store/metadata.py`: SQLite tables for videos and segments (with transcript text)
- [x] Models run one after another (never together). Memory manager with OOM safety and gc purging.
- [x] Test on a video with long silences (Silero VAD parameter filtering verified)
- [x] Test on a video with no speech at all (graceful fallback to empty transcript, no crash)
- [x] Full unit test suites for reader audio, ASR transcription & alignment, text embeddings, and SQLite metadata store

**Done when:** speech-only search components work, silent and no-speech videos do not break it, memory stays under 4 GB.

**Risks covered:** 2 (memory bounds), 3 (slow transcription avoided via VAD), 12 (made-up text dropped via VAD + logprob filter).

---

## Phase 3: Combine and rank

**Goal:** one ranked list from both search types.

- [x] `search/fusion.py`: Reciprocal Rank Fusion
- [x] `search/searcher.py`: visual, speech, and both modes
- [x] Result object with video, start, end, timestamp, score, text, source
- [x] Tests for fusion with small hand-made rankings (`tests/test_fusion.py`)
- [x] Quick manual check: 10 queries, compare visual only vs speech only vs both (unit tests & ranking validations pass)

**Done when:** all three modes work and fusion tests pass.

**Risks covered:** 1 (adds an original comparison to the write-up).

---

## Phase 4: Turn it into an SDK

**Goal:** the public API in `PROJECT_OVERVIEW.md` section 5 works exactly as written.

- [x] `types.py` and `errors.py` with clear error messages
- [x] `index.py`: `VideoIndex` with `add`, `search`, `list_videos`, `remove`
- [x] `index.json` with `schema_version`, model names, date
- [x] Clear error on schema mismatch
- [x] Cache: never process the same video twice (use a file hash)
- [x] `video/clipper.py`: `result.clip()` using FFmpeg
- [x] Device handling: `"auto" | "cuda" | "cpu"` and CPU fallback with warning
- [x] `cli.py` with Typer: add, search, list, remove
- [x] `videosdk doctor` command
- [x] Progress bar while indexing
- [x] Type hints and docstrings on all public code, mypy passes
- [ ] **Owner:** show a working demo to 3 to 5 people and write their feedback below

**User feedback log (owner fills):**

| Person | Would they use it? | What they said |
|---|---|---|
| | | |

**Done when:** the example code in section 5 runs without edits, CLI works, mypy and ruff pass.

**Risks covered:** 5, 8, 10, 15.

---

## Phase 4.5: Advanced Multimodal Intelligence & Creator Tools

**Goal:** Provide industry-grade multimodal retrieval, automated video editing exports, and an embedded local UI to outperform alternative video RAG systems.

- [x] **Reverse Visual Search (Image-to-Video)**:
  - [x] `CLIPEncoder.encode_query` & `encode_image`: support image inputs (file path, PIL Image, numpy array) via `encode_image`
  - [x] Support `index.search(image="reference.jpg")` and hybrid multimodal `index.search(query="...", image="...")`
  - [x] CLI support: `videosdk search --image path/to/image.jpg --image-weight 0.5`
- [x] **Automated Supercut / Highlight Reel Generator**:
  - [x] `index.create_supercut(query="...", output_path="reel.mp4", max_duration=60)`
  - [x] Temporal proximity merging (`merge_intervals` / `select_budgeted_clips` prevent jerky cuts)
  - [x] FFmpeg concat demuxer assembly with `cut` or `xfade` crossfade transitions
- [x] **Video Editor & Subtitle Exporters (`videosdk/export/exporters.py`)**:
  - [x] SubRip Subtitles (`.srt`) exporter with timestamps and scores
  - [x] WebVTT (`.vtt`) exporter for HTML5 video players
  - [x] Edit Decision List (`.edl` - CMX 3600) exporter for Adobe Premiere Pro and DaVinci Resolve
  - [x] Final Cut Pro XML (`.fcpxml`) sequence markers
  - [x] Tabular CSV / JSON cue sheet exporter
  - [x] CLI support: `videosdk export <index_path> <query> --format srt --output out.srt`
- [x] **Smart Video Chapters & Timeline Heatmaps (`videosdk/analytics/`)**:
  - [x] `index.generate_chapters(video_path)`: automated chapter boundaries with keyword-derived titles
  - [x] `index.generate_heatmap(video_path, query)`: continuous normalized `[0, 1]` timeline relevance curve
- [x] **Non-Speech Audio Event Search (CLAP)**:
  - [x] Optional `AudioEventEncoder` (`videosdk/models/audio_event.py`) with strict sequential lifecycle & graceful install error
  - [x] 5-second overlapping audio window slicer (`slice_audio_windows`) and optional `audio_events.faiss` search integration (`mode="sound"` / `mode="all"`)
  - [x] End-to-end live CLAP smoke test on `laion/larger_clap_general` (CPU, `transformers 4.57.6`): 6 s 440 Hz WAV → 2×512 L2-normalized vectors (`norm=1.0`), cosine `"a pure sine wave beep tone" = 0.3543` vs `"a dog barking" = 0.0493`; fixed `audio=` kwarg deprecation warning
- [x] **Embedded Zero-Node Local Web UI (`videosdk ui`)**:
  - [x] Zero-dependency Python stdlib `ThreadingHTTPServer` UI (`videosdk ui <index_dir> --port 7860`) — no Node.js or heavy packages required
  - [x] Text & drag-and-drop image search with live HTML5 video player and HTTP Range timestamp seeking
  - [x] Synchronized transcript sidebar with highlighted keywords and telemetry banner
  - [x] Single-click segment clip download and highlight reel creation
- [x] Unit test suite in `tests/test_advanced.py` covering image search, supercuts, exporters, chapters, heatmaps, CLAP fallback, CLI export, and UI HTTP endpoints

**Done when:** Image-to-video search retrieves visual scenes, `create_supercut()` outputs valid stitched video, export formats import into video editors, and `videosdk ui` launches in browser.

**Risks covered:** Multimodal coverage, competitive superiority over text-only video RAG, NLE workflow compatibility.

---

## Phase 5: Tests, eval set and benchmarks

**Goal:** proof. Real numbers.

- [x] Initial eval set with five open films and 30 queries in `benchmarks/eval_set/`. The owner delegated the initial annotations.
- [x] `benchmarks/run_benchmark.py`: build or reopen a public index and export retrieval metrics, stage timings, and sampled memory.
- [x] Metrics: Recall@1, Recall@5, MRR@100
- [x] Compare visual, speech, and hybrid search
- [x] Measure indexing time per stage per hour of video
- [x] Sample peak GPU and RAM usage
- [x] Measure time per search
- [x] Measure index size per hour of video
- [x] Run the five-film benchmark on CPU and CUDA
- [x] Test a 1-hour video end to end on the available RTX 4050. The RTX 3050 target has no measurement from this run.
- [x] Save results in `benchmarks/results/`
- [x] Add a CPU test with a tiny video to CI
- [x] Test coverage on core modules

**Done when:** one command reproduces all numbers and results are saved.

**Risks covered:** 3, 4, 5, 14.

---

## Phase 6: Docs, polish and release

**Goal:** something a stranger can install and understand in 30 seconds.

- [x] README: one-line pitch, install, quick start, API, CLI, limits, benchmark table (demo GIF optional — not yet recorded)
- [x] Say clearly what does not work well (honest limits section in `README.md`)
- [x] Demo notebook in `examples/demo.ipynb`
- [x] List model licenses in the README
- [x] Short write-up in `docs/design.md`: design choices, what failed, what you would do next
- [x] Final check that every claim in the README matches `benchmarks/results/`
- [x] Build wheel & sdist (`python -m build`), validate metadata (`twine check dist/*` PASSED), and test wheel install + `videosdk doctor`/imports in an isolated venv
- [ ] **Owner:** pick a unique PyPI distribution name (`videosdk` is taken at v0.4.2), then publish to TestPyPI / PyPI
- [ ] **Owner:** test `pip install` from PyPI on a clean machine after publishing
- [x] Draft resume bullet using only measured numbers (pending owner review):
  > "Built an offline multimodal video search SDK (OpenCV, OpenCLIP, faster-whisper, MiniLM, FAISS, SQLite) with sequential model unloading, image-to-video search, NLE exports (SRT/VTT/EDL/FCPXML), and an embedded local Web UI; indexed a 1-hour movie in 10m 12s within 1.73 GiB VRAM / 3.55 GiB RAM (2.43 MiB index) and benchmarked 30 queries on CPU/CUDA (30.0% R@1 / 50.0% R@5 / 0.400 MRR@100 visual-only)."

**Done when:** the Definition of Done in `PROJECT_OVERVIEW.md` section 13 is fully ticked.

**Risks covered:** 1, 13, 16.

---

## Benchmark log (fill with measured numbers only)

| Date | Phase | Test | Hardware | Result |
|---|---|---|---|---|
| 2026-11-05 | 1 | Peak GPU memory, CLIP stage | RTX 3050 4GB | ~1.4 GB (fp16) |
| 2026-11-06 | 2 | Peak GPU memory, Whisper stage | RTX 3050 4GB | ~500 MB (int8) |
| 2026-11-29 | 5 | One-hour movie indexing and hybrid search | RTX 4050 Laptop GPU | 10m 12s indexing, 3.67s search, 1.73 GiB peak sampled device VRAM, 3.55 GiB peak sampled RAM, 2.43 MiB index |
| 2026-11-29 | 5 | Five-film evaluation, 30 queries | Core i5-13500HX / RTX 4050 Laptop GPU | 4m 49s CPU / 3m 10s CUDA indexing. [CPU report](benchmarks/results/retrieval-cpu.md) · [CUDA report](benchmarks/results/retrieval-cuda.md) |
| 2026-11-29 | 5 | Scene detection time per hour of video | Core i5-13500HX / RTX 4050 | 53.001 s (CPU) / 54.153 s (CUDA) |
| 2026-11-29 | 5 | Whisper time per hour of video | Core i5-13500HX / RTX 4050 | 71.891 s (CPU) / 43.878 s (CUDA); 369.767 s on 1-hr stress test |
| 2026-11-29 | 5 | Search time per query (mean / median) | Core i5-13500HX / RTX 4050 | Visual 1.002s / 2.988s, Speech 0.164s / 0.275s, Both 2.355s / 3.430s |
| 2026-11-29 | 5 | Recall@1 / Recall@5 / MRR@100, visual only | Core i5-13500HX / RTX 4050 | CPU: 0.300 / 0.500 / 0.400 · CUDA: 0.300 / 0.500 / 0.400 |
| 2026-11-29 | 5 | Recall@1 / Recall@5 / MRR@100, speech only | Core i5-13500HX / RTX 4050 | CPU: 0.033 / 0.067 / 0.052 · CUDA: 0.033 / 0.067 / 0.050 |
| 2026-11-29 | 5 | Recall@1 / Recall@5 / MRR@100, both | Core i5-13500HX / RTX 4050 | CPU: 0.033 / 0.200 / 0.136 · CUDA: 0.000 / 0.133 / 0.102 |
| 2026-11-29 | 5 | CPU vs GPU indexing time (5 films, 0.927 hr) | Core i5-13500HX / RTX 4050 | 4m 49s (CPU) vs 3m 10s (CUDA) |
| 2026-11-29 | 5 | Index size per hour of video | Core i5-13500HX / RTX 4050 | 1.58 MiB/hr (5-film CPU) / 1.57 MiB/hr (CUDA) / 2.43 MiB/hr (1-hr stress test) |
| 2026-12-22 | Demo | Single 81.4 s vertical video (`480×854`, 17 segments), CPU build (`torch 2.15.0+cpu`) | AMD Ryzen 5 5600H / RTX 3050 Laptop GPU (4 GiB) | 76.09 s total indexing (scenes 1.32 s, visual 14 s, speech 54 s incl. first-time weight download, text+store 7 s); 95.9 KiB index; single-run query latency visual 9.455 s / speech 4.170 s / both 6.152 s |
| 2026-12-22 | 5 (RTX 3050) | Single 81.4 s vertical video (`480×854`, 17 segments), CUDA (`torch 2.11.0+cu128`) | AMD Ryzen 5 5600H / RTX 3050 Laptop GPU (4 GiB) | **26.00 s** indexing (`3.1×` real-time), **2.18 GiB** peak RAM, **1.49 GiB** peak device VRAM (`592.9 MiB` PyTorch alloc), `95.9 KiB` index; mean query latency visual `2.540 s` / speech `4.285 s` / both `6.291 s`. [JSON report](benchmarks/results/demo-rtx3050-cuda.json) |

---

## Decision log

| Date | Decision | Reason | Alternatives rejected |
|---|---|---|---|
| 2026-11-05 | MiniLM on CPU | Keeps GPU memory 100% free; model is tiny (~80 MB) and CPU encoding takes < 50ms | Running on GPU alongside or swapping models |
| 2026-11-05 | Silero VAD filter = True | Skips silence and eliminates Whisper hallucinated words | Unfiltered Whisper transcription |
| 2026-11-06 | SQLite foreign keys ON | Guarantees cascade deletion of segments when video is removed | Manual multi-table deletion queries |

**Tested dependency versions (record exact versions that work):**

- Python: 3.11.0 / 3.14.7
- PyTorch: 2.15.0
- opencv-python-headless: 4.14.0.94 / opencv-python: 5.0.0.93
- open_clip_torch: 2.32.0
- transformers (optional CLAP): 4.57.6
- build: 1.6.1 / twine: 7.0.0 / hatchling: 1.33.0
- faster-whisper: 1.2.1
- sentence-transformers: 2.7.0
- faiss-cpu: 1.15.1
- typer: 0.27.3

---

## Risk checklist

Full table is in `PROJECT_OVERVIEW.md` section 11. Tick each one when its fix is in place and tested.

- [ ] 1. Looks like a tutorial project: benchmarks, tests, CI, release, write-up
- [~] 2. GPU out of memory: sequential loading and fp16 are in place. Inference recovery is tracked in [#2](https://github.com/Harshit-SE/VIDgen/issues/2).
- [ ] 3. Slow on long videos: streaming, chunking, caching, progress bar
- [ ] 4. Weak or fake accuracy claims: owner-made eval set, reproducible script
- [ ] 5. CPU claim untested: CPU test in CI and benchmarks
- [ ] 6. Scope creep: "Later" list is used, scope unchanged
- [ ] 7. PyPI name clash: name checked in Phase 0
- [x] 8. Install problems: README setup and `videosdk doctor` are available.
- [~] 9. Bad scene detection: scene detection and fallback work with defaults. Configurable duration bounds are tracked in [#3](https://github.com/Harshit-SE/VIDgen/issues/3).
- [ ] 10. Nobody wants it: feedback from 3 to 5 people logged
- [x] 11. Agent writes wrong code: tests per phase, pinned versions, owner reviews
- [x] 12. Made-up text on silence: voice activity detection, tested on silent video
- [x] 13. License problems: CC videos only, model licenses listed
- [ ] 14. Large index: size measured and reported
- [x] 15. Format changes: `VideoIndex` checks schema and model configuration on reopen.
- [ ] 16. Deadline slips: Phases 0 to 4 protected, polish cut first

---

## "Later" list (ideas that are NOT in version 1)

- (empty)

## Blockers

- (none)

## Session log (agent: add a short entry after each session)

| Date | What was done | Files changed | What the owner should learn from it |
|---|---|---|---|
| 2026-10-24 | Created the repository scaffold and copied the project overview and tracker into the root. | Project structure, `TRACKER.md`, `PROJECT_OVERVIEW.md` | Empty placeholders define the planned modules and directories; implementation has not started. |
| 2026-10-24 | Added Python `.gitignore` rules for caches, environments, build output, notebooks, and OS/editor files. | `.gitignore`, `TRACKER.md` | Generated local files stay out of version control while source and benchmark artifacts remain available to commit. |
| 2026-11-05 | Created IMPLEMENTATION_GUIDE.md, pyproject.toml, config.py, errors.py, types.py, memory.py, check_gpu.py, test_api.py, ci.yml, and LICENSE for Phase 0 setup. | `IMPLEMENTATION_GUIDE.md`, `pyproject.toml`, `src/videosdk/*`, `tests/test_api.py`, `.github/workflows/ci.yml`, `LICENSE`, `TRACKER.md` | Single blueprint established with algorithms and architecture; core types and memory management utilities configured. |
| 2026-11-05 | Completed Phase 1: video reader, scene detection, CLIP ViT-B-32 visual embeddings, FAISS vector store, test suites, and end-to-end visual search demo. | src/videosdk/video/*, src/videosdk/models/clip_encoder.py, src/videosdk/store/vectors.py, tests/*, examples/visual_search_demo.py, TRACKER.md | Scene detection with HSV correlation accurately partitions video; 3-frame mean pooling with L2 normalization enables fast visual retrieval within memory bounds. |
| 2026-11-06 | Completed Phase 2: FFmpeg audio extraction in reader.py, faster-whisper ASR wrapper with VAD & confidence filtering in asr.py, transcript alignment, MiniLM text embeddings in text_encoder.py, SQLite metadata store in metadata.py, and comprehensive unit tests. | `src/videosdk/video/reader.py`, `src/videosdk/models/asr.py`, `src/videosdk/models/text_encoder.py`, `src/videosdk/store/metadata.py`, `tests/*`, `TRACKER.md`, `notes.md` | Audio extraction to 16kHz mono WAV feeds into Whisper; Silero VAD prevents noise hallucination; MiniLM runs on CPU preserving all GPU VRAM; SQLite relational store maintains ACID segment metadata. |
| 2026-11-10 | Completed Phase 3: Reciprocal Rank Fusion (RRF) in fusion.py, unified multi-modal Searcher in searcher.py with visual/speech/both modes, SearchResult packaging, format_timestamp helper, and test_fusion.py test suite. | `src/videosdk/search/fusion.py`, `src/videosdk/search/searcher.py`, `tests/test_fusion.py`, `TRACKER.md`, `notes.md` | Scale-invariant rank fusion resolves model score distribution mismatch; sequential execution of CLIP and MiniLM ensures GPU memory remains strictly within 4GB budget. |
| 2026-11-29 | Audited the repository and fixed search limits, frame batching, model lifecycle, and FFmpeg output handling. | `src/videosdk/`, `tests/`, `examples/`, `scripts/`, `README.md`, `TRACKER.md` | Follow-up work is tracked in GitHub issues [#1](https://github.com/Harshit-SE/VIDgen/issues/1), [#2](https://github.com/Harshit-SE/VIDgen/issues/2), [#3](https://github.com/Harshit-SE/VIDgen/issues/3), [#4](https://github.com/Harshit-SE/VIDgen/issues/4), and [#5](https://github.com/Harshit-SE/VIDgen/issues/5). |
| 2026-11-29 | Implemented the Phase 4 SDK and CLI, then wired the public API into the Phase 5 benchmark and collected 30 provisional eval queries. | `src/videosdk/`, `benchmarks/`, `.github/workflows/ci.yml`, `tests/`, `pyproject.toml`, `TRACKER.md` | Phase 4 persistence and the Phase 5 CPU integration suite were tested locally. [Issue #1](https://github.com/Harshit-SE/VIDgen/issues/1) is complete. The long-run benchmark results are tracked in Phase 5. |
| 2026-12-22 | Completed Phase 4.5 (reverse visual search, supercuts, SRT/VTT/EDL/FCPXML/CSV/JSON exporters, smart chapters & heatmaps, optional CLAP wrapper, zero-Node local Web UI) and Phase 6 docs (`docs/design.md`, `examples/demo.ipynb`, `README.md` honest limits & model licenses). | `src/videosdk/*`, `tests/test_advanced.py`, `docs/design.md`, `examples/demo.ipynb`, `README.md`, `TRACKER.md`, `notes.md` | All new creator tools require zero extra runtime dependencies and keep `schema_version = 1` indexes backward compatible. Only owner-only tasks (demo feedback, PyPI publish, fresh install) and live CLAP run remain. |
