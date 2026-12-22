# VideoSDK 🎥🔍

> **Search inside videos by what is said and what is seen. Fully offline.**

[![CI](https://github.com/harshit/videosdk/actions/workflows/ci.yml/badge.svg)](https://github.com/harshit/videosdk/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)
[![Type Checked: mypy](https://img.shields.io/badge/type%20checked-mypy-informational.svg)](http://mypy-lang.org/)
[![Hardware: 4GB GPU / CPU](https://img.shields.io/badge/hardware-4GB%20VRAM%20%2F%20CPU-success.svg)](#hardware-requirements--limits)

---

## 📖 Table of Contents

- [Overview](#-overview)
- [Why VideoSDK?](#-why-videosdk)
- [Key Features](#-key-features)
- [System Architecture](#-system-architecture)
  - [Indexing Pipeline](#indexing-pipeline)
  - [Search & Fusion Pipeline](#search--fusion-pipeline)
  - [Planned Project Layout](#planned-project-layout)
  - [On-Disk Index Format](#on-disk-index-format)
- [Tech Stack](#-tech-stack)
- [Hardware Requirements & Limits](#-hardware-requirements--limits)
- [Installation & Setup](#-installation--setup)
  - [Prerequisites](#prerequisites)
  - [Clone & Virtual Environment](#1-clone-and-create-environment)
  - [Install Dependencies](#2-install-dependencies)
  - [GPU Acceleration (Optional)](#3-gpu-acceleration-optional)
  - [Verify Environment](#4-verify-environment)
- [Quickstart Guide](#-quickstart-guide)
  - [Python API](#python-api)
  - [Command-Line Interface (CLI)](#command-line-interface-cli)
  - [Running the Phase 1 Prototype Demo](#running-the-prototype-demo)
- [Benchmark results](#benchmark-results)
- [Roadmap & Development Tracker](#-roadmap--development-tracker)
- [Development & Testing](#-development--testing)
  - [Running Unit Tests](#running-tests)
  - [Code Quality & Linting](#code-quality--linting)
- [Contributing](#-contributing)
  - [Workflow](#contribution-workflow)
  - [Coding Standards](#coding-standards)
- [License & Attributions](#-license--attributions)

---

## 🌟 Overview

**VideoSDK** is an embedded, lightweight Python library and CLI designed to semantically index and search video collections completely offline. By pairing visual frame embeddings with speech-to-text transcript retrieval, VideoSDK allows you to query long-form videos using everyday natural language (e.g., *"where is gradient descent explained?"* or *"red sports car drifting"*).

Unlike cloud-dependent video search services, VideoSDK requires **no external API keys**, transmits **zero private footage**, and runs efficiently on everyday consumer hardware (including laptops with a modest **4 GB GPU** or purely on **CPU**).

```
"show me the diagram of the neural network"
                  │
         ┌────────┴────────┐
         ▼                 ▼
   [Visual Match]    [Speech Match]
   OpenCLIP ViT-B/32 faster-whisper + MiniLM
         │                 │
         └────────┬────────┘
                  ▼
      Reciprocal Rank Fusion (RRF)
                  │
                  ▼
  🏆 Timestamp 14:28 | Score 0.032 | "Here is the network architecture..."
  ✂️ Instant Clip Extraction via FFmpeg
```

---

## 💡 Why VideoSDK?

1. **Videos are Black Boxes:** Finding a specific concept or visual moment traditionally means scrubbing hours of footage by hand.
2. **Cloud APIs are Costly and Intrusive:** Enterprise multimodal search platforms charge recurring per-minute indexing fees and require uploading sensitive video data to third-party clouds.
3. **Open-Source Tooling is Fragmented:** Most repositories are one-off tutorial scripts that combine Whisper and CLIP in an in-memory loop, rather than offering a structured, reusable library with robust metadata and vector persistence.
4. **Heavy VRAM Demands:** State-of-the-art vision-language models typically require 16 GB to 24 GB VRAM. VideoSDK is engineered from the ground up for a **4 GB VRAM ceiling** through strict **sequential model execution** and proactive memory freeing.

---

## ✨ Key Features

- 🧠 **Dual-Modal Semantic Search:** Search by visual scenes (`mode="visual"`), spoken audio (`mode="speech"`), or rank both simultaneously (`mode="both"`).
- 🔀 **Reciprocal Rank Fusion (RRF):** Merges visual and speech rankings using scale-invariant RRF ($k=60$), eliminating arbitrary score-weight tuning.
- ⚡ **Sequential Model Loading:** The visual and speech search paths load encoders on demand and release them after each stage. Sentence-Transformers runs on CPU.
- 🎬 **Scene Segmentation:** HSV histogram correlation detects scene boundaries. Segmentation targets 2–30 second clips and falls back to 10-second windows for static videos.
- 🎙️ **Hallucination-Resistant Speech Transcription:** `faster-whisper` integrated with Silero Voice Activity Detection (VAD) automatically skips silence and filters low-confidence artifacts (`avg_logprob < -1.0`).
- ✂️ **Video Clipping & Supercuts:** Export matched highlights using FFmpeg stream copy, or compile multi-hit highlight reels via `index.create_supercut()` with interval merging and cut/crossfade transitions.
- 🖼️ **Reverse Visual Search:** Query indexed videos with a reference image (`index.search(image="ref.jpg")`) or blend text + image embeddings.
- 🧾 **NLE & Subtitle Exports:** Export search hits directly to `.srt`, `.vtt`, `.edl` (CMX 3600 for Premiere / DaVinci Resolve), `.fcpxml` (Final Cut Pro XML), `.csv`, and `.json`.
- 📊 **Smart Chapters & Timeline Heatmaps:** Segment long videos into topic-labeled chapters (`generate_chapters()`) and generate normalized `[0, 1]` query-relevance curves (`generate_heatmap()`).
- 🎧 **Optional Non-Speech Sound Events (CLAP):** Plug in optional `transformers`-backed CLAP embeddings (`AudioEventEncoder`) for searching sound effects under strict sequential memory rules.
- 🖥️ **Zero-Node Local Web UI:** Launch an embedded HTML5 search interface with `videosdk ui <index_dir>` (no Node.js build step required, HTTP Range seeking, transcript highlights, and one-click clip download).
- 📦 **Embedded Storage:** Self-contained file-based storage using SQLite for structured metadata and FAISS (`IndexFlatIP`) for vector similarity. Zero external database servers required.

---

## 🏗️ System Architecture

### Indexing Pipeline

The `index.add("video.mp4")` pipeline runs through these stages:

```mermaid
flowchart TD
    A["Input Video (.mp4, .mkv, .mov)"] --> B["1. Video Reader & Validation<br/>(OpenCV metadata extraction, SHA-256 hash dedup)"]
    B --> C["2. Scene Boundary Detection<br/>(HSV histogram correlation, 2s-30s rules, 10s fallback)"]
    C --> D["3. Visual Embedding<br/>(OpenCLIP ViT-B/32, 3 frames/segment, mean pooling)"]
    D --> E["🔴 Unload CLIP & Clear VRAM Cache"]
    E --> F["4. Audio Extraction & Speech-to-Text<br/>(FFmpeg 16kHz WAV + faster-whisper with Silero VAD)"]
    F --> G["🔴 Unload Whisper & Clear VRAM Cache"]
    G --> H["5. Transcript Segmentation & Embedding<br/>(all-MiniLM-L6-v2 on CPU, 384-dim vectors)"]
    H --> I["6. Persistence<br/>(Write SQLite metadata & FAISS index files)"]
```

### Search & Fusion Pipeline

When running `index.search("query", mode="both", top_k=5)`:

```mermaid
flowchart LR
    Q["User Query String"] --> V_Enc["CLIP Text Encoder"]
    Q --> T_Enc["MiniLM Text Encoder"]
    
    V_Enc --> V_Search["Visual FAISS<br/>(IndexFlatIP, 512-dim)"]
    T_Enc --> T_Search["Transcript FAISS<br/>(IndexFlatIP, 384-dim)"]
    
    V_Search --> RRF["Reciprocal Rank Fusion<br/>RRF_score = Σ 1 / (60 + rank)"]
    T_Search --> RRF
    
    RRF --> Meta["SQLite Metadata Join<br/>(Video path, start/end timestamps, text)"]
    Meta --> Out["Ranked List of SearchResult Objects"]
```

---

### 📂 Planned Project Layout

The repository is modularized with clean separation between video processing, machine learning models, storage backends, and search fusion:

```
VIDgen/
├── pyproject.toml              # Build config, dependencies, ruff/mypy/pytest settings
├── README.md                   # Project documentation and quickstart
├── LICENSE                     # MIT License
├── PROJECT_OVERVIEW.md         # Source of truth specification and requirements
├── IMPLEMENTATION_GUIDE.md     # Detailed architectural and implementation reference
├── TRACKER.md                  # Milestone, phase, and engineering decision log
├── notes.md                    # Working notes and module references
│
├── .github/
│   └── workflows/
│       └── ci.yml              # GitHub Actions CI matrix (Python 3.10, 3.11, 3.12)
│
├── src/videosdk/               # Core VideoSDK library package
│   ├── __init__.py             # Exports VideoIndex and version
│   ├── index.py                # Public VideoIndex facade (add, search, list, remove)
│   ├── types.py                # Dataclasses: VideoMeta, SearchResult
│   ├── config.py               # Hyperparameters, thresholds, and model configurations
│   ├── errors.py               # Explicit exception hierarchy
│   │
│   ├── video/                  # Video ingest and manipulation
│   │   ├── reader.py           # Streamed frame reader, seeking, and metadata extraction
│   │   ├── scenes.py           # HSV histogram scene detection & segmentation logic
│   │   └── clipper.py          # Fast FFmpeg stream-copy video cutter
│   │
│   ├── models/                 # Deep learning model wrappers (isolated life cycles)
│   │   ├── memory.py           # Device detection, GPU memory tracking, and OOM retry
│   │   ├── clip_encoder.py     # OpenCLIP image & text encoder wrapper
│   │   ├── asr.py              # faster-whisper ASR wrapper with VAD filtering
│   │   └── text_encoder.py     # sentence-transformers (all-MiniLM-L6-v2) wrapper
│   │
│   ├── store/                  # On-disk indexing and persistence
│   │   ├── vectors.py          # FAISS IndexFlatIP vector storage and similarity search
│   │   └── metadata.py         # SQLite storage for video records, segments, and text
│   │
│   ├── search/                 # Cross-modal query resolution
│   │   ├── fusion.py           # Reciprocal Rank Fusion (RRF) algorithm
│   │   └── searcher.py         # Search coordinator for visual, speech, and fusion modes
│   │
│   └── cli.py                  # Typer-powered command-line interface
│
├── tests/                      # Comprehensive test suite
│   ├── test_reader.py          # Video metadata and frame streaming tests
│   ├── test_scenes.py          # Scene boundary detection and fallback rule tests
│   ├── test_clip_encoder.py    # OpenCLIP embedding and normalization tests
│   ├── test_store.py           # FAISS and SQLite persistence tests
│   ├── test_fusion.py          # RRF ranking verification tests
│   ├── test_api.py             # Public VideoIndex end-to-end API tests
│   └── data/                   # Synthetic test videos and fixtures
│
├── benchmarks/                 # Reproducible performance and evaluation suite
│   ├── run_benchmark.py        # Benchmark harness (speed, memory, Recall@K, MRR)
│   ├── eval_set/               # Evaluation video registry and ground-truth labels
│   └── results/                # Measured runtime and accuracy tables
│
├── examples/                   # Practical guides and runnable examples
│   ├── visual_search_demo.py   # Standalone visual search prototype script
│   └── demo.ipynb              # Interactive Jupyter notebook walkthrough
│
└── scripts/                    # Developer utility scripts
    └── check_gpu.py            # Local CUDA and VRAM sanity verification tool
```

---

### 💾 On-Disk Index Format

VideoSDK stores each complete update in a generation directory and publishes it by atomically replacing `index.json`.

```
my_index/
├── index.json          # Schema, model configuration, and active generation
└── data-<generation>/
    ├── meta.sqlite     # Video catalog and segment records
    ├── visual.faiss    # FAISS IndexFlatIP holding 512-dim visual embeddings
    └── text.faiss      # FAISS IndexFlatIP holding 384-dim transcript embeddings
```

#### SQLite Schema

```sql
CREATE TABLE videos (
    video_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    file_path   TEXT NOT NULL UNIQUE,
    file_hash   TEXT NOT NULL,        -- SHA-256 for instant deduplication
    duration    REAL NOT NULL,        -- Duration in seconds
    fps         REAL NOT NULL,
    width       INTEGER NOT NULL,
    height      INTEGER NOT NULL,
    added_at    TEXT NOT NULL         -- ISO-8601 timestamp
);

CREATE TABLE segments (
    segment_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    video_id        INTEGER NOT NULL REFERENCES videos(video_id) ON DELETE CASCADE,
    start_time      REAL NOT NULL,    -- Segment start (seconds)
    end_time        REAL NOT NULL,    -- Segment end (seconds)
    transcript_text TEXT DEFAULT '',  -- Spoken text in this time window
    visual_index_id INTEGER NOT NULL, -- Row index in visual.faiss
    text_index_id   INTEGER DEFAULT -1, -- Row index in text.faiss (-1 if silent)
    UNIQUE(video_id, start_time)
);
```

---

## 🛠️ Tech Stack

| Component | Technology | Rationale |
|---|---|---|
| **Core Language** | Python 3.10+ | Standard ecosystem for machine learning and computer vision. |
| **Video Decoding & Scenes** | OpenCV (`opencv-python-headless`) | Fast lazy frame sampling; HSV histogram correlation for scene cuts. |
| **Media Operations** | FFmpeg (system binary) | Instant stream-copy clipping (`-c copy`) and 16 kHz audio extraction. |
| **Visual Embeddings** | OpenCLIP (`ViT-B-32`) | Lightweight (~150 MB weights, ~600 MB VRAM in fp16); shared vision-text space. |
| **Speech-to-Text** | `faster-whisper` (`base`) | Up to 4× faster than vanilla Whisper; CTranslate2 int8 quantization with Silero VAD. |
| **Transcript Embeddings**| `sentence-transformers` (`all-MiniLM-L6-v2`) | Compact 384-dim embeddings (~80 MB); executes swiftly on CPU. |
| **Vector Index** | FAISS (`faiss-cpu`) | Sub-millisecond exact cosine search (`IndexFlatIP`); 0 MB GPU footprint. |
| **Metadata Storage** | SQLite (`sqlite3`) | Embedded, serverless, atomic, single-file relational storage. |
| **CLI Framework** | Typer + Rich | Strictly typed commands, automated help menus, and progress formatting. |
| **Quality & Tooling** | Ruff, Mypy, Pytest | Enforces type safety, PEP standards, and comprehensive test coverage. |

---

## ⚙️ Hardware Requirements & Limits

VideoSDK is engineered for everyday development setups:

| Spec | Recommended GPU Setup | Minimum CPU Fallback Setup |
|---|---|---|
| **Processor** | Modern x86-64 CPU (4+ cores) | Modern x86-64 or Apple Silicon CPU |
| **RAM** | 8 GB RAM | 8 GB RAM |
| **GPU / VRAM** | NVIDIA GPU with **4 GB VRAM** (e.g., RTX 3050 Laptop) | None (pure CPU execution) |
| **Disk Space** | ~2 GB free (models and indexes) | ~2 GB free |
| **OS** | Linux, macOS, or Windows 10/11 | Linux, macOS, or Windows 10/11 |

> [!NOTE]
> GPU memory usage depends on the models, batch size, and hardware. Automatic out-of-memory recovery for model inference is pending.

---

## 🚀 Installation & Setup

### Prerequisites

1. **Python 3.10 or higher**
2. **FFmpeg installed and available on system `PATH`**:
   - **Linux (Ubuntu/Debian):** `sudo apt update && sudo apt install -y ffmpeg`
   - **macOS (Homebrew):** `brew install ffmpeg`
   - **Windows (winget / Chocolatey):** `winget install Gyan.FFmpeg` or `choco install ffmpeg`

Verify FFmpeg in your terminal:
```bash
ffmpeg -version
```

---

### 1. Clone and Create Environment

```bash
# Clone the repository
git clone https://github.com/Harshit-SE/VIDgen.git
cd VIDgen

# Create and activate virtual environment
python -m venv .venv

# On Linux/macOS:
source .venv/bin/activate

# On Windows (PowerShell):
.venv\Scripts\Activate.ps1
```

---

### 2. Install Dependencies

Install the core SDK along with development dependencies:

```bash
pip install --upgrade pip
pip install -e ".[dev]"
```

---

### 3. GPU Acceleration (Optional)

By default, PyTorch may install a CPU-only binary. If you have an NVIDIA GPU (e.g. RTX 3050), install the CUDA-enabled build:

```bash
# For CUDA 12.1:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# For CUDA 11.8:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

---

### 4. Verify Environment

Run the bundled diagnostic script to check available compute devices and memory:

```bash
python scripts/check_gpu.py
```

Expected output:
```text
=== GPU & System Memory Check ===
Python version  : 3.10.x / 3.11.x
PyTorch version : 2.x.x
CUDA available  : True
Device name     : NVIDIA GeForce RTX 3050 Laptop GPU
Total VRAM      : 4096.0 MB
Free VRAM       : 3450.0 MB
Allocated VRAM  : 0.0 MB
=================================
```

---

## ⚡ Quickstart Guide

The first indexing run may download the OpenCLIP, Whisper, and MiniLM model weights. Subsequent runs can use the local cache.

### Python API

The primary interface is [`VideoIndex`](src/videosdk/index.py).

```python
from videosdk import VideoIndex

# 1. Initialize or open an index directory
index = VideoIndex(index_dir="my_index", device="auto")  # "auto" | "cuda" | "cpu"

# 2. Add video files to index (extracts scenes, embeds visuals, transcribes audio)
index.add("lectures/cs101_lecture1.mp4")
index.add("lectures/cs101_lecture2.mp4")

# 3. Perform a semantic search
# Modes: "both" (visual + speech fusion), "visual" (visual only), "speech" (transcript only)
results = index.search(
    query="where is backpropagation explained on the whiteboard?",
    top_k=5,
    mode="both"
)

# 4. Inspect ranked matches
for rank, match in enumerate(results, start=1):
    print(f"#{rank} [{match.timestamp}] Score: {match.score:.4f} (Source: {match.source})")
    print(f"   Video: {match.video} ({match.start:.1f}s - {match.end:.1f}s)")
    if match.text:
        print(f"   Spoken: \"{match.text}\"")

# 5. Extract an instant highlight clip of the top match
best_match = results[0]
best_match.clip("highlights/backprop_explanation.mp4")
print("Saved highlight clip successfully!")

# 6. Index management utilities
indexed_videos = index.list_videos()
print("Currently indexed videos:", indexed_videos)

# Remove a video and all associated segments/vectors
index.remove("lectures/cs101_lecture2.mp4")
```

#### Result Object Structure

Every item in `results` is an instance of [`SearchResult`](src/videosdk/types.py):

| Attribute | Type | Description |
|---|---|---|
| `video` | `str` | Absolute or relative path to the original video file. |
| `start` | `float` | Start offset of the matching segment in seconds. |
| `end` | `float` | End offset of the matching segment in seconds. |
| `timestamp` | `str` | Human-readable timestamp string (`"MM:SS"` or `"H:MM:SS"`). |
| `score` | `float` | Computed relevance score (higher is more relevant). |
| `text` | `str` | Transcript text spoken during this segment (if any). |
| `source` | `str` | Retrieval origin: `"visual"`, `"speech"`, or `"both"`. |
| `clip(path)` | `Callable` | Extracts the segment into `path` using FFmpeg stream copy. |

---

### Command-Line Interface (CLI)

The CLI is available after installing the package.

```bash
# Add a video to an index
videosdk add my_index ./recordings/presentation.mp4

# Search an index
videosdk search my_index "quantum computing principles" --top-k 5 --mode both

# Search visual content only
videosdk search my_index "cat jumping on table" --mode visual

# Search spoken transcripts only
videosdk search my_index "quarterly earnings projection" --mode speech

# List all indexed videos
videosdk list my_index

# Remove a video from the index
videosdk remove my_index ./recordings/presentation.mp4

# Reverse visual search using a reference image
videosdk search my_index --image ./reference.jpg --top-k 5

# Export search results for VLC / DaVinci Resolve / Premiere
videosdk export my_index "quantum computing" --format srt --output hits.srt
videosdk export my_index "quantum computing" --format edl --output timeline.edl

# Launch embedded local Web UI (no Node.js required)
videosdk ui my_index --port 7860
```

---

### Running the Prototype Demo

To test visual search independently on any video file:

```bash
python examples/visual_search_demo.py path/to/sample_video.mp4 "person presenting a slide"
```

---

## Benchmark results

Both runs used the same five open films (55 minutes 37 seconds) and 30 provisional
queries. Matches required temporal IoU of at least 0.3, with a retrieval depth
of 100. The benchmark ran on Windows 11 with an Intel Core i5-13500HX and an RTX
4050 Laptop GPU.

| Device | Mode | Recall@1 | Recall@5 | MRR@100 | Mean query |
| --- | --- | ---: | ---: | ---: | ---: |
| CPU | Visual | 30.0% | 50.0% | 0.400 | 1.00 s |
| CPU | Speech | 3.3% | 6.7% | 0.052 | 0.16 s |
| CPU | Hybrid | 3.3% | 20.0% | 0.136 | 2.355 s |
| RTX 4050 | Visual | 30.0% | 50.0% | 0.400 | 2.99 s |
| RTX 4050 | Speech | 3.3% | 6.7% | 0.050 | 0.27 s |
| RTX 4050 | Hybrid | 0.0% | 13.3% | 0.102 | 3.43 s |

Fresh indexing took **4m 49s on CPU** and **3m 10s on the RTX 4050**. Query
latencies include loading the index and encoders. The starter set is visual-heavy
and the labels are provisional. [Dataset and methodology](benchmarks/eval_set/README.md) ·
[CPU report](benchmarks/results/retrieval-cpu.md) · [CUDA report](benchmarks/results/retrieval-cuda.md)

A separate one-hour movie indexed in **10m 12s** on the RTX 4050, with **1.73 GiB**
peak sampled device VRAM and **3.55 GiB** peak sampled RAM. The subsequent hybrid
query returned a match. [Stress-test measurements](benchmarks/results/stress-cuda.json)

### Single-Video Benchmark (RTX 3050 Laptop — CUDA vs CPU Build)

Measured on Windows 11 with an **AMD Ryzen 5 5600H** and **NVIDIA GeForce RTX 3050 Laptop GPU (4096 MiB)** using FFmpeg 9.1 and Python 3.11.0 on an **`81.4 s` vertical MP4** (`480×854`, `24 fps`, `1953` frames, `17` segments, **`98,222` bytes** index). [RTX 3050 CUDA JSON report](benchmarks/results/demo-rtx3050-cuda.json)

| Run | PyTorch Build | Indexing Time | Peak RAM | Peak Device VRAM | Visual Query (mean) | Speech Query (mean) | Hybrid Query (mean) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **RTX 3050 (CUDA)** | `2.11.0+cu128` | **26.00 s** (`3.1×` real-time) | **2.18 GiB** | **1.49 GiB** (`592.9 MiB` PyTorch alloc) | **2.54 s** | 4.29 s | 6.29 s |
| **CPU build (incl. weight download)** | `2.15.0+cpu` | 76.09 s | — | — | 9.46 s *(1st cold load)* | 4.17 s | 6.15 s |

- **CUDA stage breakdown (`26.00 s` total):** `scenes` `1.64 s` · `visual` (OpenCLIP fp16) `~14 s` · `speech` (FFmpeg + Whisper `base` int8) `~5 s` · `text` (MiniLM) + `store` `~4 s`.
- **Query latency:** Mean across 3 queries per mode (`"person"`, `"curse"`, `"gold shadow"`) including cold encoder load/unload on each call.
- **Prior RTX 3050 GPU memory checks (Phases 1–2):** `~1.4 GB` peak VRAM (OpenCLIP fp16), `~500 MB` peak VRAM (Whisper `base` int8).

> Full 5-film evaluation and 1-hour stress test were measured on the RTX 4050 above; running the same multi-film set on the RTX 3050 is optional follow-up work.

## ⚠️ Known Limits (Honest)

- **Cold query latency:** Search currently loads and unloads encoders per call, so CUDA mean query latency in the Phase 5 benchmark is ~3.0 s (visual) / ~3.4 s (hybrid). Keeping a warm daemon is planned future work.
- **Unweighted RRF on visual-heavy queries:** On our visual-centric 30-query starter set, unweighted hybrid RRF (`3.3%` R@1 CPU / `0.0%` R@1 CUDA) scored below visual-only (`30.0%` R@1) because sparse/unrelated speech matches dilute visual ranks. See [docs/design.md](docs/design.md) for the full analysis.
- **Keyframe-aligned clipping:** `cut_clip()` uses FFmpeg `-c copy` for speed, so start/end times snap to the nearest source keyframe.
- **Gradual transitions & dark scenes:** HSV histogram scene detection can miss slow cross-fades or under-split low-contrast dark footage.
- **Optional CLAP weights:** Non-speech audio-event search (`videosdk.models.audio_event`) requires installing `transformers` and downloading CLAP model weights (~600 MB+). It is kept optional so the core SDK remains lightweight.
- **Automatic OOM batch recovery during inference:** Sequential unloading and fp16 are active; full `oom_retry()` integration into CLIP encoding is tracked in issue #2.
- **RTX 3050 5-film & 1-hr stress test optional:** The 1-hour stress test (`1.73 GiB` peak VRAM) and 5-film benchmark ran on an RTX 4050 Laptop GPU. The RTX 3050 Laptop GPU is verified on a real single-video CUDA run (`26.00 s` for `81.4 s`, **`1.49 GiB`** peak device VRAM, **`592.9 MiB`** peak PyTorch alloc).

## 🗺️ Roadmap & Development Tracker

Development progress is tracked in [TRACKER.md](TRACKER.md):

| Phase | Milestone | Focus Areas | Status |
|:---:|---|---|:---:|
| **0** | **Setup & Foundation** | Repo structure, packaging (`pyproject.toml`), CI workflow, GPU memory utils | ✅ Completed |
| **1** | **Visual Search Prototype** | OpenCV reader, HSV scene detection, OpenCLIP embedding, FAISS index | ✅ Completed |
| **2** | **Speech Search** | FFmpeg audio extraction, `faster-whisper` + VAD, MiniLM embeddings, SQLite | ✅ Completed |
| **3** | **Multimodal Fusion** | Reciprocal Rank Fusion (RRF), cross-modal coordinator, typed search results | ✅ Completed |
| **4** | **Public SDK & CLI** | `VideoIndex` class, Typer CLI commands, error management, docstrings | 🟡 Implemented (awaiting owner demo feedback) |
| **4.5** | **Multimodal & Creator Tools** | Image search, supercuts, SRT/VTT/EDL/FCPXML/CSV/JSON exports, chapters, heatmaps, optional CLAP, zero-Node Web UI | ✅ Implemented (CLAP optional) |
| **5** | **Evaluation & Benchmarks**| Starter evaluation set, Recall@1/5, MRR, speed/memory profiling | ✅ Measured |
| **6** | **Release & Distribution** | Demo notebook, design write-up, README polish, model licenses, PyPI release | 🟡 Docs complete (PyPI publish pending owner) |

See [docs/design.md](docs/design.md) for architectural rationale, what failed in benchmarks, and next steps. See [examples/demo.ipynb](examples/demo.ipynb) for an interactive walkthrough notebook.

---

## 🧪 Development & Testing

### Running Tests

We use `pytest` for unit and integration testing. Run tests locally:

```bash
# Set PYTHONPATH to include src/
# Linux / macOS:
PYTHONPATH=src pytest

# Windows (PowerShell):
$env:PYTHONPATH="src"; pytest
```

Run specific test modules:
```bash
$env:PYTHONPATH="src"; pytest tests/test_scenes.py tests/test_reader.py
```

### Code Quality & Linting

All contributions must pass strict Ruff linting and Mypy static type checking:

```bash
# Run Ruff linting
ruff check src/ tests/

# Run Ruff code formatting check
ruff format --check src/ tests/

# Run Mypy static type checking
mypy src/videosdk/
```

---

## 🤝 Contributing

We welcome community contributions! Please follow these steps:

### Contribution Workflow

1. **Fork the Repository:** Create a personal fork on GitHub.
2. **Create a Feature Branch:**
   ```bash
   git checkout -b feature/your-feature-name
   ```
3. **Set Up Development Environment:**
   ```bash
   pip install -e ".[dev]"
   ```
4. **Implement Your Changes:**
   - Write clean, self-documenting code with comprehensive type hints.
   - Maintain the **sequential model loading rule** to protect the 4 GB VRAM limit.
   - Add unit tests under `tests/` for all newly introduced functionality.
5. **Verify Quality Checks:**
   ```bash
   ruff check src/ tests/
   mypy src/videosdk/
   pytest
   ```
6. **Submit a Pull Request:** Open a PR against `main` describing your changes, motivation, and test verification results.

### Coding Standards

- **Type Annotations:** All public classes and functions must include full type signatures.
- **Explicit Exceptions:** Avoid raw standard exceptions; raise custom exceptions from [`videosdk.errors`](src/videosdk/errors.py) with helpful recovery messages.
- **Memory Responsibility:** Never leave models or large tensors resident on the GPU outside active inference routines. Always call `unload_model()` and clean caches.

---

## 📄 License & Attributions

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

### Model & Tool Licenses

| Component / Model | Default Artifact | License |
| --- | --- | --- |
| **VideoSDK** | This repository | MIT |
| **OpenCLIP** (`ViT-B-32` / `laion2b_s34b_b79K`) | Vision-text embeddings | MIT (code); verify checkpoint card |
| **faster-whisper** (`base`) | CTranslate2 Whisper ASR | MIT |
| **Sentence-Transformers** (`all-MiniLM-L6-v2`) | Speech transcript embeddings | Apache-2.0 |
| **CLAP** (`laion/larger_clap_general`, optional) | Non-speech audio event embeddings | Apache-2.0 / CC0-1.0 (verify dataset cards before redistribution) |
| **FAISS** (`faiss-cpu`) | Exact vector similarity search | MIT |
| **OpenCV** (`opencv-python-headless`) | Decoding & scene histograms | Apache-2.0 |
| **FFmpeg** (external binary) | Audio extraction & stream clipping | LGPL / GPL depending on your system build |

### Acknowledgements & Open-Source Models

VideoSDK is built upon outstanding open-source models and foundational tools:
- **[OpenCLIP](https://github.com/mlfoundations/open_clip)** (`ViT-B-32`): Visual and text joint embedding models trained on LAION-2B.
- **[faster-whisper](https://github.com/SYSTRAN/faster-whisper)**: CTranslate2 reimplementation of OpenAI Whisper with Silero VAD integration.
- **[Sentence-Transformers](https://sbert.net/)** (`all-MiniLM-L6-v2`): High-efficiency semantic sentence embeddings.
- **[FAISS](https://github.com/facebookresearch/faiss)**: Fast nearest neighbor vector indexing by Meta AI.
- **[OpenCV](https://opencv.org/)**: Computer vision framework for real-time video decoding and histogram analysis.
- **[FFmpeg](https://ffmpeg.org/)**: The universal media processing toolkit.
