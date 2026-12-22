# VideoSDK Design Choices & Honest Retrospective

This document explains *why* VideoSDK is built the way it is, what our Phase 5
measurements actually showed, and what we would improve next.

## 1. One Model in Memory at a Time

Consumer laptops commonly have **4 GB of GPU VRAM** (for example, RTX 3050
Laptop GPUs). Holding OpenCLIP, Whisper, and Sentence-Transformers resident at
the same time easily pushes past 4 GB and forces crashes or slow swap thrashing.

VideoSDK enforces a **strict sequential model lifecycle**:

1. Load OpenCLIP → embed sampled frames → call `unload()` (drop refs, `gc.collect()`, `torch.cuda.empty_cache()`).
2. Load `faster-whisper` → transcribe extracted 16 kHz WAV with Silero VAD → call `unload()`.
3. Load `all-MiniLM-L6-v2` on CPU → embed aligned transcript text → call `unload()`.
4. Persist SQLite metadata + FAISS indexes atomically into a new `data-<generation>/` folder and replace `index.json`.

**Measured result (Phase 5 stress test, RTX 4050 Laptop GPU):** Indexing a full
1-hour movie peaked at **1.73 GiB VRAM** and **3.55 GiB RAM** with an index size
of **2.43 MiB**.

## 2. Histogram Scene Detection Over Neural Detectors

We use OpenCV HSV histogram correlation (`cv2.compareHist`) sampled at 0.5 s
intervals with guardrails (`min = 2s`, `max = 30s`, `fallback = 10s` for static
videos).

- **Why:** Runs purely on CPU with zero GPU VRAM, zero model downloads, and
  predictable latency (~53–54 s per hour of video on the i5-13500HX).
- **Tradeoff:** Gradual cross-fades and dark scenes can be missed or
  over-merged, producing coarser boundaries than shot-boundary neural networks
  (e.g., TransNetV2).

## 3. Reciprocal Rank Fusion (RRF) Over Weighted Score Averaging

OpenCLIP image-text cosine similarities typically live in `[0.15, 0.38]`, while
MiniLM sentence cosine similarities span `[0.20, 0.85]`. Adding raw scores
directly lets whichever model has larger variance dominate.

RRF merges purely by rank:

$$\text{score}(d) = \sum_{m \in \text{modalities}} \frac{1}{k + \text{rank}_m(d)}, \quad k = 60$$

No score normalization or per-dataset weight tuning is required.

## 4. What Failed / Honest Findings From Phase 5 Benchmarks

On our starter 5-film open evaluation set (55m 37s, 30 provisional queries,
minimum temporal IoU 0.3):

| Device | Mode | Recall@1 | Recall@5 | MRR@100 |
| --- | --- | ---: | ---: | ---: |
| CPU | Visual | 30.0% | 50.0% | 0.400 |
| CPU | Speech | 3.3% | 6.7% | 0.052 |
| CPU | Hybrid (RRF) | 3.3% | 20.0% | 0.136 |
| CUDA | Visual | 30.0% | 50.0% | 0.400 |
| CUDA | Speech | 3.3% | 6.7% | 0.050 |
| CUDA | Hybrid (RRF) | 0.0% | 13.3% | 0.102 |

**Why did hybrid RRF score *lower* than visual-only?**
Because the starter 30-query set is heavily visual-centric, and unweighted RRF
gives equal rank weight to noisy/sparse speech hits. When a query describes a
purely visual moment, irrelevant transcript matches at rank 1–5 outrank visual
matches that only appear in one modality!

## 5. What We Would Do Next

1. **Balanced eval set:** Add spoken-dialogue, whiteboard/lecture, and
   combined audiovisual queries with verified human labels.
2. **Query-adaptive fusion / modality gating:** Down-weight speech ranks when
   transcript similarity is low or the video contains little speech.
3. **Persistent warm search daemon:** Keep query latency well under 100 ms by
   avoiding reloading encoders on every CLI call (today CUDA mean query is
   ~3.0 s largely due to model initialization overhead).
4. **OOM inference recovery:** Wire `oom_retry()` directly into CLIP batch
   encoding (tracked in issue #2).
5. **Exact re-encoded clipping option:** Offer optional frame-accurate clipping
   alongside fast keyframe-aligned `-c copy`.

