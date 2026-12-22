"""Dense timeline relevance heatmap computation for scrub-bar visualization."""

from collections.abc import Sequence
from typing import Any

import numpy as np


def generate_heatmap(
    duration: float,
    segments: Sequence[dict[str, Any]],
    scores: Sequence[float] | np.ndarray,
    step_seconds: float = 2.0,
    *,
    normalize: bool = True,
) -> list[dict[str, float]]:
    """Sample a continuous relevance curve across a video timeline.

    Args:
        duration: Total video duration in seconds.
        segments: Sequence of segment dicts with `start_time` and `end_time`.
        scores: Similarity score per segment aligned with `segments`.
        step_seconds: Sampling interval across the timeline in seconds.
        normalize: If True, min-max normalize scores into [0.0, 1.0].

    Returns:
        List of dicts: [{"time": 0.0, "score": 0.12}, ...].
    """
    if step_seconds <= 0:
        raise ValueError("step_seconds must be positive.")
    if duration < 0:
        raise ValueError("duration must be non-negative.")
    if len(segments) != len(scores):
        raise ValueError("scores length must match segments length.")
    if duration == 0 or not segments:
        return []

    raw_scores = np.asarray(scores, dtype=np.float32)
    if normalize and raw_scores.size > 0:
        s_min = float(np.min(raw_scores))
        s_max = float(np.max(raw_scores))
        if s_max - s_min > 1e-6:
            scaled = (raw_scores - s_min) / (s_max - s_min)
        else:
            scaled = np.clip(raw_scores, 0.0, 1.0)
    else:
        scaled = raw_scores

    ranges = [
        (float(seg["start_time"]), float(seg["end_time"]), float(scaled[i]))
        for i, seg in enumerate(segments)
    ]

    points: list[dict[str, float]] = []
    t = 0.0
    while t <= duration + 1e-9:
        sample_time = min(t, duration)
        value = 0.0
        for start, end, score in ranges:
            if start <= sample_time <= end:
                value = score
                break
        points.append({"time": round(sample_time, 3), "score": round(float(value), 4)})
        if sample_time >= duration:
            break
        t += step_seconds
    return points

