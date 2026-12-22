"""Automated chapter segmentation from segment embeddings and transcripts."""

import re
from collections import Counter
from collections.abc import Sequence
from typing import Any

import numpy as np

from videosdk.search.searcher import format_timestamp
from videosdk.types import Chapter

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "but",
        "by",
        "can",
        "do",
        "for",
        "from",
        "get",
        "go",
        "going",
        "got",
        "had",
        "has",
        "have",
        "he",
        "her",
        "here",
        "him",
        "his",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "just",
        "like",
        "me",
        "more",
        "my",
        "no",
        "not",
        "now",
        "of",
        "on",
        "one",
        "or",
        "our",
        "out",
        "really",
        "see",
        "she",
        "so",
        "some",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "they",
        "this",
        "to",
        "up",
        "us",
        "very",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "will",
        "with",
        "would",
        "you",
        "your",
    }
)


def _derive_chapter_title(texts: Sequence[str], chapter_number: int) -> str:
    """Build a concise topic label from the top non-stopword terms in a chapter."""
    tokens: list[str] = []
    for text in texts:
        for word in re.findall(r"[A-Za-z0-9]{3,}", text.lower()):
            if word not in _STOPWORDS and not word.isdigit():
                tokens.append(word)
    if not tokens:
        return f"Chapter {chapter_number}"
    top_words = [word.capitalize() for word, _ in Counter(tokens).most_common(3)]
    return " / ".join(top_words)


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 1e-8:
        return 0.0
    return float(np.dot(a, b) / denom)


def generate_chapters(
    segments: Sequence[dict[str, Any]],
    visual_vectors: np.ndarray | None = None,
    min_chapter_duration: float = 60.0,
    similarity_threshold: float = 0.72,
) -> list[Chapter]:
    """Segment ordered video segments into logical chapters with generated titles.

    Boundaries are placed where adjacent visual segment cosine similarity drops
    below `similarity_threshold` once the current chapter has lasted at least
    `min_chapter_duration`. When visual vectors are omitted, segments are grouped
    by `min_chapter_duration`.

    Args:
        segments: Ordered segment dicts containing `start_time`, `end_time`, and
            optional `transcript_text`.
        visual_vectors: Optional 2D array (len(segments), dim) aligned with `segments`.
        min_chapter_duration: Minimum chapter duration in seconds before starting a
            new chapter (except for the final chapter).
        similarity_threshold: Cosine similarity below which a visual shift marks a
            candidate chapter boundary.

    Returns:
        Ordered list of Chapter objects covering all segments.
    """
    if min_chapter_duration <= 0:
        raise ValueError("min_chapter_duration must be positive.")
    if not segments:
        return []
    if visual_vectors is not None and len(visual_vectors) != len(segments):
        raise ValueError("visual_vectors length must match segments length.")

    groups: list[list[dict[str, Any]]] = [[segments[0]]]
    chapter_start = float(segments[0]["start_time"])

    for idx in range(1, len(segments)):
        seg = segments[idx]
        seg_start = float(seg["start_time"])
        elapsed = seg_start - chapter_start

        should_split = False
        if elapsed >= min_chapter_duration:
            if visual_vectors is None:
                should_split = True
            else:
                sim = _cosine_similarity(visual_vectors[idx - 1], visual_vectors[idx])
                should_split = sim < similarity_threshold

        if should_split:
            groups.append([seg])
            chapter_start = seg_start
        else:
            groups[-1].append(seg)

    chapters: list[Chapter] = []
    for num, group in enumerate(groups, start=1):
        start = float(group[0]["start_time"])
        end = float(group[-1]["end_time"])
        title = _derive_chapter_title(
            [str(item.get("transcript_text", "") or "") for item in group],
            chapter_number=num,
        )
        chapters.append(
            Chapter(
                index=num,
                title=title,
                start=start,
                end=end,
                timestamp=format_timestamp(start),
            )
        )
    return chapters

