"""Video clipping and automated supercut reel assembly using FFmpeg."""

import math
import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory

from videosdk.errors import FFmpegNotFoundError, VideoNotFoundError
from videosdk.types import SearchResult


def cut_clip(video_path: str, start: float, end: float, output_path: str) -> str:
    """Cut a clip from a video using FFmpeg stream copy.

    Args:
        video_path: Path to the source video.
        start: Start timestamp in seconds.
        end: End timestamp in seconds.
        output_path: Path where the clipped video will be saved.

    Returns:
        The output path string.
    """
    source = Path(video_path)
    if not source.is_file():
        raise VideoNotFoundError(video_path)
    if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end):
        raise ValueError("Clip timestamps must be finite and satisfy 0 <= start < end")

    destination = Path(output_path)
    if destination.exists() and destination.samefile(source):
        raise ValueError("Clip output must differ from the source video")

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise FFmpegNotFoundError()

    destination.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_bin,
        "-y",
        "-ss",
        str(start),
        "-i",
        str(source.resolve()),
        "-t",
        str(end - start),
        "-c",
        "copy",
        str(destination.resolve()),
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"FFmpeg clipping failed: {result.stderr}")

    return output_path


def merge_intervals(
    intervals: Sequence[tuple[float, float]],
    padding: float = 0.0,
    merge_threshold: float = 2.0,
) -> list[tuple[float, float]]:
    """Pad, sort, and merge overlapping or nearby (start, end) intervals.

    Args:
        intervals: Sequence of (start_sec, end_sec) intervals.
        padding: Lead-in/lead-out padding in seconds (start clamped to >= 0.0).
        merge_threshold: Maximum gap in seconds to merge adjacent intervals.

    Returns:
        Sorted list of merged non-overlapping (start, end) tuples.
    """
    if padding < 0 or merge_threshold < 0:
        raise ValueError("padding and merge_threshold must be non-negative")
    valid: list[tuple[float, float]] = []
    for start, end in intervals:
        if not (math.isfinite(start) and math.isfinite(end) and start < end):
            continue
        padded_start = max(0.0, start - padding)
        padded_end = end + padding
        valid.append((padded_start, padded_end))
    if not valid:
        return []

    valid.sort(key=lambda pair: (pair[0], pair[1]))
    merged: list[tuple[float, float]] = [valid[0]]
    for start, end in valid[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end + merge_threshold:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def select_budgeted_clips(
    results: Sequence[SearchResult],
    max_duration: float = 60.0,
    clip_padding: float = 0.5,
    merge_threshold: float = 2.0,
) -> list[tuple[str, float, float]]:
    """Select highest-scoring clips within a duration budget and merge adjacent ranges.

    Results are greedily picked in descending score order until `max_duration` is
    reached (always keeping the top result trimmed to `max_duration` if it alone
    exceeds the cap). Selected ranges are then merged per video and returned in
    chronological order per video.
    """
    if max_duration <= 0:
        raise ValueError("max_duration must be positive")
    if not results:
        return []

    ranked = sorted(results, key=lambda r: r.score, reverse=True)
    chosen_by_video: dict[str, list[tuple[float, float]]] = {}
    used = 0.0

    for item in ranked:
        if not (
            math.isfinite(item.start)
            and math.isfinite(item.end)
            and 0 <= item.start < item.end
        ):
            continue
        start = max(0.0, item.start - clip_padding)
        end = item.end + clip_padding
        duration = end - start

        if used == 0.0 and duration > max_duration:
            chosen_by_video.setdefault(item.video, []).append((start, start + max_duration))
            used = max_duration
            break

        if used + duration > max_duration:
            continue

        chosen_by_video.setdefault(item.video, []).append((start, end))
        used += duration

    clips: list[tuple[str, float, float]] = []
    for video, intervals in chosen_by_video.items():
        for start, end in merge_intervals(intervals, padding=0.0, merge_threshold=merge_threshold):
            clips.append((video, start, end))
    return clips


def _escape_concat_path(path: Path) -> str:
    """Escape a file path for FFmpeg's concat demuxer manifest."""
    return str(path.resolve()).replace("\\", "/").replace("'", "'\\''")


def create_supercut_from_results(
    results: Sequence[SearchResult],
    output_path: str | Path,
    max_duration: float = 60.0,
    clip_padding: float = 0.5,
    merge_threshold: float = 2.0,
    transition: str | None = "cut",
    crossfade_duration: float = 0.5,
) -> str:
    """Compile search results into a single stitched highlight reel MP4.

    Args:
        results: Ranked SearchResult items to compile.
        output_path: Destination video path.
        max_duration: Maximum total duration in seconds.
        clip_padding: Seconds of lead-in and lead-out padding around each match.
        merge_threshold: Merge adjacent clips from the same video within this gap (s).
        transition: None / "cut" for fast concat stream copy, or "crossfade" for xfade.
        crossfade_duration: Crossfade length in seconds when transition="crossfade".

    Returns:
        Resolved output path string.
    """
    mode = "cut" if transition is None else transition.lower().strip()
    if mode not in ("cut", "crossfade"):
        raise ValueError("transition must be None, 'cut', or 'crossfade'")
    if mode == "crossfade" and crossfade_duration <= 0:
        raise ValueError("crossfade_duration must be positive")

    clips = select_budgeted_clips(
        results,
        max_duration=max_duration,
        clip_padding=clip_padding,
        merge_threshold=merge_threshold,
    )
    if not clips:
        raise ValueError("No valid search results available to build a supercut.")

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise FFmpegNotFoundError()

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(prefix="videosdk-supercut-") as scratch:
        scratch_dir = Path(scratch)
        part_paths: list[Path] = []
        durations: list[float] = []

        for idx, (video_path, start, end) in enumerate(clips):
            part = scratch_dir / f"clip_{idx:03d}.mp4"
            cut_clip(video_path, start, end, str(part))
            part_paths.append(part)
            durations.append(end - start)

        if len(part_paths) == 1:
            shutil.copy2(part_paths[0], destination)
            return str(destination.resolve())

        if mode == "cut":
            manifest = scratch_dir / "concat.txt"
            lines = [f"file '{_escape_concat_path(part)}'" for part in part_paths]
            manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
            cmd = [
                ffmpeg_bin,
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(manifest),
                "-c",
                "copy",
                str(destination.resolve()),
            ]
        else:
            inputs: list[str] = []
            for part in part_paths:
                inputs.extend(["-i", str(part.resolve())])

            filter_parts: list[str] = []
            prev_v = "0:v"
            offset = durations[0]
            for i in range(1, len(part_paths)):
                fade = min(
                    crossfade_duration,
                    max(0.05, min(durations[i - 1] / 2, durations[i] / 2)),
                )
                out_v = f"v{i}"
                offset = max(0.0, offset - fade)
                filter_parts.append(
                    f"[{prev_v}][{i}:v]xfade=transition=fade:duration={fade:.3f}"
                    f":offset={offset:.3f}[{out_v}]"
                )
                prev_v = out_v
                offset += durations[i]

            cmd = [
                ffmpeg_bin,
                "-y",
                *inputs,
                "-filter_complex",
                ";".join(filter_parts),
                "-map",
                f"[{prev_v}]",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                str(destination.resolve()),
            ]

        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"FFmpeg supercut assembly failed: {proc.stderr}")

    return str(destination.resolve())
