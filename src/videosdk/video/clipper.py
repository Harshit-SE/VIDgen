"""Video clipping utility using FFmpeg."""

import math
import shutil
import subprocess
from pathlib import Path

from videosdk.errors import FFmpegNotFoundError, VideoNotFoundError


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
