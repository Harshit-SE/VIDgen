"""Video reading utilities: metadata extraction, frame seeking, streaming, and audio extraction.

This module provides low-level video access using OpenCV (cv2) and FFmpeg:
- Extracts container metadata (fps, frame count, resolution, duration)
- Seeks to exact timestamps (millisecond precision)
- Streams frames on-demand to maintain minimal memory footprint (under 4 GB constraint)
- Generates SHA-256 hashes for deduplication and caching
- Extracts 16 kHz mono WAV audio tracks for Whisper ASR
"""

import hashlib
import math
import shutil
import subprocess
from collections.abc import Generator, Sequence
from pathlib import Path

import av
import cv2
import numpy as np

from videosdk.errors import FFmpegNotFoundError, InvalidVideoError, VideoNotFoundError
from videosdk.types import VideoMeta


def compute_file_hash(path: str | Path, chunk_size: int = 65536) -> str:
    """Compute the SHA-256 cryptographic hash of a file for deduplication.

    Reads the file in streaming binary chunks (default 64 KB) so very large
    videos never exhaust system RAM.

    Args:
        path: Path to the target video file.
        chunk_size: Byte size read per iteration. Defaults to 64 KB.

    Returns:
        Hexadecimal SHA-256 digest string.

    Raises:
        VideoNotFoundError: If the file does not exist on disk.
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise VideoNotFoundError(str(path))

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    hasher = hashlib.sha256()
    with file_path.open("rb") as f:
        while chunk := f.read(chunk_size):
            hasher.update(chunk)

    return hasher.hexdigest()


def get_video_metadata(path: str | Path) -> VideoMeta:
    """Extract resolution, frame rate, total frame count, and duration from video.

    Opens the video with OpenCV's VideoCapture, queries container properties,
    and calculates duration. Raises structured errors if the file is missing or invalid.

    Args:
        path: Path to the video file.

    Returns:
        VideoMeta dataclass with video details.

    Raises:
        VideoNotFoundError: If the file does not exist.
        InvalidVideoError: If OpenCV cannot open or decode the video header.
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise VideoNotFoundError(str(path))

    cap = cv2.VideoCapture(str(file_path))
    if not cap.isOpened():
        raise InvalidVideoError(str(path), reason="Could not open video stream with OpenCV")

    try:
        # Read container properties
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # Check for unreadable / corrupted streams (e.g., zero fps or zero frames)
        if fps <= 0 or frame_count <= 0 or width <= 0 or height <= 0:
            raise InvalidVideoError(
                str(path),
                reason=f"Invalid stream dimensions or fps (fps={fps}, frames={frame_count})",
            )

        duration = frame_count / fps
        # OpenCV can use the whole container duration for its frame count estimate.
        # Limit sampling to the video stream when audio starts earlier or ends later.
        try:
            with av.open(str(file_path)) as container:
                if container.streams.video:
                    stream = container.streams.video[0]
                    if stream.duration is not None and stream.time_base is not None:
                        video_duration = float(stream.duration * stream.time_base)
                    elif container.duration is not None:
                        video_start = float((stream.start_time or 0) * (stream.time_base or 0))
                        container_start = (container.start_time or 0) / av.time_base
                        video_duration = container.duration / av.time_base - max(
                            0, video_start - container_start
                        )
                    else:
                        video_duration = duration
                    if video_duration > 0:
                        duration = min(duration, video_duration)
        except av.FFmpegError:
            # Preserve metadata from OpenCV when PyAV cannot inspect this container.
            pass

        return VideoMeta(
            path=str(file_path),
            fps=fps,
            frame_count=frame_count,
            width=width,
            height=height,
            duration=duration,
        )
    finally:
        # Always release the OpenCV VideoCapture resource to prevent file descriptor leaks
        cap.release()


def read_frame_at_time(cap: cv2.VideoCapture, time_sec: float) -> np.ndarray:
    """Seek to a specific timestamp in seconds and return the decoded RGB frame.

    Uses millisecond seeking via `cv2.CAP_PROP_POS_MSEC` for precise temporal positioning.
    Converts OpenCV's default BGR color space to RGB because downstream vision models
    (such as CLIP) expect RGB images.

    Args:
        cap: An already opened cv2.VideoCapture instance.
        time_sec: Desired timestamp in seconds (must be non-negative).

    Returns:
        RGB image frame as a NumPy array of shape (height, width, 3) and dtype uint8.

    Raises:
        InvalidVideoError: If seeking or reading the frame at this timestamp fails.
    """
    if not cap.isOpened():
        raise InvalidVideoError("VideoCapture", reason="VideoCapture instance is not opened")

    # Clamp timestamp to at least 0.0 seconds
    target_sec = max(0.0, float(time_sec))

    # cv2.CAP_PROP_POS_MSEC expects milliseconds
    cap.set(cv2.CAP_PROP_POS_MSEC, target_sec * 1000.0)

    ret, frame = cap.read()
    if not ret or frame is None:
        raise InvalidVideoError(
            "VideoCapture",
            reason=f"Failed to read frame at timestamp {target_sec:.2f}s",
        )

    # Convert OpenCV default BGR to standard RGB for CLIP / PIL compatibility
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def iter_frames_at_times(
    path: str | Path,
    times: Sequence[float],
) -> Generator[np.ndarray, None, None]:
    """Generator that yields RGB frames at specified timestamps.

    Opens the video stream once and decodes sequentially between nearby timestamps.
    Uses presentation timestamps to handle variable frame rates and time offsets.
    Callers can process each frame as it arrives to limit memory usage.

    Args:
        path: Path to the video file.
        times: A sequence of timestamps (in seconds) to extract frames for.

    Yields:
        RGB NumPy array for each requested timestamp.

    Raises:
        VideoNotFoundError: If the video file is not found.
        InvalidVideoError: If the video cannot be opened or the frames cannot be decoded.
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise VideoNotFoundError(str(path))

    try:
        with av.open(str(file_path)) as container:
            if not container.streams.video:
                raise InvalidVideoError(str(path), reason="Missing video stream")
            stream = container.streams.video[0]
            stream.thread_type = "AUTO"
            if stream.time_base is None:
                raise InvalidVideoError(str(path), reason="Missing video time base")
            base = float(stream.time_base)
            origin = stream.start_time or 0
            fps = float(stream.average_rate or stream.base_rate or 25)
            # A container can end slightly after its last video frame.
            end_tolerance = max(0.25, 2 / fps)
            frames = iter(container.decode(stream))
            previous = current = None
            previous_time = current_time = 0.0

            for t in times:
                if not math.isfinite(t):
                    raise ValueError("Frame timestamps must be finite")
                target = max(0.0, float(t))
                if target < previous_time or target > current_time + 4:
                    container.seek(origin + int(target / base), stream=stream)
                    frames = iter(container.decode(stream))
                    previous = current = None
                    previous_time = current_time = 0.0
                while current is None or current_time < target:
                    frame = next(frames, None)
                    if frame is None:
                        break
                    if frame.pts is None:
                        continue
                    previous, previous_time = current, current_time
                    current, current_time = frame, (frame.pts - origin) * base

                if current is None or current_time < target - end_tolerance:
                    raise InvalidVideoError(str(path), f"Failed to decode frame at {target:.2f}s")
                if previous is not None and abs(previous_time - target) < abs(
                    current_time - target
                ):
                    current_frame = previous
                else:
                    current_frame = current
                yield np.asarray(current_frame.to_ndarray(format="rgb24"))
    except av.FFmpegError as error:
        raise InvalidVideoError(str(path), str(error)) from error


def extract_audio(
    video_path: str | Path,
    output_path: str | Path,
    sample_rate: int = 16000,
) -> str:
    """Extract the audio track from a video file as a 16 kHz mono WAV file using FFmpeg.

    Args:
        video_path: Path to the source video file.
        output_path: Destination path for the WAV audio file.
        sample_rate: Audio sampling frequency in Hz (default: 16000 for Whisper).

    Returns:
        The output path string.

    Raises:
        VideoNotFoundError: If the source video file does not exist.
        FFmpegNotFoundError: If FFmpeg binary is not found on the system PATH.
        RuntimeError: If FFmpeg fails or exits with an error status.
    """
    src = Path(video_path)
    if not src.is_file():
        raise VideoNotFoundError(str(video_path))

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise FFmpegNotFoundError()

    dst = Path(output_path)
    if dst.exists() and dst.samefile(src):
        raise ValueError("Audio output must differ from the source video")
    dst.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        ffmpeg_bin,
        "-y",  # Overwrite existing destination file
        "-i",
        str(src.resolve()),
        "-vn",  # Disable video stream
        "-acodec",
        "pcm_s16le",  # Standard 16-bit PCM WAV
        "-ar",
        str(sample_rate),  # Sampling rate (16 kHz)
        "-ac",
        "1",  # Mono audio
        str(dst.resolve()),
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"FFmpeg audio extraction failed: {result.stderr}")

    return str(dst)
