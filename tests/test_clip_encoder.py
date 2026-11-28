"""Unit tests for OpenCLIP visual and text encoding."""

from collections.abc import Generator
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

from videosdk import VideoIndex
from videosdk.config import Config
from videosdk.models.clip_encoder import CLIPEncoder, embed_segments
from videosdk.video.reader import get_video_metadata


@pytest.fixture
def clip_encoder() -> Generator[CLIPEncoder, None, None]:
    """Fixture providing a CLIPEncoder instance."""
    pytest.importorskip("open_clip")
    encoder = CLIPEncoder(device=torch.device("cpu"))
    encoder.load()
    try:
        yield encoder
    finally:
        encoder.unload()


@pytest.mark.integration
def test_encode_text(clip_encoder: CLIPEncoder) -> None:
    """Test text query encoding produces normalized 1x512 vector."""
    vec = clip_encoder.encode_text("a dog running in the park")
    assert isinstance(vec, np.ndarray)
    assert vec.shape == (1, 512)
    assert vec.dtype == np.float32

    # Vector must be L2 normalized (unit length)
    norm = float(np.linalg.norm(vec[0]))
    assert pytest.approx(norm, rel=1e-3) == 1.0


@pytest.mark.integration
def test_encode_frames(clip_encoder: CLIPEncoder) -> None:
    """Test frame encoding produces normalized Nx512 matrix."""
    f1 = np.full((64, 64, 3), fill_value=50, dtype=np.uint8)
    f2 = np.full((64, 64, 3), fill_value=200, dtype=np.uint8)

    matrix = clip_encoder.encode_frames([f1, f2])
    assert isinstance(matrix, np.ndarray)
    assert matrix.shape == (2, 512)
    assert matrix.dtype == np.float32

    for row in matrix:
        norm = float(np.linalg.norm(row))
        assert pytest.approx(norm, rel=1e-3) == 1.0


def test_encode_frames_empty() -> None:
    """Test encoding empty frame sequence returns (0, 512)."""
    matrix = CLIPEncoder(device=torch.device("cpu")).encode_frames([])
    assert matrix.shape == (0, 512)


@pytest.mark.integration
def test_visual_index_and_search_on_cpu(tmp_path: Path) -> None:
    """Run real CLIP indexing and search on a three-second video."""
    import cv2

    pytest.importorskip("open_clip")
    video_path = tmp_path / "clip_test.mp4"
    width, height, fps = 64, 64, 10.0
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(video_path), fourcc, fps, (width, height))
    try:
        for i in range(30):
            frame = np.full((height, width, 3), fill_value=i * 8, dtype=np.uint8)
            out.write(frame)
    finally:
        out.release()

    index_directory = tmp_path / "index"
    VideoIndex(index_directory, "cpu").add(video_path)
    index = VideoIndex(index_directory, "cpu")
    assert index.list_videos() == [str(video_path)]
    meta = get_video_metadata(video_path)
    results = index.search("a gray screen", mode="both")

    assert results
    assert results[0].video == str(video_path)
    assert results[0].source == "visual"
    assert 0 <= results[0].start < results[0].end <= meta.duration


def test_embed_segments_streams_batches(tmp_path: Path) -> None:
    video_path = tmp_path / "input.mp4"
    video_path.touch()
    encoded_count = 0

    def decode(path: Path, times: list[float]) -> Generator[np.ndarray, None, None]:
        assert path == video_path
        for i in range(len(times)):
            assert i - encoded_count < 2
            yield np.array([i], dtype=np.uint8)

    def encode(batch: list[np.ndarray]) -> np.ndarray:
        nonlocal encoded_count
        encoded_count += len(batch)
        return np.array([[1, 0] if frame[0] < 3 else [0, 1] for frame in batch])

    config = Config(clip_dim=2, frames_per_segment=3, clip_batch_size=2)
    with (
        patch("videosdk.models.clip_encoder.iter_frames_at_times", side_effect=decode),
        patch.object(CLIPEncoder, "load"),
        patch.object(CLIPEncoder, "encode_frames", side_effect=encode),
        patch.object(CLIPEncoder, "unload") as unload,
    ):
        vectors = embed_segments(video_path, [(0, 1), (1, 2)], config)

    np.testing.assert_array_equal(vectors, [[1, 0], [0, 1]])
    unload.assert_called_once()
