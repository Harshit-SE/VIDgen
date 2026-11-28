"""Regression tests for persistence and updates through the public API."""

import json
import shutil
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pytest
from typer.testing import CliRunner

from videosdk import VideoIndex
from videosdk.cli import app
from videosdk.config import Config
from videosdk.errors import IndexVersionError, VideoNotFoundError, VideoSDKError
from videosdk.models.clip_encoder import CLIPEncoder
from videosdk.store.vectors import VectorStore


def tiny_video(path: Path, shade: int) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 64))
    assert writer.isOpened()
    try:
        for _ in range(30):
            writer.write(np.full((64, 64, 3), shade, dtype=np.uint8))
    finally:
        writer.release()
    return path


def test_index_lifecycle_and_failed_update(tmp_path: Path) -> None:
    first = tiny_video(tmp_path / "first.mp4", 30)
    second = tiny_video(tmp_path / "second.mp4", 200)
    duplicate = tmp_path / "duplicate.mp4"
    shutil.copy2(first, duplicate)
    root = tmp_path / "index"
    cfg = Config(clip_dim=2)
    index = VideoIndex(root, "cpu", config=cfg)
    save = VectorStore.save

    def fail_text_save(store: VectorStore) -> None:
        if store.path.name == "text.faiss":
            raise OSError("simulated interrupted update")
        save(store)

    with patch("videosdk.index.embed_segments") as embed:
        embed.return_value = np.array([[1.0, 0.0]], dtype=np.float32)
        index.add(first)
        index.add(duplicate)
        assert embed.call_count == 1

        embed.return_value = np.array([[0.0, 1.0]], dtype=np.float32)
        with (
            patch.object(VectorStore, "save", fail_text_save),
            pytest.raises(OSError, match="interrupted update"),
        ):
            index.add(second)
        assert VideoIndex(root, "cpu", config=cfg).list_videos() == [str(first)]
        index.add(second)

    index.remove(first)
    assert len(list(root.glob("data-*"))) == 1
    reopened = VideoIndex(root, "cpu", config=cfg)
    assert reopened.list_videos() == [str(second)]
    assert reopened.search("speech", mode="speech") == []
    with (
        patch.object(CLIPEncoder, "load"),
        patch.object(CLIPEncoder, "encode_text", return_value=np.array([[0.0, 1.0]])),
    ):
        result = reopened.search("second", mode="both")
    assert len(result) == 1
    assert result[0].video == str(second)
    assert result[0].source == "visual"
    assert result[0].score > 0


def test_index_version_configuration_and_cli(tmp_path: Path) -> None:
    root = tmp_path / "index"
    index = VideoIndex(root, "cpu")
    with pytest.raises(VideoNotFoundError):
        index.add(tmp_path / "missing.mp4")
    with pytest.raises(VideoSDKError, match="configuration"):
        VideoIndex(root, "cpu", config=Config(clip_dim=2))

    runner = CliRunner()
    for args in (["list", str(root)], ["search", str(root), "a scene"], ["doctor"]):
        result = runner.invoke(app, args)
        assert result.exit_code == 0, result.output
    missing = runner.invoke(app, ["add", str(root), str(tmp_path / "missing.mp4")])
    assert missing.exit_code == 1
    assert "Video file not found" in missing.output

    manifest = root / "index.json"
    data = json.loads(manifest.read_text())
    data["schema_version"] += 1
    manifest.write_text(json.dumps(data))
    with pytest.raises(IndexVersionError):
        VideoIndex(root, "cpu")
