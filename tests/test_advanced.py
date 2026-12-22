"""Unit tests for Phase 4.5 advanced multimodal intelligence and creator tools."""

import csv
import json
import threading
import urllib.request
from pathlib import Path
from unittest.mock import MagicMock, patch
from xml.etree import ElementTree as ET

import numpy as np
import pytest
import torch
from PIL import Image
from typer.testing import CliRunner

from videosdk import VideoIndex
from videosdk.analytics import generate_chapters, generate_heatmap
from videosdk.cli import app
from videosdk.config import Config
from videosdk.errors import VideoSDKError
from videosdk.export import export_results
from videosdk.models.audio_event import AudioEventEncoder, slice_audio_windows
from videosdk.models.clip_encoder import CLIPEncoder
from videosdk.store.metadata import MetadataStore
from videosdk.store.vectors import VectorStore
from videosdk.types import SearchResult
from videosdk.ui import create_ui_server
from videosdk.video.clipper import merge_intervals, select_budgeted_clips


def _sample_results() -> list[SearchResult]:
    return [
        SearchResult(
            video="demo.mp4",
            start=83.456,
            end=88.789,
            timestamp="01:23",
            score=0.9123,
            text="Explosion lights up the skyline.",
            source="both",
        ),
        SearchResult(
            video="demo.mp4",
            start=12.0,
            end=17.5,
            timestamp="00:12",
            score=0.6543,
            text="Opening scene.",
            source="visual",
        ),
    ]


def test_reverse_visual_search_image_and_blend(tmp_path: Path) -> None:
    cfg = Config(clip_dim=4)
    encoder = CLIPEncoder(config=cfg, device=torch.device("cpu"))
    encoder.model = MagicMock()
    encoder.preprocess = MagicMock(side_effect=lambda img: torch.zeros(1))
    encoder.tokenizer = MagicMock(side_effect=lambda texts: torch.zeros(len(texts), 1))
    encoder.model.encode_image.return_value = torch.tensor([[3.0, 4.0, 0.0, 0.0]])
    encoder.model.encode_text.return_value = torch.tensor([[0.0, 0.0, 1.0, 0.0]])

    # PIL Image input
    pil_img = Image.fromarray(np.zeros((16, 16, 3), dtype=np.uint8))
    vec = encoder.encode_query(image=pil_img)
    assert vec.shape == (1, 4)
    assert np.isclose(np.linalg.norm(vec), 1.0, atol=1e-5)
    assert np.allclose(vec, [[0.6, 0.8, 0.0, 0.0]], atol=1e-5)

    # File path input
    img_path = tmp_path / "ref.png"
    pil_img.save(img_path)
    vec_from_path = encoder.encode_query(image=img_path)
    assert np.allclose(vec_from_path, vec, atol=1e-5)

    # Blended text + image
    blended = encoder.encode_query(query="mountain road", image=pil_img, image_weight=0.5)
    assert blended.shape == (1, 4)
    assert np.isclose(np.linalg.norm(blended), 1.0, atol=1e-5)
    assert blended[0, 2] > 0.0

    # Validation errors
    with pytest.raises(ValueError, match="Provide at least one"):
        encoder.encode_query()
    with pytest.raises(ValueError, match="image_weight"):
        encoder.encode_query(query="car", image=pil_img, image_weight=1.5)


def test_supercut_interval_merging_and_duration_cap() -> None:
    merged = merge_intervals(
        [(0.0, 5.0), (4.0, 10.0), (15.0, 20.0)], padding=0.0, merge_threshold=0.0
    )
    assert merged == [(0.0, 10.0), (15.0, 20.0)]

    nearby = merge_intervals([(1.0, 4.0), (5.5, 8.0)], padding=0.0, merge_threshold=2.0)
    assert nearby == [(1.0, 8.0)]

    results = [
        SearchResult("a.mp4", 0.0, 8.0, "00:00", 0.9, "", "visual"),
        SearchResult("a.mp4", 8.5, 16.0, "00:08", 0.8, "", "visual"),
        SearchResult("a.mp4", 20.0, 30.0, "00:20", 0.7, "", "visual"),
    ]
    selected = select_budgeted_clips(
        results,
        max_duration=18.0,
        clip_padding=0.0,
        merge_threshold=1.0,
    )
    total = sum(end - start for _, start, end in selected)
    assert total <= 18.0
    # First two adjacent results merged into a single clip
    assert selected == [("a.mp4", 0.0, 16.0)]

    # Single clip exceeding max_duration is trimmed to max_duration
    trimmed = select_budgeted_clips(
        [SearchResult("a.mp4", 10.0, 40.0, "00:10", 0.9, "", "visual")],
        max_duration=5.0,
        clip_padding=0.0,
    )
    assert trimmed == [("a.mp4", 10.0, 15.0)]


def test_export_all_formats(tmp_path: Path) -> None:
    results = _sample_results()

    srt_path = tmp_path / "out.srt"
    export_results(results, format="srt", output_path=srt_path)
    srt_text = srt_path.read_text(encoding="utf-8")
    assert "00:01:23,456 --> 00:01:28,789" in srt_text
    assert "Explosion lights up the skyline." in srt_text

    vtt_path = tmp_path / "out.vtt"
    export_results(results, format="vtt", output_path=vtt_path)
    vtt_text = vtt_path.read_text(encoding="utf-8")
    assert vtt_text.startswith("WEBVTT")
    assert "00:01:23.456 --> 00:01:28.789" in vtt_text

    edl_path = tmp_path / "out.edl"
    export_results(results, format="edl", output_path=edl_path, fps=30.0)
    edl_text = edl_path.read_text(encoding="utf-8")
    assert "TITLE: VIDEOSDK RESULTS" in edl_text
    assert "FCM: NON-DROP FRAME" in edl_text
    assert "001  AX       V     C" in edl_text
    assert "* FROM CLIP NAME: demo.mp4" in edl_text

    xml_path = tmp_path / "out.fcpxml"
    export_results(results, format="fcpxml", output_path=xml_path, fps=30.0)
    root = ET.fromstring(xml_path.read_text(encoding="utf-8"))
    assert root.tag == "fcpxml"
    assert len(root.findall(".//marker")) == 2

    csv_path = tmp_path / "out.csv"
    export_results(results, format="csv", output_path=csv_path)
    with csv_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    assert rows[0]["source"] == "both"

    json_path = tmp_path / "out.json"
    export_results(results, format="json", output_path=json_path)
    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert len(loaded) == 2
    assert loaded[0]["rank"] == 1

    with pytest.raises(ValueError, match="Unsupported export format"):
        export_results(results, format="avi", output_path=tmp_path / "bad.avi")


def test_chapters_and_heatmap_generation() -> None:
    segments = [
        {
            "start_time": 0.0,
            "end_time": 35.0,
            "transcript_text": "Neural networks training intro",
        },
        {
            "start_time": 35.0,
            "end_time": 70.0,
            "transcript_text": "Neural networks gradient descent",
        },
        {
            "start_time": 70.0,
            "end_time": 110.0,
            "transcript_text": "Database indexing SQLite FAISS",
        },
        {
            "start_time": 110.0,
            "end_time": 150.0,
            "transcript_text": "SQLite storage FAISS vectors",
        },
    ]
    vectors = np.array(
        [
            [1.0, 0.0],
            [0.98, 0.1],
            [0.0, 1.0],
            [0.05, 0.99],
        ],
        dtype=np.float32,
    )
    chapters = generate_chapters(
        segments,
        visual_vectors=vectors,
        min_chapter_duration=60.0,
        similarity_threshold=0.7,
    )
    assert len(chapters) == 2
    assert chapters[0].start == 0.0
    assert chapters[0].end == 70.0
    assert chapters[0].timestamp == "00:00"
    assert "Neural" in chapters[0].title
    assert chapters[1].start == 70.0
    assert chapters[1].duration == pytest.approx(80.0)

    heatmap = generate_heatmap(
        duration=10.0,
        segments=[
            {"start_time": 0.0, "end_time": 5.0},
            {"start_time": 5.0, "end_time": 10.0},
        ],
        scores=[0.2, 0.8],
        step_seconds=2.5,
    )
    assert [p["time"] for p in heatmap] == [0.0, 2.5, 5.0, 7.5, 10.0]
    assert heatmap[0]["score"] == 0.0
    assert heatmap[-1]["score"] == 1.0


def test_audio_event_windows_and_optional_dependency_error() -> None:
    waveform = np.zeros(16000 * 10, dtype=np.float32)
    windows = slice_audio_windows(waveform, 16000, window_seconds=5.0, stride_seconds=2.5)
    assert [(s, e) for s, e, _ in windows] == [(0.0, 5.0), (2.5, 7.5), (5.0, 10.0)]

    encoder = AudioEventEncoder(device="cpu")
    with (
        patch.dict("sys.modules", {"transformers": None}),
        pytest.raises(VideoSDKError, match="pip install transformers"),
    ):
        encoder.load()


def test_cli_export_and_ui_server_endpoints(tmp_path: Path) -> None:
    root = tmp_path / "index"
    cfg = Config()
    index = VideoIndex(root, "cpu", config=cfg)

    # Seed one synthetic segment directly via active index files
    unit = np.zeros((1, cfg.clip_dim), dtype=np.float32)
    unit[0, 0] = 1.0
    active = index._active()
    visual = VectorStore(active / "visual.faiss", cfg.clip_dim)
    visual.load()
    v_id = visual.add(unit)
    visual.save()
    video_file = tmp_path / "sample.mp4"
    with MetadataStore(active / "meta.sqlite") as db:
        video_id = db.add_video(str(video_file), "abc", 10.0, 30.0, 64, 64)
        db.add_segments(
            video_id,
            [
                {
                    "start_time": 0.0,
                    "end_time": 10.0,
                    "transcript_text": "hello world demo",
                    "visual_index_id": v_id,
                    "text_index_id": -1,
                }
            ],
        )

    chapters = index.generate_chapters(video_file, min_chapter_duration=5.0)
    assert len(chapters) == 1
    assert "Hello" in chapters[0].title

    with (
        patch.object(CLIPEncoder, "load"),
        patch.object(CLIPEncoder, "encode_text", return_value=unit),
    ):
        heatmap = index.generate_heatmap(video_file, "hello", step_seconds=5.0)
    assert [p["time"] for p in heatmap] == [0.0, 5.0, 10.0]

    runner = CliRunner()
    out_srt = tmp_path / "cli_out.srt"
    with (
        patch.object(CLIPEncoder, "load"),
        patch.object(CLIPEncoder, "encode_text", return_value=unit),
    ):
        res = runner.invoke(
            app,
            [
                "export",
                str(root),
                "hello",
                "--mode",
                "visual",
                "--format",
                "srt",
                "--output",
                str(out_srt),
            ],
        )
    assert res.exit_code == 0, res.output
    assert out_srt.is_file()
    assert "hello world demo" in out_srt.read_text(encoding="utf-8")

    # Smoke-test embedded Web UI endpoints on an ephemeral port (bypass env proxy for loopback)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    server = create_ui_server(index, host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        html = opener.open(f"http://127.0.0.1:{port}/").read().decode("utf-8")
        assert "VideoSDK" in html
        info = json.loads(opener.open(f"http://127.0.0.1:{port}/api/info").read())
        assert info["video_count"] == 1
        assert info["segment_count"] == 1

        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/search",
            data=json.dumps({"query": "hello", "mode": "visual", "top_k": 5}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with (
            patch.object(CLIPEncoder, "load"),
            patch.object(CLIPEncoder, "encode_text", return_value=unit),
        ):
            search_resp = json.loads(opener.open(req).read())
        assert len(search_resp["results"]) == 1
        assert search_resp["results"][0]["text"] == "hello world demo"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
