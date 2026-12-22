"""Export VideoSDK SearchResult objects to SRT, VTT, EDL, FCPXML, CSV, and JSON."""

import csv
import json
from collections.abc import Sequence
from pathlib import Path
from xml.etree import ElementTree as ET

from videosdk.types import SearchResult

SUPPORTED_FORMATS = ("srt", "vtt", "edl", "fcpxml", "csv", "json")


def _format_subtitle_time(seconds: float, separator: str) -> str:
    """Format seconds as HH:MM:SS{separator}mmm for SRT/VTT subtitles."""
    total_ms = max(0, round(seconds * 1000))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}{separator}{ms:03d}"


def _format_smpte(seconds: float, fps: float = 30.0) -> str:
    """Format seconds as non-drop SMPTE timecode HH:MM:SS:FF."""
    frame_rate = max(1, round(fps))
    total_frames = max(0, round(seconds * frame_rate))
    hours, rem = divmod(total_frames, frame_rate * 3600)
    minutes, rem = divmod(rem, frame_rate * 60)
    secs, frames = divmod(rem, frame_rate)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}:{frames:02d}"


def _result_caption(result: SearchResult) -> str:
    """Build a concise human-readable label combining source, score, and transcript."""
    header = f"[{result.source} | score={result.score:.4f}]"
    text = result.text.strip()
    return f"{header} {text}" if text else header


def _render_srt(results: Sequence[SearchResult]) -> str:
    blocks: list[str] = []
    for idx, item in enumerate(results, start=1):
        start_ts = _format_subtitle_time(item.start, ",")
        end_ts = _format_subtitle_time(item.end, ",")
        blocks.append(f"{idx}\n{start_ts} --> {end_ts}\n{_result_caption(item)}")
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def _render_vtt(results: Sequence[SearchResult]) -> str:
    blocks = ["WEBVTT"]
    for idx, item in enumerate(results, start=1):
        start_ts = _format_subtitle_time(item.start, ".")
        end_ts = _format_subtitle_time(item.end, ".")
        blocks.append(f"{idx}\n{start_ts} --> {end_ts}\n{_result_caption(item)}")
    return "\n\n".join(blocks) + "\n"


def _render_edl(results: Sequence[SearchResult], title: str, fps: float) -> str:
    """Render a CMX 3600 Edit Decision List importable by Resolve and Premiere."""
    lines = [f"TITLE: {title.upper()}", "FCM: NON-DROP FRAME", ""]
    record_cursor = 0.0
    for idx, item in enumerate(results, start=1):
        duration = max(0.0, item.end - item.start)
        src_in = _format_smpte(item.start, fps)
        src_out = _format_smpte(item.end, fps)
        rec_in = _format_smpte(record_cursor, fps)
        rec_out = _format_smpte(record_cursor + duration, fps)
        record_cursor += duration
        clip_name = Path(item.video).name
        lines.append(f"{idx:03d}  AX       V     C        {src_in} {src_out} {rec_in} {rec_out}")
        lines.append(f"* FROM CLIP NAME: {clip_name}")
        lines.append(f"* COMMENT: {_result_caption(item)}")
    return "\n".join(lines) + "\n"


def _render_fcpxml(results: Sequence[SearchResult], title: str, fps: float) -> str:
    """Render a minimal Final Cut Pro XML v1.10 document with sequence markers."""
    frame_rate = max(1, round(fps))
    total_duration = max((item.end for item in results), default=0.0)
    total_frames = max(1, round(total_duration * frame_rate))

    root = ET.Element("fcpxml", version="1.10")
    resources = ET.SubElement(root, "resources")
    ET.SubElement(
        resources,
        "format",
        id="r1",
        name=f"FFVideoFormat{frame_rate}p",
        frameDuration=f"1/{frame_rate}s",
    )

    library = ET.SubElement(root, "library")
    event = ET.SubElement(library, "event", name=title)
    project = ET.SubElement(event, "project", name=title)
    sequence = ET.SubElement(
        project,
        "sequence",
        format="r1",
        duration=f"{total_frames}/{frame_rate}s",
        tcStart="0s",
    )
    spine = ET.SubElement(sequence, "spine")
    gap = ET.SubElement(
        spine,
        "gap",
        name=title,
        offset="0s",
        duration=f"{total_frames}/{frame_rate}s",
    )
    for item in results:
        start_frames = max(0, round(item.start * frame_rate))
        dur_frames = max(1, round((item.end - item.start) * frame_rate))
        ET.SubElement(
            gap,
            "marker",
            start=f"{start_frames}/{frame_rate}s",
            duration=f"{dur_frames}/{frame_rate}s",
            value=f"{Path(item.video).name} ({item.timestamp})",
            note=_result_caption(item),
        )

    ET.indent(root, space="  ")
    xml_body = ET.tostring(root, encoding="unicode")
    return f'<?xml version="1.0" encoding="UTF-8"?>\n{xml_body}\n'


def _render_json(results: Sequence[SearchResult]) -> str:
    payload = [
        {
            "rank": idx,
            "video": item.video,
            "start": item.start,
            "end": item.end,
            "timestamp": item.timestamp,
            "score": item.score,
            "source": item.source,
            "text": item.text,
        }
        for idx, item in enumerate(results, start=1)
    ]
    return json.dumps(payload, indent=2) + "\n"


def export_results(
    results: Sequence[SearchResult],
    format: str,
    output_path: str | Path,
    *,
    fps: float = 30.0,
    title: str = "VideoSDK Results",
) -> str:
    """Export ranked search results to a subtitle, NLE marker, or tabular format.

    Args:
        results: Sequence of SearchResult objects.
        format: One of 'srt', 'vtt', 'edl', 'fcpxml', 'csv', or 'json'.
        output_path: Destination file path.
        fps: Frame rate used for SMPTE/FCPXML timecode conversion.
        title: Sequence or event title for EDL/FCPXML exports.

    Returns:
        Resolved destination path string.

    Raises:
        ValueError: If an unsupported format or invalid fps is provided.
    """
    fmt = format.lower().strip().lstrip(".")
    if fmt not in SUPPORTED_FORMATS:
        allowed = ", ".join(SUPPORTED_FORMATS)
        raise ValueError(f"Unsupported export format '{format}'. Supported: {allowed}.")
    if fps <= 0:
        raise ValueError("fps must be positive.")

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    if fmt == "csv":
        with destination.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                ["rank", "video", "start", "end", "timestamp", "score", "source", "text"]
            )
            for idx, item in enumerate(results, start=1):
                writer.writerow(
                    [
                        idx,
                        item.video,
                        f"{item.start:.3f}",
                        f"{item.end:.3f}",
                        item.timestamp,
                        f"{item.score:.5f}",
                        item.source,
                        item.text,
                    ]
                )
        return str(destination.resolve())

    if fmt == "srt":
        content = _render_srt(results)
    elif fmt == "vtt":
        content = _render_vtt(results)
    elif fmt == "edl":
        content = _render_edl(results, title=title, fps=fps)
    elif fmt == "fcpxml":
        content = _render_fcpxml(results, title=title, fps=fps)
    else:
        content = _render_json(results)

    destination.write_text(content, encoding="utf-8")
    return str(destination.resolve())
