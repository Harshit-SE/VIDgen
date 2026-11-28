"""Typer entry point for the VideoSDK command-line interface."""

import shutil
import sqlite3
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import torch
import typer
from huggingface_hub import try_to_load_from_cache
from rich.console import Console
from rich.table import Table

from videosdk import VideoIndex
from videosdk.errors import VideoSDKError
from videosdk.models.memory import get_gpu_memory

app = typer.Typer(name="videosdk", help="Search inside videos.", no_args_is_help=True)
console = Console(highlight=False, markup=False)


@contextmanager
def _error_output() -> Iterator[None]:
    try:
        yield
    except (VideoSDKError, OSError, RuntimeError, ValueError, sqlite3.Error) as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(1) from error


def _existing(index_path: Path, device: str = "auto") -> VideoIndex:
    if not (index_path / "index.json").is_file():
        raise VideoSDKError(f"Index not found at {index_path}. Run videosdk add first.")
    return VideoIndex(index_path, device)


@app.command()
def add(index_path: Path, video_path: Path, device: str = "auto") -> None:
    """Add a video to an index."""
    with _error_output():
        VideoIndex(index_path, device, progress=True).add(video_path)
        typer.echo(f"Indexed or already present: {video_path}")


@app.command()
def search(
    index_path: Path, query: str, top_k: int = 5, mode: str = "both", device: str = "auto"
) -> None:
    """Search indexed videos for a visual or spoken moment."""
    with _error_output():
        results = _existing(index_path, device).search(query, top_k, mode)
        if not results:
            typer.echo("No matches found.")
            return
        table = Table("Video", "Timestamp", "Source", "Score", "Transcript")
        for result in results:
            table.add_row(
                result.video, result.timestamp, result.source, f"{result.score:.5f}", result.text
            )
        console.print(table)


@app.command("list")
def list_videos(index_path: Path) -> None:
    """List the paths of indexed videos."""
    with _error_output():
        for path in _existing(index_path, "cpu").list_videos():
            typer.echo(path)


@app.command()
def remove(index_path: Path, video_path: Path) -> None:
    """Remove a video and its segment vectors."""
    with _error_output():
        _existing(index_path, "cpu").remove(video_path)


@app.command()
def doctor() -> None:
    """Show video tools, hardware, disk space, and default model cache status."""
    table = Table("Check", "Detected")
    table.add_row("Python", sys.version.split()[0])
    table.add_row("FFmpeg", shutil.which("ffmpeg") or "Missing from PATH")
    gpu = "CUDA unavailable to PyTorch"
    if torch.cuda.is_available():
        memory = get_gpu_memory()
        gpu = f"{torch.cuda.get_device_name(0)} ({memory['free_mb']:.0f} MB free)"
    table.add_row("GPU", gpu)
    table.add_row("Free disk space", f"{shutil.disk_usage(Path.cwd()).free / 2**30:.1f} GiB")
    for name, repo, files in (
        ("OpenCLIP", "laion/CLIP-ViT-B-32-laion2B-s34B-b79K", ("open_clip_pytorch_model.bin",)),
        ("Whisper base", "Systran/faster-whisper-base", ("model.bin",)),
        (
            "MiniLM",
            "sentence-transformers/all-MiniLM-L6-v2",
            ("model.safetensors", "pytorch_model.bin"),
        ),
    ):
        cached = any(isinstance(try_to_load_from_cache(repo, file), str) for file in files)
        table.add_row(name, "Weights cached" if cached else "Weights download on first use")
    console.print(table)


if __name__ == "__main__":
    app()
