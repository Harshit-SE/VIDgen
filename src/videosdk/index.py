"""Public API for building and searching a persistent video index."""

import json
import shutil
import sqlite3
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from time import perf_counter
from typing import Any

import av
import numpy as np
from tqdm import tqdm

from videosdk.config import Config
from videosdk.errors import IndexVersionError, InvalidVideoError, VideoNotFoundError, VideoSDKError
from videosdk.models.asr import WhisperTranscriber, align_transcript_to_segments
from videosdk.models.clip_encoder import embed_segments
from videosdk.models.memory import get_device
from videosdk.models.text_encoder import embed_transcripts
from videosdk.search.searcher import Searcher
from videosdk.store.metadata import MetadataStore
from videosdk.store.vectors import VectorStore
from videosdk.types import SearchResult
from videosdk.video.reader import compute_file_hash, extract_audio, get_video_metadata
from videosdk.video.scenes import detect_scenes


class VideoIndex:
    """Create or open an index and keep SQLite and FAISS updates in sync."""

    def __init__(
        self,
        index_dir: str | Path,
        device: str = "auto",
        *,
        config: Config | None = None,
        progress: bool = False,
        on_stage: Callable[[str, float], None] | None = None,
    ) -> None:
        """Open an index with an optional progress bar and stage timing callback."""
        if device not in ("auto", "cuda", "cpu"):
            raise ValueError("device must be auto, cuda, or cpu")
        self.index_dir = Path(index_dir).resolve()
        self.device = get_device(device)
        self.config = config or Config()
        self.progress = progress
        self._on_stage = on_stage
        self._manifest = self.index_dir / "index.json"
        self.index_dir.mkdir(parents=True, exist_ok=True)
        with self._lock():
            if self._manifest.exists():
                self._active()
            else:
                with self._update(None) as target, MetadataStore(target / "meta.sqlite") as db:
                    db.create_tables()
                    visual, text = self._vectors(target)
                    visual.save()
                    text.save()

    def _models(self) -> dict[str, str | int]:
        cfg = self.config
        return {
            "clip_model_name": cfg.clip_model_name,
            "clip_pretrained": cfg.clip_pretrained,
            "clip_dim": cfg.clip_dim,
            "whisper_model_size": cfg.whisper_model_size,
            "text_model_name": cfg.text_model_name,
            "text_dim": cfg.text_dim,
        }

    @contextmanager
    def _lock(self) -> Iterator[None]:
        # A separate SQLite connection coordinates processes on Windows and POSIX.
        with closing(sqlite3.connect(str(self.index_dir / ".lock.sqlite"), timeout=60)) as lock:
            lock.execute("BEGIN IMMEDIATE")
            yield

    def _active(self) -> Path:
        try:
            manifest = json.loads(self._manifest.read_text(encoding="utf-8"))
        except (UnicodeError, json.JSONDecodeError) as error:
            raise VideoSDKError(
                "Unreadable index.json. Restore a backup or rebuild the index."
            ) from error
        if not isinstance(manifest, dict):
            raise VideoSDKError("Invalid index.json. Restore a backup or rebuild the index.")
        version = manifest.get("schema_version")
        if type(version) is not int:
            raise VideoSDKError("Invalid index.json schema_version. Rebuild the index.")
        if version != self.config.schema_version:
            raise IndexVersionError(version, self.config.schema_version)
        if manifest.get("models") != self._models():
            raise VideoSDKError(
                "Index model configuration differs. Use the original configuration."
            )
        generation = manifest.get("generation")
        if (
            not isinstance(generation, str)
            or not generation.startswith("data-")
            or Path(generation).name != generation
        ):
            raise VideoSDKError("Invalid index generation. Rebuild the index.")
        active = self.index_dir / generation
        if not all(
            (active / file).is_file() for file in ("meta.sqlite", "visual.faiss", "text.faiss")
        ):
            raise VideoSDKError("Index files are missing. Restore a backup or rebuild the index.")
        return active

    @contextmanager
    def _update(self, previous: Path | None) -> Iterator[Path]:
        # Publish a complete generation by atomically replacing the manifest.
        target = Path(mkdtemp(prefix="data-", dir=self.index_dir))
        staged_manifest = self.index_dir / ".index.json.tmp"
        try:
            yield target
            created_at = (
                json.loads(self._manifest.read_text(encoding="utf-8"))["created_at"]
                if previous is not None
                else datetime.now(timezone.utc).isoformat()
            )
            manifest = {
                "schema_version": self.config.schema_version,
                "models": self._models(),
                "created_at": created_at,
                "generation": target.name,
            }
            with staged_manifest.open("w", encoding="utf-8") as file:
                json.dump(manifest, file, indent=2)
                file.write("\n")
            staged_manifest.replace(self._manifest)
        except Exception:
            shutil.rmtree(target, ignore_errors=True)
            staged_manifest.unlink(missing_ok=True)
            raise
        if previous is not None:
            shutil.rmtree(previous, ignore_errors=True)

    def _vectors(self, directory: Path) -> tuple[VectorStore, VectorStore]:
        visual = VectorStore(directory / "visual.faiss", self.config.clip_dim)
        text = VectorStore(directory / "text.faiss", self.config.text_dim)
        visual.load()
        text.load()
        return visual, text

    @contextmanager
    def _stage(self, name: str, bar: Any) -> Iterator[None]:
        if bar is not None:
            bar.set_description_str(name)
        started = perf_counter()
        yield
        if self._on_stage is not None:
            self._on_stage(name, perf_counter() - started)
        if bar is not None:
            bar.update()

    def _transcripts(self, path: Path, segments: list[tuple[float, float]]) -> dict[int, str]:
        try:
            with av.open(str(path)) as container:
                has_audio = bool(container.streams.audio)
        except av.FFmpegError as error:
            raise InvalidVideoError(str(path), str(error)) from error
        if not has_audio:
            return {}
        with TemporaryDirectory() as directory:
            audio = extract_audio(path, Path(directory) / "audio.wav")
            transcriber = WhisperTranscriber(self.config, self.device)
            try:
                chunks = transcriber.transcribe(audio)
            finally:
                transcriber.unload()
        return align_transcript_to_segments(chunks, segments)

    def add(self, video_path: str | Path) -> None:
        """Index a video unless its contents are already indexed."""
        path = Path(video_path).resolve()
        if not path.is_file():
            raise VideoNotFoundError(str(video_path))
        with self._lock(), tqdm(total=5, unit="stage", disable=not self.progress) as bar:
            active = self._active()
            original = path.stat()
            with self._stage("scenes", bar):
                digest = compute_file_hash(path)
                with MetadataStore(active / "meta.sqlite") as db:
                    if db.has_video_hash(digest):
                        return
                    if db.get_video(str(path)) is not None:
                        raise VideoSDKError(
                            f"Video changed on disk. Remove it before re-adding: {path}"
                        )
                meta = get_video_metadata(path)
                segments = detect_scenes(path, self.config)
            with self._stage("visual", bar):
                visual_rows = embed_segments(path, segments, self.config, self.device)
            with self._stage("speech", bar):
                transcripts = self._transcripts(path, segments)
            with self._stage("text", bar):
                spoken = {i: value for i, value in transcripts.items() if value}
                text_rows = embed_transcripts(list(spoken.values()), self.config)
            current = path.stat()
            if (current.st_size, current.st_mtime_ns) != (original.st_size, original.st_mtime_ns):
                raise VideoSDKError(f"Video changed during indexing. Retry: {path}")
            with self._stage("store", bar), self._update(active) as target:
                visual, text = self._vectors(active)
                first_visual = visual.add(visual_rows)
                first_text = text.add(text_rows)
                text_ids = {i: first_text + offset for offset, i in enumerate(spoken)}
                shutil.copy2(active / "meta.sqlite", target / "meta.sqlite")
                with MetadataStore(target / "meta.sqlite") as db:
                    video_id = db.add_video(
                        str(path), digest, meta.duration, meta.fps, meta.width, meta.height
                    )
                    db.add_segments(
                        video_id,
                        [
                            {
                                "start_time": start,
                                "end_time": end,
                                "visual_index_id": first_visual + i,
                                "transcript_text": spoken.get(i, ""),
                                "text_index_id": text_ids.get(i, -1),
                            }
                            for i, (start, end) in enumerate(segments)
                        ],
                    )
                visual.path = target / "visual.faiss"
                text.path = target / "text.faiss"
                visual.save()
                text.save()

    def search(self, query: str, top_k: int = 5, mode: str = "both") -> list[SearchResult]:
        """Return ranked visual, speech, or hybrid matches."""
        with self._lock():
            active = self._active()
            visual, text = self._vectors(active)
            with MetadataStore(active / "meta.sqlite") as db:
                return Searcher(visual, text, db, self.config).search(
                    query, top_k, mode, self.device
                )

    def list_videos(self) -> list[str]:
        """Return the canonical paths of indexed videos."""
        with self._lock(), MetadataStore(self._active() / "meta.sqlite") as db:
            return [str(row["file_path"]) for row in db.list_videos()]

    def remove(self, video_path: str | Path) -> None:
        """Remove a video and rebuild row mappings without running the models."""
        path = str(Path(video_path).resolve())
        with self._lock():
            active = self._active()
            with MetadataStore(active / "meta.sqlite") as db:
                if db.get_video(path) is None:
                    return
            old_visual, old_text = self._vectors(active)
            with self._update(active) as target:
                visual, text = self._vectors(target)
                shutil.copy2(active / "meta.sqlite", target / "meta.sqlite")
                with MetadataStore(target / "meta.sqlite") as db:
                    db.remove_video(path)
                    rows = db.conn.execute(
                        "SELECT segment_id, visual_index_id, text_index_id "
                        "FROM segments ORDER BY segment_id"
                    ).fetchall()
                    with db.conn:
                        for row in rows:
                            visual_id = visual.add(
                                np.asarray(old_visual.index.reconstruct(row["visual_index_id"]))
                            )
                            text_id = -1
                            if row["text_index_id"] >= 0:
                                text_id = text.add(
                                    np.asarray(old_text.index.reconstruct(row["text_index_id"]))
                                )
                            db.conn.execute(
                                "UPDATE segments SET visual_index_id=?, text_index_id=? "
                                "WHERE segment_id=?",
                                (visual_id, text_id, row["segment_id"]),
                            )
                visual.save()
                text.save()
