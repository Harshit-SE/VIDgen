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

from videosdk.analytics.chapters import generate_chapters as _generate_chapters
from videosdk.analytics.heatmap import generate_heatmap as _generate_heatmap
from videosdk.config import Config
from videosdk.errors import IndexVersionError, InvalidVideoError, VideoNotFoundError, VideoSDKError
from videosdk.models.asr import WhisperTranscriber, align_transcript_to_segments
from videosdk.models.clip_encoder import embed_segments
from videosdk.models.memory import get_device
from videosdk.models.text_encoder import embed_transcripts
from videosdk.search.searcher import Searcher
from videosdk.store.metadata import MetadataStore
from videosdk.store.vectors import VectorStore
from videosdk.types import Chapter, SearchResult
from videosdk.video.clipper import create_supercut_from_results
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

    def _optional_audio_store(self, directory: Path) -> VectorStore | None:
        audio_path = directory / "audio_events.faiss"
        if not audio_path.is_file():
            return None
        store = VectorStore(audio_path, self.config.clap_dim)
        store.load()
        return store

    def search(
        self,
        query: str = "",
        top_k: int = 5,
        mode: str = "both",
        *,
        image: str | Path | Any = None,
        image_weight: float = 0.5,
    ) -> list[SearchResult]:
        """Return ranked visual, speech, sound, or hybrid matches."""
        with self._lock():
            active = self._active()
            visual, text = self._vectors(active)
            audio = self._optional_audio_store(active)
            with MetadataStore(active / "meta.sqlite") as db:
                return Searcher(visual, text, db, self.config, audio_store=audio).search(
                    query,
                    top_k,
                    mode,
                    self.device,
                    image=image,
                    image_weight=image_weight,
                )

    def create_supercut(
        self,
        query: str = "",
        output_path: str | Path = "supercut.mp4",
        *,
        max_duration: float = 60.0,
        clip_padding: float = 0.5,
        merge_threshold: float = 2.0,
        transition: str | None = "cut",
        crossfade_duration: float = 0.5,
        top_k: int = 20,
        mode: str = "both",
        image: str | Path | Any = None,
        image_weight: float = 0.5,
    ) -> str:
        """Search and compile matching video moments into a single highlight reel MP4."""
        results = self.search(
            query,
            top_k=top_k,
            mode=mode,
            image=image,
            image_weight=image_weight,
        )
        return create_supercut_from_results(
            results,
            output_path=output_path,
            max_duration=max_duration,
            clip_padding=clip_padding,
            merge_threshold=merge_threshold,
            transition=transition,
            crossfade_duration=crossfade_duration,
        )

    def generate_chapters(
        self,
        video_path: str | Path,
        min_chapter_duration: float = 60.0,
        similarity_threshold: float = 0.72,
    ) -> list[Chapter]:
        """Segment an indexed video into logical chapters using embeddings and transcripts."""
        path = str(Path(video_path).resolve())
        with self._lock():
            active = self._active()
            visual, _ = self._vectors(active)
            with MetadataStore(active / "meta.sqlite") as db:
                video = db.get_video(path)
                if video is None:
                    raise VideoNotFoundError(str(video_path))
                segments = db.get_segments_for_video(int(video["video_id"]))
                if not segments:
                    return []
                vectors = np.stack(
                    [
                        np.asarray(visual.index.reconstruct(int(seg["visual_index_id"])))
                        for seg in segments
                    ]
                )
        return _generate_chapters(
            segments,
            visual_vectors=vectors,
            min_chapter_duration=min_chapter_duration,
            similarity_threshold=similarity_threshold,
        )

    def generate_heatmap(
        self,
        video_path: str | Path,
        query: str = "",
        step_seconds: float = 2.0,
        *,
        image: str | Path | Any = None,
        image_weight: float = 0.5,
    ) -> list[dict[str, float]]:
        """Compute a continuous [0.0, 1.0] visual relevance curve for a video timeline."""
        if not query.strip() and image is None:
            raise ValueError("Provide at least one of 'query' or 'image'.")
        path = str(Path(video_path).resolve())
        with self._lock():
            active = self._active()
            visual, text = self._vectors(active)
            with MetadataStore(active / "meta.sqlite") as db:
                video = db.get_video(path)
                if video is None:
                    raise VideoNotFoundError(str(video_path))
                segments = db.get_segments_for_video(int(video["video_id"]))
                if not segments:
                    return []
                vectors = np.stack(
                    [
                        np.asarray(visual.index.reconstruct(int(seg["visual_index_id"])))
                        for seg in segments
                    ]
                ).astype(np.float32)
                query_vec = Searcher(visual, text, db, self.config).encode_visual_query(
                    query=query.strip(),
                    image=image,
                    device=self.device,
                    image_weight=image_weight,
                )
                scores = (vectors @ query_vec.reshape(-1)).astype(np.float32)
                duration = float(video["duration"])
        return _generate_heatmap(duration, segments, scores, step_seconds=step_seconds)

    def get_stats(self) -> dict[str, int | float]:
        """Return summary statistics for the active index generation."""
        with self._lock():
            active = self._active()
            with MetadataStore(active / "meta.sqlite") as db:
                videos = db.list_videos()
            total_duration = sum(float(v["duration"]) for v in videos)
            total_segments = sum(int(v["segment_count"]) for v in videos)
            index_bytes = sum(
                item.stat().st_size for item in active.iterdir() if item.is_file()
            )
            if self._manifest.is_file():
                index_bytes += self._manifest.stat().st_size
            return {
                "video_count": len(videos),
                "segment_count": total_segments,
                "total_duration_seconds": round(total_duration, 2),
                "index_bytes": index_bytes,
            }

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
