"""Build and profile a VideoSDK index and score owner-labeled queries."""

import argparse
import json
import math
import platform
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, median
from threading import Event, Thread
from time import perf_counter
from typing import Any

import psutil
import torch

from videosdk import VideoIndex
from videosdk.errors import VideoSDKError
from videosdk.types import SearchResult
from videosdk.video.reader import get_video_metadata

MODES = ("visual", "speech", "both")


class IndexProfile:
    """Sample aggregate process RSS and device-wide VRAM during indexing."""

    def __init__(self, device: str) -> None:
        self.device = device
        self.process = psutil.Process()
        self.samples: list[tuple[float, int, int | None]] = []
        self.stages: dict[str, list[dict[str, float | int | None]]] = {}
        self.stopped = Event()
        self.worker = Thread(target=self._sample, daemon=True)

    def _sample(self) -> None:
        while not self.stopped.is_set():
            rss = 0
            for process in [self.process, *self.process.children(recursive=True)]:
                try:
                    rss += process.memory_info().rss
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
            vram = None
            if self.device == "cuda":
                free, total = torch.cuda.mem_get_info()
                vram = total - free
            self.samples.append((perf_counter(), rss, vram))
            self.stopped.wait(0.1)

    def stage_done(self, name: str, seconds: float) -> None:
        ended = perf_counter()
        samples = [sample for sample in self.samples if ended - seconds <= sample[0] <= ended]
        self.stages.setdefault(name, []).append(
            {
                "seconds": seconds,
                "peak_ram_bytes": max((sample[1] for sample in samples), default=None),
                "peak_device_vram_bytes": max(
                    (sample[2] for sample in samples if sample[2] is not None), default=None
                ),
            }
        )

    def summary(self, hours: float) -> dict[str, Any]:
        result = {}
        for name, runs in self.stages.items():
            seconds = sum(float(run["seconds"] or 0) for run in runs)
            result[name] = {
                "seconds": seconds,
                "seconds_per_video_hour": seconds / hours,
                **{
                    metric: max(
                        (run[metric] for run in runs if run[metric] is not None), default=None
                    )
                    for metric in ("peak_ram_bytes", "peak_device_vram_bytes")
                },
            }
        return result


@dataclass(frozen=True)
class Answer:
    video: Path
    start: float
    end: float


@dataclass(frozen=True)
class LabeledQuery:
    text: str
    answers: list[Answer]


def load_manifest(path: Path) -> tuple[set[Path], list[LabeledQuery]]:
    """Resolve media paths relative to the manifest and validate the annotations."""
    manifest = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(manifest, dict):
        raise ValueError("The manifest must be a JSON object")
    videos = manifest.get("videos")
    queries = manifest.get("queries")
    if not isinstance(videos, dict) or not videos:
        raise ValueError("The manifest needs a non-empty videos object")
    if not isinstance(queries, list) or not queries:
        raise ValueError("The manifest needs a non-empty queries list")

    paths: dict[str, Path] = {}
    for video_id, name in videos.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"Video {video_id!r} needs a file path")
        video = (path.parent / name).resolve()
        if not video.is_file():
            raise ValueError(f"Video {video_id!r} does not exist at {video}")
        paths[video_id] = video

    labels = []
    for number, item in enumerate(queries, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"Query {number} must be a JSON object")
        query = item.get("query")
        answers = item.get("answers")
        if not isinstance(query, str) or not query.strip():
            raise ValueError(f"Query {number} needs non-empty query text")
        if not isinstance(answers, list) or not answers:
            raise ValueError(f"Query {number} needs at least one answer")
        intervals = []
        for answer in answers:
            if not isinstance(answer, dict):
                raise ValueError(f"Every answer to query {number} must be a JSON object")
            video_id, start, end = (answer.get(key) for key in ("video", "start", "end"))
            if not isinstance(video_id, str) or video_id not in paths:
                raise ValueError(f"Query {number} refers to unknown video {video_id!r}")
            if not (
                type(start) in (int, float)
                and type(end) in (int, float)
                and math.isfinite(start)
                and math.isfinite(end)
                and 0 <= start < end
            ):
                raise ValueError(f"Query {number} needs finite answer times with 0 <= start < end")
            intervals.append(Answer(paths[video_id], float(start), float(end)))
        labels.append(LabeledQuery(query.strip(), intervals))
    return set(paths.values()), labels


def first_relevant_rank(
    results: list[SearchResult], answers: list[Answer], min_iou: float
) -> int | None:
    """Return the rank of the first matching video and time interval."""
    for rank, result in enumerate(results, start=1):
        video = Path(result.video).resolve()
        for answer in answers:
            if video == answer.video:
                overlap = min(result.end, answer.end) - max(result.start, answer.start)
                union = max(result.end, answer.end) - min(result.start, answer.start)
                if overlap > 0 and overlap / union >= min_iou:
                    return rank
    return None


def score_queries(
    index: VideoIndex, queries: list[LabeledQuery], depth: int, min_iou: float
) -> dict[str, Any]:
    report = {}
    for mode in MODES:
        trials = []
        for query in queries:
            started = perf_counter()
            results = index.search(query.text, top_k=depth, mode=mode)
            elapsed = perf_counter() - started
            rank = first_relevant_rank(results, query.answers, min_iou)
            trials.append({"query": query.text, "first_relevant_rank": rank, "seconds": elapsed})
        ranks = [trial["first_relevant_rank"] for trial in trials]
        report[mode] = {
            "recall_at_1": mean(rank == 1 for rank in ranks),
            "recall_at_5": mean(rank is not None and rank <= 5 for rank in ranks),
            "mrr_at_depth": mean(1 / rank if rank else 0 for rank in ranks),
            "mean_query_seconds": mean(trial["seconds"] for trial in trials),
            "median_query_seconds": median(trial["seconds"] for trial in trials),
            "trials": trials,
        }
    return report


def build_index(
    index_dir: Path, videos: set[Path], device: str, hours: float
) -> tuple[VideoIndex, dict[str, Any]]:
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA evaluation requires a CUDA-enabled PyTorch environment")
    profile = IndexProfile(device)
    index = VideoIndex(index_dir, device, progress=True, on_stage=profile.stage_done)
    existing = {Path(path) for path in index.list_videos()}
    if existing - videos:
        raise ValueError("The index includes videos outside this benchmark")
    pending = videos - existing
    if pending:
        profile.worker.start()
        try:
            for video in sorted(pending):
                index.add(video)
        finally:
            profile.stopped.set()
            profile.worker.join()
    if {Path(path) for path in index.list_videos()} != videos:
        raise ValueError("Each benchmark video must have unique contents")
    manifest_file = index_dir / "index.json"
    generation = json.loads(manifest_file.read_text(encoding="utf-8"))["generation"]
    size = manifest_file.stat().st_size + sum(
        file.stat().st_size for file in (index_dir / generation).iterdir() if file.is_file()
    )
    indexed_hours = sum(get_video_metadata(video).duration for video in pending) / 3600
    return index, {
        "device": device,
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
        "video_hours": hours,
        "newly_indexed_video_hours": indexed_hours,
        "indexing": profile.summary(indexed_hours) if indexed_hours else {},
        "peak_ram_bytes": max((sample[1] for sample in profile.samples), default=None),
        "peak_device_vram_bytes": max(
            (sample[2] for sample in profile.samples if sample[2] is not None), default=None
        ),
        "index_bytes": size,
        "index_bytes_per_video_hour": size / hours,
    }


def benchmark(
    index_dir: Path, manifest: Path, device: str, depth: int, min_iou: float
) -> dict[str, Any]:
    videos, queries = load_manifest(manifest)
    durations = {video: get_video_metadata(video).duration for video in videos}
    for number, query in enumerate(queries, start=1):
        for answer in query.answers:
            if answer.end > durations[answer.video]:
                raise ValueError(f"Query {number} has an answer past the end of {answer.video}")
    hours = sum(durations.values()) / 3600
    index, report = build_index(index_dir, videos, device, hours)
    report.update(
        query_count=len(queries),
        retrieval_depth=depth,
        min_temporal_iou=min_iou,
        modes=score_queries(index, queries, depth, min_iou),
    )
    return report


def write_results(report: dict[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = output_dir / f"retrieval-{report['device']}"
    stem.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    lines = [
        f"# Retrieval benchmark on {report['device'].upper()}",
        "",
        f"{report['query_count']} queries over {report['video_hours']:.3f} hours of video. "
        f"Minimum temporal IoU is {report['min_temporal_iou']}.",
        "",
        "| Mode | Recall@1 | Recall@5 | MRR@"
        f"{report['retrieval_depth']} | Mean query (s) | Median query (s) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for mode, values in report["modes"].items():
        lines.append(
            f"| {mode} | {values['recall_at_1']:.3f} | {values['recall_at_5']:.3f} | "
            f"{values['mrr_at_depth']:.3f} | {values['mean_query_seconds']:.3f} | "
            f"{values['median_query_seconds']:.3f} |"
        )
    lines.extend(["", f"Index bytes per video hour: {report['index_bytes_per_video_hour']:.0f}."])
    if report["indexing"]:
        lines.extend(
            [
                "",
                "| Indexing stage | Seconds per video hour | Peak RAM (bytes) | "
                "Peak device VRAM (bytes) |",
                "| --- | ---: | ---: | ---: |",
            ]
        )
        for stage, values in report["indexing"].items():
            lines.append(
                f"| {stage} | {values['seconds_per_video_hour']:.3f} | "
                f"{values['peak_ram_bytes']} | {values['peak_device_vram_bytes']} |"
            )
    stem.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, nargs="?")
    parser.add_argument("--stress-video", type=Path)
    parser.add_argument("--index-dir", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--depth", type=int, default=100)
    parser.add_argument("--min-iou", type=float, default=0.3)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "results")
    args = parser.parse_args()
    if args.depth < 5 or not 0 < args.min_iou <= 1:
        parser.error("Use --depth of at least 5 and --min-iou in (0, 1]")
    if (args.manifest is None) == (args.stress_video is None):
        parser.error("Provide either a manifest or --stress-video")
    if args.stress_video is not None and args.index_dir is None:
        parser.error("--stress-video requires --index-dir")

    try:
        if args.stress_video is not None:
            video = args.stress_video.resolve()
            hours = get_video_metadata(video).duration / 3600
            index, report = build_index(args.index_dir, {video}, args.device, hours)
            started = perf_counter()
            results = index.search("a person speaking", mode="both", top_k=1)
            report.update(query_seconds=perf_counter() - started, matches_returned=len(results))
            args.output_dir.mkdir(parents=True, exist_ok=True)
            output = args.output_dir / f"stress-{args.device}.json"
            output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(f"Saved stress test results in {output}")
        elif args.index_dir is None:
            videos, queries = load_manifest(args.manifest)
            print(f"Manifest validated with {len(videos)} videos and {len(queries)} queries")
        else:
            report = benchmark(args.index_dir, args.manifest, args.device, args.depth, args.min_iou)
            write_results(report, args.output_dir)
            print(f"Saved results in {args.output_dir}")
    except (ValueError, OSError, VideoSDKError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
