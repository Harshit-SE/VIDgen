"""Typed data objects returned by the public API."""

from dataclasses import dataclass


@dataclass(frozen=True)
class VideoMeta:
    """Basic technical metadata extracted from a video container."""

    path: str
    fps: float
    frame_count: int
    width: int
    height: int
    duration: float


@dataclass
class SearchResult:
    """A single search result pointing to a moment in a video."""

    video: str  # path of the source video
    start: float  # start time in seconds
    end: float  # end time in seconds
    timestamp: str  # human-readable "MM:SS" or "H:MM:SS"
    score: float  # higher is better
    text: str  # matched transcript text (may be empty)
    source: str  # "visual" | "speech" | "both" | "sound" | "all"

    def clip(self, output_path: str) -> str:
        """Save a short clip of this result to output_path. Returns the path."""
        from videosdk.video.clipper import cut_clip

        return cut_clip(self.video, self.start, self.end, output_path)


@dataclass(frozen=True)
class Chapter:
    """A logical chapter boundary detected within an indexed video."""

    index: int
    title: str
    start: float
    end: float
    timestamp: str

    @property
    def duration(self) -> float:
        """Duration of this chapter in seconds."""
        return max(0.0, self.end - self.start)
