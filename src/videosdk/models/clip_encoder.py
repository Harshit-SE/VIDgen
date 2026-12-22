"""OpenCLIP visual and text encoder wrapper for video segment retrieval.

Enforces memory safety for 4GB VRAM environments:
- Lazy loading: weights loaded only during active inference
- Half-precision (fp16) on CUDA devices
- L2 normalization for all vectors (cosine similarity = dot product)
- Explicit model unloading and cache evacuation after segment processing
"""

import logging
from collections.abc import Sequence
from contextlib import closing
from itertools import islice
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from videosdk.config import Config
from videosdk.errors import VideoNotFoundError
from videosdk.models.memory import get_device, unload_model
from videosdk.video.reader import iter_frames_at_times

logger = logging.getLogger(__name__)


class CLIPEncoder:
    """Wrapper around OpenCLIP for embedding image frames and search queries."""

    def __init__(
        self,
        config: Config | None = None,
        device: torch.device | None = None,
    ) -> None:
        self.config = config or Config()
        self.device = device or get_device("auto")
        self.model: Any = None
        self.preprocess: Any = None
        self.tokenizer: Any = None

    def load(self) -> None:
        """Load OpenCLIP weights and tokenizer to the configured device."""
        if self.model is not None:
            return

        import open_clip

        logger.info(
            "Loading CLIP model %s (%s) on %s",
            self.config.clip_model_name,
            self.config.clip_pretrained,
            self.device,
        )

        tokenizer = open_clip.get_tokenizer(self.config.clip_model_name)
        model, _, preprocess = open_clip.create_model_and_transforms(
            self.config.clip_model_name,
            pretrained=self.config.clip_pretrained,
            device=self.device,
        )
        model.eval()

        if self.device.type == "cuda":
            model.to(torch.float16)

        self.model = model
        self.preprocess = preprocess
        self.tokenizer = tokenizer

    def encode_frames(self, frames: Sequence[np.ndarray]) -> np.ndarray:
        """Encode a sequence of RGB image frames into L2-normalized 512-dim vectors.

        Args:
            frames: Sequence of uint8 RGB numpy arrays of shape (H, W, 3).

        Returns:
            2D numpy array of shape (len(frames), clip_dim) with dtype float32.
        """
        if not frames:
            return np.empty((0, self.config.clip_dim), dtype=np.float32)

        if self.model is None or self.preprocess is None:
            self.load()

        processed_images = []
        for frame in frames:
            pil_img = Image.fromarray(frame)
            processed_images.append(self.preprocess(pil_img))

        image_tensor = torch.stack(processed_images).to(self.device)
        if self.device.type == "cuda":
            image_tensor = image_tensor.to(torch.float16)

        with torch.no_grad():
            features = self.model.encode_image(image_tensor)
            # L2-normalize vectors
            features = features / features.norm(dim=-1, keepdim=True)

        return np.asarray(features.cpu().to(torch.float32).numpy(), dtype=np.float32)

    def encode_text(self, text: str) -> np.ndarray:
        """Encode a text query string into an L2-normalized 1x512 vector.

        Args:
            text: Query string.

        Returns:
            2D numpy array of shape (1, clip_dim) with dtype float32.
        """
        if self.model is None or self.tokenizer is None:
            self.load()

        tokens = self.tokenizer([text]).to(self.device)

        with torch.no_grad():
            features = self.model.encode_text(tokens)
            features = features / features.norm(dim=-1, keepdim=True)

        return np.asarray(features.cpu().to(torch.float32).numpy(), dtype=np.float32)

    def encode_image(self, image: str | Path | Image.Image | np.ndarray) -> np.ndarray:
        """Encode a single reference image into an L2-normalized 1x512 vector.

        Args:
            image: Image file path, PIL Image, or uint8 RGB numpy array (H, W, 3).

        Returns:
            2D numpy array of shape (1, clip_dim) with dtype float32.
        """
        if self.model is None or self.preprocess is None:
            self.load()

        if isinstance(image, (str, Path)):
            img_path = Path(image)
            if not img_path.is_file():
                raise FileNotFoundError(f"Query image not found: {img_path}")
            with Image.open(img_path) as opened:
                pil_img = opened.convert("RGB")
        elif isinstance(image, Image.Image):
            pil_img = image.convert("RGB")
        elif isinstance(image, np.ndarray):
            pil_img = Image.fromarray(image).convert("RGB")
        else:
            raise TypeError(
                "image must be a file path, PIL.Image.Image, or numpy.ndarray"
            )

        tensor = self.preprocess(pil_img).unsqueeze(0).to(self.device)
        if self.device.type == "cuda":
            tensor = tensor.to(torch.float16)

        with torch.no_grad():
            features = self.model.encode_image(tensor)
            features = features / features.norm(dim=-1, keepdim=True)

        return np.asarray(features.cpu().to(torch.float32).numpy(), dtype=np.float32)

    def encode_query(
        self,
        query: str | None = None,
        image: str | Path | Image.Image | np.ndarray | None = None,
        image_weight: float = 0.5,
    ) -> np.ndarray:
        """Encode a text query, image query, or weighted multimodal blend.

        Args:
            query: Optional natural-language text query.
            image: Optional reference image (path, PIL Image, or numpy array).
            image_weight: Blend weight for image embedding in [0.0, 1.0] when both
                text and image are supplied.

        Returns:
            L2-normalized 2D numpy array of shape (1, clip_dim) with dtype float32.
        """
        clean_query = query.strip() if query is not None else ""
        if not clean_query and image is None:
            raise ValueError("Provide at least one of 'query' or 'image'.")
        if not 0.0 <= image_weight <= 1.0:
            raise ValueError("image_weight must be between 0.0 and 1.0.")

        if clean_query and image is None:
            return self.encode_text(clean_query)
        if image is not None and not clean_query:
            return self.encode_image(image)

        assert image is not None
        text_vec = self.encode_text(clean_query)
        img_vec = self.encode_image(image)
        blended = (1.0 - image_weight) * text_vec + image_weight * img_vec
        norm = float(np.linalg.norm(blended))
        if norm > 1e-6:
            blended = blended / norm
        return np.asarray(blended, dtype=np.float32)

    def unload(self) -> None:
        """Explicitly purge model weights and free GPU memory."""
        self.model = None
        self.preprocess = None
        self.tokenizer = None
        unload_model(None)


def embed_segments(
    path: str | Path,
    segments: Sequence[tuple[float, float]],
    config: Config | None = None,
    device: torch.device | None = None,
) -> np.ndarray:
    """Extract and embed representative frames from segments, then unload CLIP.

    For each segment, extracts `frames_per_segment` (default 3) evenly spaced frames,
    encodes them in batches, averages the frame vectors for each segment, and
    re-normalizes the resulting segment vector.

    Args:
        path: Path to the video file.
        segments: Sequence of (start_sec, end_sec) segment boundaries.
        config: Optional configuration.
        device: Device to use for CLIP.

    Returns:
        NumPy matrix of shape (num_segments, clip_dim) with float32 values.

    Raises:
        VideoNotFoundError: If video does not exist.
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise VideoNotFoundError(str(path))

    cfg = config or Config()
    if not segments:
        return np.empty((0, cfg.clip_dim), dtype=np.float32)
    if cfg.frames_per_segment <= 0 or cfg.clip_batch_size <= 0:
        raise ValueError("frames_per_segment and clip_batch_size must be positive")

    # 1. Determine sample timestamps for each segment
    all_timestamps: list[float] = []
    segment_frame_counts: list[int] = []

    for start, end in segments:
        dur = max(0.01, end - start)
        k = cfg.frames_per_segment
        if k == 1:
            offsets = [dur * 0.5]
        elif k == 2:
            offsets = [dur * 0.25, dur * 0.75]
        else:
            # 3 or more frames
            offsets = [dur * (i + 1) / (k + 1) for i in range(k)]

        seg_times = [round(start + off, 3) for off in offsets]
        all_timestamps.extend(seg_times)
        segment_frame_counts.append(len(seg_times))

    # 2. Decode and embed at most one batch of frames at a time.
    encoder = CLIPEncoder(config=cfg, device=device)
    try:
        encoder.load()
        frame_matrix = np.empty((len(all_timestamps), cfg.clip_dim), dtype=np.float32)
        offset = 0
        with closing(iter_frames_at_times(file_path, all_timestamps)) as frames:
            while batch := list(islice(frames, cfg.clip_batch_size)):
                next_offset = offset + len(batch)
                frame_matrix[offset:next_offset] = encoder.encode_frames(batch)
                offset = next_offset
                del batch
        if offset != len(all_timestamps):
            raise RuntimeError("Video reader returned fewer frames than requested")

        # 3. Average frame vectors per segment and L2 normalize
        segment_embeddings = np.zeros((len(segments), cfg.clip_dim), dtype=np.float32)
        idx = 0
        for s_idx, count in enumerate(segment_frame_counts):
            seg_frames = frame_matrix[idx : idx + count]
            idx += count

            if len(seg_frames) > 0:
                mean_vec = np.mean(seg_frames, axis=0)
                norm = np.linalg.norm(mean_vec)
                if norm > 1e-6:
                    mean_vec /= norm
                segment_embeddings[s_idx] = mean_vec

        return segment_embeddings

    finally:
        # Crucial: always unload model to stay under 4 GB VRAM limit
        encoder.unload()
