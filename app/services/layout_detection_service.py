"""
Layout Detection Service — PaddleOCR layout analysis.

Identifies document regions: text, table, chart, figure, title, footer, etc.
Uses PaddleOCR 3.x LayoutDetection API.

Note: PIR / OneDNN flags are set once before any paddle import.
"""

import logging
from dataclasses import dataclass
from typing import List, Optional

from paddleocr import LayoutDetection

logger = logging.getLogger(__name__)


@dataclass
class LayoutRegion:
    """A detected layout region in the document."""
    region_id: int
    region_type: str  # text, table, chart, figure, title, footer, etc.
    bbox: list  # [x1, y1, x2, y2]
    confidence: float


def _detect_gpu() -> bool:
    """Check if a usable GPU is available for PaddlePaddle."""
    try:
        import paddle
        return paddle.device.is_compiled_with_cuda() and paddle.device.cuda.device_count() > 0
    except Exception:
        return False


class LayoutDetectionService:
    """Wrapper around PaddleOCR LayoutDetection for document structure analysis."""

    def __init__(self):
        self._engine: Optional[LayoutDetection] = None
        self._using_gpu: bool = False

    def _ensure_loaded(self):
        if self._engine is None:
            from app.config import settings
            gpu_available = settings.USE_GPU and _detect_gpu()
            self._using_gpu = gpu_available
            device = "GPU" if gpu_available else "CPU"
            logger.info("Loading PaddleOCR LayoutDetection engine (%s)...", device)
            if gpu_available:
                import paddle
                paddle.set_device('gpu:0')
            self._engine = LayoutDetection()
            logger.info("LayoutDetection engine loaded successfully on %s", device)

    def detect(self, image_path: str, min_confidence: float = 0.5) -> List[LayoutRegion]:
        """
        Detect layout regions in a document image.

        Args:
            image_path: Path to the image file.
            min_confidence: Minimum confidence threshold.

        Returns:
            List of LayoutRegion sorted by confidence (desc).
        """
        self._ensure_loaded()
        layout_result = self._engine.predict(image_path)

        regions: List[LayoutRegion] = []
        for i, box in enumerate(layout_result[0]["boxes"]):
            score = float(box["score"])
            if score < min_confidence:
                continue
            regions.append(
                LayoutRegion(
                    region_id=i,
                    region_type=box["label"],
                    bbox=[int(x) for x in box["coordinate"]],
                    confidence=score,
                )
            )

        # Sort by confidence descending
        regions.sort(key=lambda r: r.confidence, reverse=True)
        logger.info("Detected %d layout regions in %s", len(regions), image_path)
        return regions


# Module-level singleton
layout_detection_service = LayoutDetectionService()
