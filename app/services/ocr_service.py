"""
OCR Service — PaddleOCR text extraction + bounding boxes.

Compatible with PaddleOCR 3.x.  On Windows the OneDNN / PIR executor
crashes, so we disable MKL-DNN by default and set PIR flags via env vars
(done once in app.main before any paddle import).
"""

import logging
import os
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from paddleocr import PaddleOCR

from app.config import settings

logger = logging.getLogger(__name__)


@dataclass
class OCRRegion:
    """A single detected text region from PaddleOCR."""
    text: str
    bbox: list  # [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
    confidence: float

    @property
    def bbox_xyxy(self) -> list:
        """Return bbox as [x1, y1, x2, y2] format."""
        x_coords = [p[0] for p in self.bbox]
        y_coords = [p[1] for p in self.bbox]
        return [min(x_coords), min(y_coords), max(x_coords), max(y_coords)]


def _detect_gpu() -> bool:
    """Check if a usable GPU is available for PaddlePaddle."""
    try:
        import paddle
        return paddle.device.is_compiled_with_cuda() and paddle.device.cuda.device_count() > 0
    except Exception:
        return False


class OCRService:
    """Wrapper around PaddleOCR for text detection + recognition."""

    def __init__(self):
        self._ocr: Optional[PaddleOCR] = None
        self._using_gpu: bool = False

    def _ensure_loaded(self):
        if self._ocr is None:
            gpu_available = settings.USE_GPU and _detect_gpu()
            self._using_gpu = gpu_available
            device = "GPU" if gpu_available else "CPU"
            logger.info("Loading PaddleOCR engine (lang=%s, device=%s)...", settings.OCR_LANG, device)

            ocr_kwargs = dict(
                lang=settings.OCR_LANG,
                ocr_version='PP-OCRv4',
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=False,
            )

            if gpu_available:
                logger.info("GPU detected — enabling CUDA acceleration for PaddleOCR")
                import paddle
                paddle.set_device('gpu:0')
            else:
                logger.info("Running PaddleOCR on CPU (MKL-DNN=%s)", settings.ENABLE_MKLDNN)
                import paddle
                paddle.set_device('cpu')

            self._ocr = PaddleOCR(**ocr_kwargs)
            logger.info("PaddleOCR loaded successfully on %s", device)

    def extract(self, image_path: str) -> List[OCRRegion]:
        """
        Run OCR on a single image and return structured regions.

        Args:
            image_path: Path to the image file.

        Returns:
            List of OCRRegion with text, bbox, and confidence.
        """
        self._ensure_loaded()
        result = self._ocr.predict(image_path)
        page = result[0]

        texts = page["rec_texts"]
        scores = page["rec_scores"]
        boxes = page["rec_polys"]

        regions: List[OCRRegion] = []
        for text, score, box in zip(texts, scores, boxes):
            regions.append(
                OCRRegion(
                    text=text,
                    bbox=box.astype(int).tolist() if isinstance(box, np.ndarray) else box,
                    confidence=float(score),
                )
            )

        logger.info("Extracted %d OCR regions from %s", len(regions), image_path)
        return regions


# Module-level singleton
ocr_service = OCRService()
