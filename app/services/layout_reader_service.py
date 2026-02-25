"""
LayoutReader Service — Determines reading order of OCR regions
using LayoutLMv3 model from Hugging Face.
"""

import logging
from typing import List, Optional

import torch
from transformers import LayoutLMv3ForTokenClassification

from app.config import settings
from app.services.ocr_service import OCRRegion
from app.services.layoutreader_helpers import boxes2inputs, prepare_inputs, parse_logits

logger = logging.getLogger(__name__)


def _get_torch_device() -> torch.device:
    """Select the best available torch device."""
    if settings.USE_GPU and torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")


class LayoutReaderService:
    """Predicts reading order for OCR bounding boxes using LayoutLMv3."""

    def __init__(self):
        self._model: Optional[LayoutLMv3ForTokenClassification] = None
        self._device: Optional[torch.device] = None

    def _ensure_loaded(self):
        if self._model is None:
            self._device = _get_torch_device()
            logger.info(
                "Loading LayoutReader model: %s → %s",
                settings.LAYOUTREADER_MODEL, self._device,
            )
            self._model = LayoutLMv3ForTokenClassification.from_pretrained(
                settings.LAYOUTREADER_MODEL
            )
            self._model.to(self._device)
            self._model.eval()
            if self._device.type == "cuda":
                self._model.half()
                logger.info("LayoutReader model loaded on GPU (FP16)")
            else:
                logger.info("LayoutReader model loaded on CPU")

    def get_reading_order(self, ocr_regions: List[OCRRegion]) -> List[int]:
        """
        Predict reading order for a list of OCR regions.

        Args:
            ocr_regions: List of OCRRegion objects.

        Returns:
            List of reading order positions (one per region).
        """
        if not ocr_regions:
            return []

        self._ensure_loaded()

        # 1. Calculate image dimensions from bounding boxes (with padding)
        max_x = max_y = 0
        for region in ocr_regions:
            x1, y1, x2, y2 = region.bbox_xyxy
            max_x = max(max_x, x2)
            max_y = max(max_y, y2)

        image_width = max_x * 1.1
        image_height = max_y * 1.1

        # 2. Normalize bboxes to 0–1000 range
        boxes = []
        for region in ocr_regions:
            x1, y1, x2, y2 = region.bbox_xyxy
            left = int((x1 / image_width) * 1000)
            top = int((y1 / image_height) * 1000)
            right = int((x2 / image_width) * 1000)
            bottom = int((y2 / image_height) * 1000)
            boxes.append([left, top, right, bottom])

        # 3. Prepare inputs and run inference
        inputs = boxes2inputs(boxes)
        inputs = prepare_inputs(inputs, self._model)

        with torch.no_grad(), torch.amp.autocast(device_type=self._device.type, enabled=self._device.type == "cuda"):
            logits = self._model(**inputs).logits.cpu().float().squeeze(0)

        # 4. Parse logits to reading order
        reading_order = parse_logits(logits, len(boxes))

        logger.info("Reading order determined for %d regions", len(reading_order))
        return reading_order

    def get_ordered_text(
        self, ocr_regions: List[OCRRegion], reading_order: List[int]
    ) -> List[dict]:
        """
        Return OCR regions sorted by reading order.

        Returns:
            List of dicts with position, text, confidence, bbox.
        """
        indexed_regions = [
            (reading_order[i], i, ocr_regions[i]) for i in range(len(ocr_regions))
        ]
        indexed_regions.sort(key=lambda x: x[0])

        ordered_text = []
        for position, _original_idx, region in indexed_regions:
            ordered_text.append(
                {
                    "position": position,
                    "text": region.text,
                    "confidence": region.confidence,
                    "bbox": region.bbox_xyxy,
                }
            )
        return ordered_text


# Module-level singleton
layout_reader_service = LayoutReaderService()
