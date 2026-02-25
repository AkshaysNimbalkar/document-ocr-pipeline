"""
VLM Service — Vision-Language Model helper for chart/table analysis.

Supports local vLLM-hosted models:
  - allenai/olmocr-2-7b-1025-fp8
  - qwen/qwen3-vl-8b-instruct

Both are served via vLLM's OpenAI-compatible API, so we reuse
langchain's ChatOpenAI with a custom ``base_url``.
"""

import base64
import logging
import time
from io import BytesIO
from typing import Dict, Optional

from PIL import Image
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage

from app.config import settings
from app.services.layout_detection_service import LayoutRegion

logger = logging.getLogger(__name__)

# ---------- Available VLM backend names ----------
OLMOCR = "olmocr"
QWEN3_VL = "qwen3-vl"

# ---------- Prompts ----------

CHART_ANALYSIS_PROMPT = """You are a Chart Analysis specialist.
Analyze this chart/figure image and extract:

1. **Chart Type**: (line, bar, scatter, pie, etc.)
2. **Title**: (if visible)
3. **Axes**: X-axis label, Y-axis label, and tick values
4. **Data Points**: Key values (peaks, troughs, endpoints)
5. **Trends**: Overall pattern description
6. **Legend**: (if present)

Return a JSON object with this structure:
{
  "chart_type": "...",
  "title": "...",
  "x_axis": {"label": "...", "ticks": [...]},
  "y_axis": {"label": "...", "ticks": [...]},
  "key_data_points": [...],
  "trends": "...",
  "legend": [...]
}
"""

TABLE_ANALYSIS_PROMPT = """You are a Table Extraction specialist.
Extract structured data from this table image.

1. **Identify Structure**: Column headers, row labels, data cells
2. **Extract All Data**: Preserve exact values and alignment
3. **Handle Special Cases**: Merged cells, empty cells (mark as null), multi-line headers

Return a JSON object with this structure:
{
  "table_title": "...",
  "column_headers": ["header1", "header2", ...],
  "rows": [
    {"row_label": "...", "values": [val1, val2, ...]},
    ...
  ],
  "notes": "any footnotes or source info"
}
"""

SIGNATURE_ANALYSIS_PROMPT = """You are a Document Signature Detection specialist.
Analyze this image region and determine:

1. **Signature Present**: Is there a handwritten signature? (true/false)
2. **Name**: Any printed name near the signature area
3. **Designation**: Any title/role printed near the signature
4. **Date**: Any date near the signature

Return a JSON object:
{
  "signature_present": true/false,
  "name": "...",
  "designation": "...",
  "date": "...",
  "confidence": 0.0-1.0
}
"""


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def image_to_base64(img: Image.Image) -> str:
    """Convert PIL Image to base64 string."""
    buffer = BytesIO()
    img.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def crop_region(image: Image.Image, bbox: list, padding: int = 10) -> Image.Image:
    """Crop a region from image with optional padding."""
    x1, y1, x2, y2 = bbox
    x1 = max(0, x1 - padding)
    y1 = max(0, y1 - padding)
    x2 = min(image.width, x2 + padding)
    y2 = min(image.height, y2 + padding)
    return image.crop((x1, y1, x2, y2))


def _build_client(base_url: str, model: str, api_key: str) -> ChatOpenAI:
    """Create a langchain ChatOpenAI client pointed at a vLLM endpoint."""
    return ChatOpenAI(
        model=model,
        temperature=0,
        openai_api_key=api_key,
        openai_api_base=base_url,
    )


# ------------------------------------------------------------------
# VLMService — multi-backend support
# ------------------------------------------------------------------

class VLMService:
    """Calls a Vision-Language Model for analysing cropped document regions.

    Supports multiple backends selectable at runtime:
        * ``olmocr``   – allenai/olmocr-2-7b-1025-fp8
        * ``qwen3-vl`` – qwen/qwen3-vl-8b-instruct

    The *active* backend is controlled by ``settings.VLM_ACTIVE`` but any
    public method accepts an optional ``backend`` parameter to override it
    per-call (useful for A/B comparison).
    """

    def __init__(self):
        self._clients: Dict[str, ChatOpenAI] = {}

    # ---- lazy client pool ----

    def _get_client(self, backend: Optional[str] = None) -> ChatOpenAI:
        """Return (and lazily create) the ChatOpenAI client for *backend*."""
        name = (backend or settings.VLM_ACTIVE).lower().strip()

        if name not in self._clients:
            if name == OLMOCR:
                client = _build_client(
                    settings.VLM_OLMOCR_BASE_URL,
                    settings.VLM_OLMOCR_MODEL,
                    settings.VLM_OLMOCR_API_KEY,
                )
            elif name == QWEN3_VL:
                client = _build_client(
                    settings.VLM_QWEN_BASE_URL,
                    settings.VLM_QWEN_MODEL,
                    settings.VLM_QWEN_API_KEY,
                )
            else:
                raise ValueError(
                    f"Unknown VLM backend '{name}'. "
                    f"Choose from: {OLMOCR}, {QWEN3_VL}"
                )
            self._clients[name] = client
            logger.info("VLM client initialized (backend=%s)", name)

        return self._clients[name]

    # ---- core call ----

    def call_with_image(
        self,
        image_base64: str,
        prompt: str,
        *,
        backend: Optional[str] = None,
    ) -> str:
        """Call VLM with a base64-encoded image and prompt."""
        client = self._get_client(backend)
        message = HumanMessage(
            content=[
                {"type": "text", "text": prompt},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{image_base64}"},
                },
            ]
        )
        t0 = time.perf_counter()
        response = client.invoke([message])
        elapsed = time.perf_counter() - t0
        logger.info(
            "VLM call (backend=%s) completed in %.2fs",
            backend or settings.VLM_ACTIVE,
            elapsed,
        )
        return response.content

    # ---- high-level helpers ----

    def analyze_chart(
        self, image: Image.Image, region: LayoutRegion, *, backend: Optional[str] = None
    ) -> str:
        """Analyze a chart/figure region."""
        cropped = crop_region(image, region.bbox)
        b64 = image_to_base64(cropped)
        return self.call_with_image(b64, CHART_ANALYSIS_PROMPT, backend=backend)

    def analyze_table(
        self, image: Image.Image, region: LayoutRegion, *, backend: Optional[str] = None
    ) -> str:
        """Analyze a table region."""
        cropped = crop_region(image, region.bbox)
        b64 = image_to_base64(cropped)
        return self.call_with_image(b64, TABLE_ANALYSIS_PROMPT, backend=backend)

    def analyze_signature(
        self, image: Image.Image, region: LayoutRegion, *, backend: Optional[str] = None
    ) -> str:
        """Analyze a signature/approval region."""
        cropped = crop_region(image, region.bbox)
        b64 = image_to_base64(cropped)
        return self.call_with_image(b64, SIGNATURE_ANALYSIS_PROMPT, backend=backend)

    def analyze_full_image(
        self, image: Image.Image, prompt: str, *, backend: Optional[str] = None
    ) -> str:
        """Analyze the full image with a custom prompt."""
        b64 = image_to_base64(image)
        return self.call_with_image(b64, prompt, backend=backend)


# Module-level singleton
vlm_service = VLMService()
