"""Application configuration via environment variables."""

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # App
    APP_NAME: str = "ocr-pipeline"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = False
    LOG_LEVEL: str = "INFO"

    # OpenAI
    OPENAI_API_KEY: str = ""

    # ---------- VLM (Vision-Language Models) ----------
    VLM_ACTIVE: str = "olmocr"

    # OlmOCR via vLLM
    VLM_OLMOCR_BASE_URL: str = "http://localhost:9001/v1"
    VLM_OLMOCR_MODEL: str = "allenai/olmocr-2-7b-1025-fp8"
    VLM_OLMOCR_API_KEY: str = "not-needed"

    # Qwen3-VL via vLLM
    VLM_QWEN_BASE_URL: str = "http://localhost:9002/v1"
    VLM_QWEN_MODEL: str = "qwen/qwen3-vl-8b-instruct"
    VLM_QWEN_API_KEY: str = "not-needed"

    # Legacy fallback
    VLM_MODEL: str = "gpt-4o-mini"

    # LayoutReader model
    LAYOUTREADER_MODEL: str = "hantian/layoutreader"

    # Upload
    UPLOAD_DIR: str = "uploads"
    MAX_FILE_SIZE_MB: int = 50

    # OCR
    OCR_LANG: str = "en"

    # GPU / Performance
    USE_GPU: bool = True
    GPU_MEM_LIMIT: int = 2048
    ENABLE_MKLDNN: bool = True
    ENABLE_TENSORRT: bool = False
    BATCH_SIZE: int = 4
    NUM_WORKERS: int = 4

    # Processing
    MAX_PAGES_PER_DOC: int = 100
    PARALLEL_PAGES: int = 4

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8", "extra": "ignore"}


settings = Settings()
