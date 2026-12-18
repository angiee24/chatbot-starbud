"""Central configuration for Starbud AI."""

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
EXTERNAL_DATA_DIR = DATA_DIR / "external"
MODELS_DIR = BASE_DIR / "models"
HF_CACHE_DIR = Path(os.getenv("HF_HOME", str(MODELS_DIR / "hf_cache")))

# Ensure HuggingFace caches models on D:\ (large free space) rather than C:\
os.environ.setdefault("HF_HOME", str(HF_CACHE_DIR))
os.environ.setdefault("SENTENCE_TRANSFORMERS_HOME", str(HF_CACHE_DIR))
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

RAW_EXCEL_PATH = Path(
    os.getenv("STARBUD_EXCEL_PATH", str(BASE_DIR / "Dataset_Chatbot_Starbud_Final_v2.xlsx"))
)

EMBEDDING_MODEL_NAME = os.getenv(
    "STARBUD_EMBEDDING_MODEL", "intfloat/multilingual-e5-small"
)
LLM_MODEL_NAME = os.getenv(
    "STARBUD_LLM_MODEL", "Qwen/Qwen2.5-1.5B-Instruct"
)
USE_LOCAL_LLM = os.getenv("STARBUD_USE_LLM", "true").lower() in {"1", "true", "yes"}

INTENT_CONFIDENCE_THRESHOLD = float(os.getenv("STARBUD_INTENT_THRESHOLD", "0.42"))
RETRIEVAL_CONFIDENCE_THRESHOLD = float(os.getenv("STARBUD_RETRIEVAL_THRESHOLD", "0.56"))
MAX_INPUT_CHARS = int(os.getenv("STARBUD_MAX_INPUT_CHARS", "300"))
LLM_TIMEOUT_SECONDS = float(os.getenv("STARBUD_LLM_TIMEOUT", "25.0"))
API_VERSION = "2.0.0"
