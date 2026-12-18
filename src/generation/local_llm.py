"""Local open-source LLM wrapper (Qwen2.5-1.5B-Instruct on RTX 4050 GPU with CPU fallback)."""

from __future__ import annotations

import os
import time
from typing import Any

import torch

from src.config import HF_CACHE_DIR, LLM_MODEL_NAME, LLM_TIMEOUT_SECONDS

os.environ.setdefault("HF_HOME", str(HF_CACHE_DIR))


class LocalLLMGenerator:
    """Runs local open-source HuggingFace instruction LLM without any proprietary API."""

    def __init__(
        self,
        model_name: str = LLM_MODEL_NAME,
        max_new_tokens: int = 90,
        timeout_seconds: float = LLM_TIMEOUT_SECONDS,
    ):
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.timeout_seconds = timeout_seconds
        self.tokenizer = None
        self.model = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.load_error: str | None = None
        self._loaded = False

    def load(self) -> None:
        if self._loaded:
            return
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            dtype = torch.float16 if self.device == "cuda" else torch.float32
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype=dtype,
                low_cpu_mem_usage=True,
            )
            if self.device == "cuda":
                self.model = self.model.to("cuda")
            self.model.eval()
            self._loaded = True
            self.load_error = None
        except Exception as exc:
            self.load_error = str(exc)
            self._loaded = False
            raise

    @property
    def is_ready(self) -> bool:
        return self._loaded and self.model is not None and self.tokenizer is not None

    def get_resource_stats(self) -> dict[str, Any]:
        stats: dict[str, Any] = {
            "model_name": self.model_name,
            "device": self.device,
            "loaded": self._loaded,
        }
        if torch.cuda.is_available():
            stats["gpu_name"] = torch.cuda.get_device_name(0)
            stats["vram_allocated_mb"] = round(torch.cuda.memory_allocated() / 1e6, 2)
            stats["vram_reserved_mb"] = round(torch.cuda.memory_reserved() / 1e6, 2)
        return stats

    def generate(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        """Generate deterministic response from chat messages with timing & safety guard."""
        if not self.is_ready:
            self.load()

        t0 = time.perf_counter()
        prompt_text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer([prompt_text], return_tensors="pt").to(self.device)

        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
                max_time=self.timeout_seconds,
            )

        elapsed = time.perf_counter() - t0
        gen_ids = output_ids[0][inputs["input_ids"].shape[1] :]
        response_text = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

        return {
            "text": response_text,
            "latency_s": round(elapsed, 3),
            "tokens_generated": int(len(gen_ids)),
            "device": self.device,
        }
