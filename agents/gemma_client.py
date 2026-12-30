import json
import os
import threading
from pathlib import Path

import requests
import torch

DEFAULT_BASE_MODEL = "google/gemma-4-E4B-it"
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ADAPTER_DIR = REPO_ROOT / "Gemma_Propaganda_Detector"


def extract_json(text):
    if not isinstance(text, str):
        return None
    for delim in ("<|thought|>", "</thought>"):
        if delim in text:
            text = text.rsplit(delim, 1)[-1]
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        text = "\n".join(lines[1:-1] if lines[-1].strip().startswith("```") else lines[1:]).strip()
    decoder = json.JSONDecoder()
    idx = text.find("{")
    while idx != -1:
        try:
            obj, _ = decoder.raw_decode(text, idx)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
        idx = text.find("{", idx + 1)
    return None


class GemmaClient:
    """Single shared local google/gemma-4-E4B-it (+ optional LoRA) client for all LLM agents."""

    _instance = None
    _lock = threading.Lock()

    def __init__(self, model_id=None, adapter_dir=None, remote_url=None):
        self.model_id = model_id or os.getenv("GEMMA_MODEL_ID", DEFAULT_BASE_MODEL)
        self.adapter_dir = Path(adapter_dir or os.getenv("GEMMA_ADAPTER_DIR", str(DEFAULT_ADAPTER_DIR)))
        self.remote_url = (remote_url or os.getenv("GEMMA_WORKER_URL", "")).rstrip("/")
        self.vllm_url = os.getenv("VLLM_BASE_URL", "").rstrip("/")
        self.vllm_lora_name = os.getenv("VLLM_LORA_NAME", "propaganda")
        self.processor = None
        self.tokenizer = None
        self.model = None
        self.has_lora = False
        self._gen_lock = threading.Lock()

        if not self.remote_url and not self.vllm_url:
            self._load_local()

    @classmethod
    def get_shared(cls):
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def _load_local(self):
        from peft import PeftModel
        from transformers import AutoModelForMultimodalLM, AutoProcessor, BitsAndBytesConfig

        use_cuda = torch.cuda.is_available()
        compute_dtype = torch.bfloat16 if (use_cuda and torch.cuda.is_bf16_supported()) else torch.float16
        load_in_4bit = os.getenv("GEMMA_LOAD_IN_4BIT", "true").lower() in ("1", "true", "yes")

        self.processor = AutoProcessor.from_pretrained(self.model_id)
        self.tokenizer = self.processor.tokenizer
        self.tokenizer.padding_side = "left"

        load_kwargs = {"low_cpu_mem_usage": True}
        if use_cuda:
            if load_in_4bit:
                load_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=compute_dtype,
                )
            else:
                load_kwargs["torch_dtype"] = compute_dtype
            load_kwargs["device_map"] = {"": 0}
        else:
            load_kwargs["torch_dtype"] = torch.float32

        base = AutoModelForMultimodalLM.from_pretrained(self.model_id, **load_kwargs)
        if (self.adapter_dir / "adapter_config.json").exists():
            self.model = PeftModel.from_pretrained(base, str(self.adapter_dir))
            self.has_lora = True
        else:
            self.model = base
        self.model.eval()

    def generate(self, prompt, system_instruction="", use_lora=False, max_new_tokens=512, max_input_tokens=4096):
        if self.vllm_url:
            messages = []
            if system_instruction:
                messages.append({"role": "system", "content": system_instruction})
            messages.append({"role": "user", "content": prompt})
            resp = requests.post(
                f"{self.vllm_url}/chat/completions",
                json={
                    "model": self.vllm_lora_name if use_lora else self.model_id,
                    "messages": messages,
                    "max_tokens": max_new_tokens,
                    "temperature": 0.0,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
                timeout=120,
            )
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"].strip()

        if self.remote_url:
            resp = requests.post(
                f"{self.remote_url}/generate",
                json={
                    "prompt": prompt,
                    "system_instruction": system_instruction,
                    "use_lora": use_lora,
                    "max_new_tokens": max_new_tokens,
                },
                timeout=120,
            )
            resp.raise_for_status()
            return resp.json()["text"]

        messages = []
        if system_instruction:
            messages.append({"role": "system", "content": system_instruction})
        messages.append({"role": "user", "content": prompt})

        formatted = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

        with self._gen_lock:
            input_device = self.model.get_input_embeddings().weight.device
            inputs = self.tokenizer(
                formatted,
                return_tensors="pt",
                truncation=True,
                max_length=max_input_tokens,
            ).to(input_device)

            with torch.inference_mode():
                if self.has_lora and not use_lora:
                    with self.model.disable_adapter():
                        out = self.model.generate(
                            **inputs,
                            max_new_tokens=max_new_tokens,
                            do_sample=False,
                        )
                else:
                    out = self.model.generate(
                        **inputs,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                    )

            new_tokens = out[:, inputs["input_ids"].shape[1]:]
            return self.tokenizer.batch_decode(new_tokens, skip_special_tokens=True)[0].strip()

    def generate_json(self, prompt, system_instruction="", use_lora=False, max_new_tokens=1024, max_input_tokens=12288):
        raw = self.generate(
            prompt=prompt,
            system_instruction=system_instruction,
            use_lora=use_lora,
            max_new_tokens=max_new_tokens,
            max_input_tokens=max_input_tokens,
        )
        return extract_json(raw), raw
