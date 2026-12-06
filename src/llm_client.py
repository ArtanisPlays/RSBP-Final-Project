from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


DEFAULT_MODEL_ID = "Qwen/Qwen3-0.6B"

# Qwen3 Technical Report recommended non-thinking sampling parameters
QWEN3_RECOMMENDED_SAMPLING: Dict[str, Any] = {
    "do_sample": True,
    "temperature": 0.7,
    "top_p": 0.8,
    "top_k": 20,
    "min_p": 0.0,
}

QWEN3_GREEDY: Dict[str, Any] = {
    "do_sample": False,
}


@dataclass
class GenerationOutput:
    text: str
    raw_text: str
    num_tokens: int
    hit_max_tokens: bool
    prompt_tokens: int
    decoding_config: Dict[str, Any] = field(default_factory=dict)


def strip_thinking_blocks(text: str) -> str:
    """Remove any <think>...</think> trace emitted by Qwen3 models."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    # If an unclosed <think> block hit max_new_tokens, drop it cleanly
    if "<think>" in cleaned.lower() and "</think>" not in cleaned.lower():
        idx = cleaned.lower().find("<think>")
        cleaned = cleaned[:idx]
    return cleaned.strip()


class Qwen3Client:
    """Local HuggingFace wrapper for Qwen/Qwen3-0.6B on CUDA (or CPU fallback)."""

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        device: Optional[str] = None,
    ) -> None:
        self.model_id = model_id
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = (
            torch.bfloat16
            if self.device == "cuda" and torch.cuda.is_bf16_supported()
            else (torch.float16 if self.device == "cuda" else torch.float32)
        )

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        self.tokenizer.padding_side = "left"

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            dtype=self.dtype,
        ).to(self.device)
        self.model.eval()

    def _format_prompt(self, messages: List[Dict[str, str]], enable_thinking: bool) -> str:
        try:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
        except TypeError:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

    def generate_chat_batch(
        self,
        messages_list: List[List[Dict[str, str]]],
        max_new_tokens: int = 256,
        greedy: bool = False,
        seed: Optional[int] = None,
        enable_thinking: bool = False,
        temperature: Optional[float] = None,
        batch_size: int = 12,
    ) -> List[GenerationOutput]:
        """Batched left-padded generation for ~6-10x faster throughput on GPU."""
        if not messages_list:
            return []

        results: List[GenerationOutput] = []
        eos_id = self.tokenizer.eos_token_id
        pad_id = self.tokenizer.pad_token_id

        for start in range(0, len(messages_list), batch_size):
            chunk = messages_list[start : start + batch_size]
            if seed is not None:
                torch.manual_seed(seed + start)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(seed + start)

            prompts = [self._format_prompt(m, enable_thinking) for m in chunk]
            inputs = self.tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
            ).to(self.device)
            padded_in_len = int(inputs["input_ids"].shape[1])
            real_prompt_lens = inputs["attention_mask"].sum(dim=1).tolist()

            gen_kwargs: Dict[str, Any] = {
                "max_new_tokens": max_new_tokens,
                "pad_token_id": pad_id,
                "eos_token_id": eos_id,
            }
            if greedy:
                gen_kwargs.update(QWEN3_GREEDY)
                cfg = {"mode": "greedy", "max_new_tokens": max_new_tokens, "enable_thinking": enable_thinking}
            else:
                gen_kwargs.update(QWEN3_RECOMMENDED_SAMPLING)
                if temperature is not None:
                    gen_kwargs["temperature"] = temperature
                cfg = {
                    "mode": "sampling",
                    "seed": seed,
                    "max_new_tokens": max_new_tokens,
                    "enable_thinking": enable_thinking,
                    "temperature": gen_kwargs["temperature"],
                    "top_p": gen_kwargs["top_p"],
                    "top_k": gen_kwargs["top_k"],
                }

            with torch.inference_mode():
                out_ids = self.model.generate(**inputs, **gen_kwargs)

            for i in range(len(chunk)):
                seq = out_ids[i][padded_in_len:]
                # Trim tokens after first EOS (if any) to measure exact generated token count
                eos_positions = (seq == eos_id).nonzero(as_tuple=False)
                if eos_positions.numel() > 0:
                    first_eos = int(eos_positions[0].item())
                    gen_slice = seq[: first_eos + 1]
                    ended_with_eos = True
                else:
                    gen_slice = seq
                    ended_with_eos = False

                num_tokens = int(gen_slice.shape[0])
                hit_max = (num_tokens >= max_new_tokens) and not ended_with_eos
                raw_text = self.tokenizer.decode(gen_slice, skip_special_tokens=True).strip()
                cleaned = strip_thinking_blocks(raw_text)
                results.append(
                    GenerationOutput(
                        text=cleaned,
                        raw_text=raw_text,
                        num_tokens=num_tokens,
                        hit_max_tokens=hit_max,
                        prompt_tokens=int(real_prompt_lens[i]),
                        decoding_config=cfg,
                    )
                )

        return results

    def generate_chat(
        self,
        messages: List[Dict[str, str]],
        max_new_tokens: int = 256,
        greedy: bool = False,
        seed: Optional[int] = None,
        enable_thinking: bool = False,
        temperature: Optional[float] = None,
    ) -> GenerationOutput:
        if seed is not None:
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

        try:
            prompt_text = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
        except TypeError:
            prompt_text = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

        inputs = self.tokenizer(prompt_text, return_tensors="pt").to(self.device)
        prompt_len = int(inputs["input_ids"].shape[1])

        gen_kwargs: Dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }

        if greedy:
            gen_kwargs.update(QWEN3_GREEDY)
            cfg = {"mode": "greedy", "max_new_tokens": max_new_tokens, "enable_thinking": enable_thinking}
        else:
            gen_kwargs.update(QWEN3_RECOMMENDED_SAMPLING)
            if temperature is not None:
                gen_kwargs["temperature"] = temperature
            cfg = {
                "mode": "sampling",
                "seed": seed,
                "max_new_tokens": max_new_tokens,
                "enable_thinking": enable_thinking,
                "temperature": gen_kwargs["temperature"],
                "top_p": gen_kwargs["top_p"],
                "top_k": gen_kwargs["top_k"],
            }

        with torch.inference_mode():
            out_ids = self.model.generate(**inputs, **gen_kwargs)

        new_tokens = out_ids[0][prompt_len:]
        num_tokens = int(new_tokens.shape[0])
        eos_id = self.tokenizer.eos_token_id
        ended_with_eos = bool(num_tokens > 0 and int(new_tokens[-1].item()) == eos_id)
        hit_max_tokens = (num_tokens >= max_new_tokens) and not ended_with_eos

        raw_text = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        cleaned_text = strip_thinking_blocks(raw_text)

        return GenerationOutput(
            text=cleaned_text,
            raw_text=raw_text,
            num_tokens=num_tokens,
            hit_max_tokens=hit_max_tokens,
            prompt_tokens=prompt_len,
            decoding_config=cfg,
        )
