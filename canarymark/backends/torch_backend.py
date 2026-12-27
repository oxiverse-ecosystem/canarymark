"""PyTorch / HuggingFace backend for auditing a suspect causal LM."""

from __future__ import annotations

from typing import Sequence

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class TorchBackend:
    """Black-box generation + gray-box token likelihood scoring via PyTorch."""

    def __init__(self, model_name_or_path: str, device: str | None = None,
                 dtype: torch.dtype | None = None, batch_size: int = 16):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = dtype or (torch.float16 if self.device.startswith("cuda") else torch.float32)
        self.batch_size = batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, use_fast=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        self.model = AutoModelForCausalLM.from_pretrained(model_name_or_path).to(
            device=self.device, dtype=self.dtype
        )
        self.model.eval()

    @classmethod
    def from_model(cls, model: torch.nn.Module, tokenizer, device: str | None = None,
                   batch_size: int = 16) -> "TorchBackend":
        """Wrap an already-loaded / fine-tuned model for auditing."""
        obj = cls.__new__(cls)
        obj.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        obj.dtype = next(model.parameters()).dtype
        obj.batch_size = batch_size
        obj.tokenizer = tokenizer
        if obj.tokenizer.pad_token is None:
            obj.tokenizer.pad_token = obj.tokenizer.eos_token
            obj.tokenizer.pad_token_id = obj.tokenizer.eos_token_id
        obj.model = model.eval()
        return obj

    @torch.inference_mode()
    def mean_nll(self, texts: Sequence[str]) -> list[float]:
        """Mean per-token negative log-likelihood of each complete text."""
        results: list[float] = []
        for i in range(0, len(texts), self.batch_size):
            batch = list(texts[i:i + self.batch_size])
            enc = self.tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=512)
            input_ids = enc["input_ids"].to(self.device)
            attn = enc["attention_mask"].to(self.device)
            logits = self.model(input_ids=input_ids, attention_mask=attn).logits[:, :-1, :]
            targets = input_ids[:, 1:]
            mask = attn[:, 1:]
            nll = torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)).float(),
                targets.reshape(-1),
                reduction="none",
            ).view(targets.shape)
            tok_counts = mask.sum(dim=1).clamp(min=1)
            results.extend((nll * mask).sum(dim=1).div(tok_counts).cpu().tolist())
        return results

    @torch.inference_mode()
    def generate(self, prompts: Sequence[str], max_new_tokens: int = 48,
                 temperature: float = 0.7, n: int = 1,
                 top_p: float = 0.95) -> list[list[str]]:
        """Return n sampled continuations for each prompt."""
        out: list[list[str]] = [[] for _ in prompts]
        self.tokenizer.padding_side = "left"
        try:
            for i in range(0, len(prompts), self.batch_size):
                batch = list(prompts[i:i + self.batch_size])
                enc = self.tokenizer(batch, return_tensors="pt", padding=True).to(self.device)
                gen = self.model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=temperature > 0,
                    temperature=max(temperature, 1e-5),
                    top_p=top_p,
                    num_return_sequences=n,
                    pad_token_id=self.tokenizer.pad_token_id,
                )
                in_len = enc["input_ids"].shape[1]
                for j, _ in enumerate(batch):
                    for k in range(n):
                        row = gen[j * n + k, in_len:]
                        out[i + j].append(self.tokenizer.decode(row, skip_special_tokens=False))
        finally:
            self.tokenizer.padding_side = "right"
        return out
