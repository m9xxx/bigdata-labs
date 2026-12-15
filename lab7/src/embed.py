"""Замороженный CLAP: батчевые эмбеддинги аудио и текста, L2-норма."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from transformers import ClapModel, ClapProcessor

from config import BATCH_SIZE, CLAP_MODEL, SAMPLE_RATE


def pick_device(name: str = "auto") -> torch.device:
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if name == "mps" and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device("cpu")


class ClapEncoder:
    def __init__(self, model_id: str = CLAP_MODEL, device: str = "auto"):
        self.device = pick_device(device)
        self.processor = ClapProcessor.from_pretrained(model_id)
        self.model = ClapModel.from_pretrained(model_id).to(self.device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    def _load_wav(self, path: Path) -> np.ndarray:
        # soundfile, не torchaudio.load: в 2.11 load требует необязательный torchcodec
        wav, sr = sf.read(str(path), always_2d=False)
        wav = np.asarray(wav, dtype=np.float32)
        if wav.ndim == 2:
            wav = wav.mean(axis=1)
        if sr != SAMPLE_RATE and wav.size:
            # линейный ресемпл без torchaudio
            n_tgt = int(round(wav.shape[0] * SAMPLE_RATE / sr))
            x = np.linspace(0, 1, wav.shape[0], dtype=np.float32)
            xt = np.linspace(0, 1, n_tgt, dtype=np.float32)
            wav = np.interp(xt, x, wav).astype(np.float32)
        max_len = SAMPLE_RATE * 10
        if wav.size > max_len:
            wav = wav[:max_len]
        return wav


    @staticmethod
    def _as_emb(out):
        if hasattr(out, "pooler_output") and out.pooler_output is not None:
            return out.pooler_output
        if torch.is_tensor(out):
            return out
        raise TypeError(f"неожиданный выход энкодера: {type(out)}")

    @torch.no_grad()
    def encode_audio(self, paths: list[Path], batch_size: int = BATCH_SIZE) -> tuple[np.ndarray, float]:
        outs = []
        t0 = time.perf_counter()
        for i in range(0, len(paths), batch_size):
            if i == 0 or (i // batch_size) % 5 == 0:
                print(f"encode {i}/{len(paths)}", flush=True)
            chunk = [self._load_wav(p) for p in paths[i:i + batch_size]]
            inputs = self.processor(audio=chunk, sampling_rate=SAMPLE_RATE, return_tensors="pt", padding=True)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            feats = self._as_emb(self.model.get_audio_features(**inputs))
            feats = feats / feats.norm(dim=-1, keepdim=True)
            outs.append(feats.cpu())
        elapsed = time.perf_counter() - t0
        return torch.cat(outs).numpy().astype("float32"), elapsed

    @torch.no_grad()
    def encode_text(self, texts: list[str], batch_size: int = 16) -> np.ndarray:
        outs = []
        for i in range(0, len(texts), batch_size):
            inputs = self.processor(text=texts[i:i + batch_size], return_tensors="pt", padding=True)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            feats = self._as_emb(self.model.get_text_features(**inputs))
            feats = feats / feats.norm(dim=-1, keepdim=True)
            outs.append(feats.cpu())
        return torch.cat(outs).numpy().astype("float32")
