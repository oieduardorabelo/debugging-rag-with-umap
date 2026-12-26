"""Project paths and pinned Hugging Face models."""

import hashlib
import json
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)
CACHE = ROOT / ".rag"
CACHE.mkdir(exist_ok=True)
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
ENC = "nomic-ai/modernbert-embed-base"
GEN = "Qwen/Qwen2.5-1.5B-Instruct"
CE = "cross-encoder/ms-marco-MiniLM-L6-v2"
REVS = {
    ENC: "d556a88e332558790b210f7bdbe87da2fa94a8d8",
    GEN: "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
    CE: "233902d25c440f23af6f7d6e94d2946bac0bee0a",
}


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()
