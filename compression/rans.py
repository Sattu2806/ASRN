"""Real entropy coding (range/rANS-family coder from `constriction`) with exact byte counts.

A matrix of integer symbols is coded with a static categorical model whose frequency table is stored
in the file (16-bit count per symbol in [min, max] + two int32 bounds). encode() returns real bytes;
decode() must reproduce the symbols exactly (verified by the caller).
"""
from __future__ import annotations
import numpy as np
import constriction


def _model(counts: np.ndarray):
    # quantise the table to 16 bits exactly as it would be stored, so encoder == decoder
    c = np.maximum(np.round(counts / counts.sum() * 65535), (counts > 0).astype(float))
    return constriction.stream.model.Categorical(c / c.sum(), perfect=False), c.astype(np.uint16)


def encode(sym: np.ndarray) -> tuple[bytes, dict]:
    s = sym.astype(np.int64).ravel()
    lo, hi = int(s.min()), int(s.max())
    counts = np.bincount(s - lo, minlength=hi - lo + 1).astype(float)
    model, table = _model(counts)
    enc = constriction.stream.queue.RangeEncoder()
    enc.encode((s - lo).astype(np.int32), model)
    payload = enc.get_compressed().tobytes()
    header = np.array([lo, hi], dtype=np.int32).tobytes() + table.tobytes()
    return header + payload, {"lo": lo, "hi": hi, "n": s.size, "header": len(header)}


def decode(blob: bytes, meta: dict) -> np.ndarray:
    k = meta["hi"] - meta["lo"] + 1
    table = np.frombuffer(blob[8:8 + 2 * k], dtype=np.uint16).astype(float)
    model = constriction.stream.model.Categorical(table / table.sum(), perfect=False)
    words = np.frombuffer(blob[meta["header"]:], dtype=np.uint32)
    dec = constriction.stream.queue.RangeDecoder(words)
    return dec.decode(model, meta["n"]).astype(np.int64) + meta["lo"]
