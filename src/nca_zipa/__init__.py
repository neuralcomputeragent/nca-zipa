"""Speech written down in the phonetic alphabet by ZIPA, as one expert.

ZIPA (Zhu, Samir, Chodroff and Mortensen, 2025) is a phone recogniser fitted elsewhere on some seventeen thousand
hours of speech in many languages. This package gives it the contract the phonetics package's ``phonetics/write-down`` has: a waveform at
16 kHz in, the sounds heard out, each as the alphabet writes it with a space between. The two types are those the
phonetics package states, stated here with the same contents, so the kernel has two experts for the one request
and neither package depends on the other.

The model is not in the distribution. Each expert names the SHA-256 of the file it reads, and reads it from the
agent's blobs the first time it is asked to write something down; installing the package and listing what it
contributes need no model.
"""
from __future__ import annotations

import unicodedata
from importlib import resources
from typing import Any

import numpy as np
from nca.abi import Contract, Manifest
from nca.objects import Composite, Constructor, Primitive, Ref, Store

from .filterbank import bands

__all__ = ["IPA", "LARGE", "SMALL", "WAVE", "WRITE_DOWN", "WRITE_DOWN_LARGE", "WriteDown", "contribute", "sounds"]

WAVE = Constructor("phonetics.waveform-16k", "1", 0, "Finite mono samples at 16 kHz, between -1 and 1.")
IPA = Constructor("phonetics.ipa", "1", 0, "Text in the International Phonetic Alphabet.")
WRITE_DOWN = Manifest("zipa/write-down", "1", Contract((WAVE.type(),), IPA.type()))
WRITE_DOWN_LARGE = Manifest("zipa/write-down-large", "1", Contract((WAVE.type(),), IPA.type()))
SMALL = "sha256:d45770f69fe348cb60ffd3a6ce797d041ffeed83b939c480e0585ed8e3e4474d"
"""``model.fp16.onnx`` of ``anyspeech/zipa-small-crctc-500k``: 64 million numbers, 132 MB."""
LARGE = "sha256:7690da707be1658c1a8f7abba39c08513c32bd02ab0f4c4b3e9675aadf53d4f6"
"""``model.fp16.onnx`` of ``anyspeech/zipa-large-crctc-500k``: 300 million numbers, 604 MB. Optional."""
_JOINED = frozenset("ːˑʰʲʷʼ˞ˠˤⁿˡ")
"""Marks the model writes as tokens of their own, which belong to the sound before them."""


def _tokens() -> dict[int, str]:
    lines = resources.files(__package__).joinpath("tokens.txt").read_text(encoding="utf-8").splitlines()
    return {int(number): token for token, number in (line.split() for line in lines if line.strip())}


def sounds(pieces: list[str]) -> list[str]:
    """The model's tokens as sounds: a mark is joined to the letter before it, a break between words is dropped."""
    out: list[str] = []
    for piece in pieces:
        if piece.startswith("<") or piece == "▁":
            continue
        if out and (piece in _JOINED or unicodedata.category(piece[0]) in ("Mn", "Lm")):
            out[-1] += piece
        else:
            out.append(piece)
    return out


class WriteDown:
    """The sounds heard in a waveform, in order, each as a symbol of the alphabet, with a space between."""

    def __init__(self, weights: str, large: bool = False) -> None:
        self.manifest = WRITE_DOWN_LARGE if large else WRITE_DOWN
        self.weights = weights
        self._session: Any = None
        self._names = _tokens()

    def _scores(self, frames: np.ndarray) -> np.ndarray:
        if self._session is None:
            import onnxruntime
            from nca import agents

            quiet = onnxruntime.SessionOptions()
            quiet.log_severity_level = 3  # errors only: loading a half-precision file warns of every layer it cannot fold
            path = agents.blob(self.weights.removeprefix("sha256:"))
            self._session = onnxruntime.InferenceSession(str(path), sess_options=quiet, providers=["CPUExecutionProvider"])
        return self._session.run(None, {"x": frames[None], "x_lens": np.array([len(frames)], dtype=np.int64)})[0][0]

    def invoke(self, waveform: Any) -> str:
        wave = np.asarray(waveform, dtype=np.float32).reshape(-1)
        if len(wave) < 400:  # shorter than one frame: nothing can be heard in it
            return ""
        best = self._scores(bands(wave)).argmax(-1)
        kept = [int(token) for at, token in enumerate(best) if token != 0 and (at == 0 or token != best[at - 1])]
        return " ".join(sounds([self._names.get(token, "") for token in kept]))


def contribute(store: Store) -> Ref:
    items = (WAVE, IPA,
             Primitive(WRITE_DOWN, f"{__name__}:WriteDown", {"weights": SMALL}),
             Primitive(WRITE_DOWN_LARGE, f"{__name__}:WriteDown", {"weights": LARGE, "large": True}))
    return store.put(Composite("zipa", "1", tuple(store.put(item) for item in items)))
