"""The ZIPA expert: its filterbank, how its tokens become sounds, and its place in the kernel."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from nca.abi import Request
from nca.kernel import Kernel
from nca.objects import Store
from nca.packages import discover, install
from nca.thinking import through
from nca.workspace import Workspace

import nca_zipa
from nca_zipa import IPA, SMALL, WAVE, WriteDown, sounds
from nca_zipa.filterbank import BANDS, bands


class Scores:
    """A stand-in for the model: the scores it is told to give, whatever it is shown."""

    def __init__(self, best: list[int]) -> None:
        self.best = best

    def run(self, _: None, given: dict[str, np.ndarray]) -> list[np.ndarray]:
        assert given["x"].shape[2] == BANDS and given["x_lens"][0] == given["x"].shape[1]
        return [np.eye(127, dtype=np.float32)[self.best][None]]


def test_a_frame_every_ten_milliseconds_of_eighty_bands() -> None:
    assert bands(np.zeros(16000, np.float32)).shape == (100, BANDS)
    assert bands(np.zeros(12345, np.float32)).shape == (77, BANDS)


def test_a_tone_lights_the_band_at_its_pitch() -> None:
    time = np.arange(16000) / 16000
    low, high = bands(np.sin(2 * np.pi * 300 * time)), bands(np.sin(2 * np.pi * 3000 * time))
    assert low[50].argmax() < high[50].argmax() and np.isfinite(low).all()


def test_marks_join_the_letter_before_them() -> None:
    assert sounds(["t", "ʰ", "a", "ː", "▁", "n", "̃", "<unk>"]) == ["tʰ", "aː", "ñ"]


def test_steps_alike_are_one_sound_and_nothing_is_passed_over() -> None:
    expert = WriteDown(SMALL)
    names = {token: number for number, token in expert._names.items()}
    expert._session = Scores([0, names["k"], names["k"], 0, names["a"], names["ː"], 0, names["k"]])
    assert expert.invoke(np.zeros(4000, np.float32)) == "k aː k"
    assert expert.invoke(np.zeros(100, np.float32)) == ""


def test_the_package_contributes_without_its_model() -> None:
    store = Store()
    kernel = Kernel(install(store, discover(store).resolve("nca.zipa")))
    assert kernel is not None and nca_zipa.WRITE_DOWN.contract == nca_zipa.WRITE_DOWN_LARGE.contract


def test_the_kernel_writes_speech_down_where_the_model_is_at_hand() -> None:
    try:
        from nca import agents

        path = Path(agents.blob(SMALL.removeprefix("sha256:")))
    except (ImportError, AttributeError, LookupError):
        pytest.skip("the small model is not among this agent's blobs")
    assert path.stat().st_size == 131607660
    store = Store()
    kernel = Kernel(install(store, discover(store).resolve("nca.zipa")))
    time = np.arange(16000) / 16000
    wave = (0.3 * np.sin(2 * np.pi * 220 * time)).astype(np.float32)
    asked = Request(IPA.type(), ((WAVE.type(), wave),), required=frozenset({0}))
    assert isinstance(through(kernel, Workspace(), budget=4)(asked).value, str)
