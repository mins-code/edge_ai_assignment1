"""Focused regression tests for class-specific circle_need confirmation."""
import json
import numpy as np

from doorbell_twin import DEFAULTS, Detector, Door, run_twin
from score_scene import score
from team_audio import CLASSES as WORDS
from team_motion import GESTURES


def one_hot(labels, label, prob=0.95):
    p = np.full(len(labels), (1.0 - prob) / (len(labels) - 1), dtype=np.float32)
    p[labels.index(label)] = prob
    return p


def test_circle_need_zero_matches_baseline():
    gd = Detector(GESTURES, ("idle",), thr=0.80, need=2, cool=2.0, need_map=None)
    assert gd.step(0.2, one_hot(GESTURES, "circle")) is None
    hit = gd.step(0.4, one_hot(GESTURES, "circle"))
    assert hit is not None and hit[0] == "circle"


def test_circle_need_three_blocks_two_fires_third():
    gd = Detector(GESTURES, ("idle",), thr=0.80, need=2, cool=2.0, need_map={"circle": 3})
    assert gd.step(0.2, one_hot(GESTURES, "circle")) is None
    assert gd.step(0.4, one_hot(GESTURES, "circle")) is None
    hit = gd.step(0.6, one_hot(GESTURES, "circle"))
    assert hit is not None and hit[0] == "circle"


def test_circle_need_three_resets_on_interruption():
    gd = Detector(GESTURES, ("idle",), thr=0.80, need=2, cool=2.0, need_map={"circle": 3})
    assert gd.step(0.2, one_hot(GESTURES, "circle")) is None
    assert gd.step(0.4, one_hot(GESTURES, "circle")) is None
    assert gd.step(0.6, one_hot(GESTURES, "circle", prob=0.79)) is None  # below thr resets
    assert gd.step(0.8, one_hot(GESTURES, "circle")) is None
    assert gd.step(1.0, one_hot(GESTURES, "circle")) is None
    hit = gd.step(1.2, one_hot(GESTURES, "circle"))
    assert hit is not None and hit[0] == "circle"


def test_circle_need_three_leaves_other_gestures_unchanged():
    for lab in ("wave", "shake", "knock", "tilt"):
        gd = Detector(GESTURES, ("idle",), thr=0.80, need=2, cool=2.0, need_map={"circle": 3})
        assert gd.step(0.2, one_hot(GESTURES, lab)) is None
        hit = gd.step(0.4, one_hot(GESTURES, lab))
        assert hit is not None and hit[0] == lab, f"{lab} should still trigger on 2nd run"


def test_circle_need_three_leaves_words_unchanged():
    for lab in ("on", "off", "stop", "go"):
        wd = Detector(WORDS, ("_unknown", "_silence"), thr=0.80, need=2, cool=1.0)
        assert wd.step(0.2, one_hot(WORDS, lab)) is None
        hit = wd.step(0.4, one_hot(WORDS, lab))
        assert hit is not None and hit[0] == lab, f"word {lab} should still trigger on 2nd run"


def test_cooldown_and_door_rules_unchanged():
    gd = Detector(GESTURES, ("idle",), thr=0.80, need=2, cool=2.0, need_map={"circle": 3})
    assert gd.step(0.2, one_hot(GESTURES, "circle")) is None
    assert gd.step(0.4, one_hot(GESTURES, "circle")) is None
    assert gd.step(0.6, one_hot(GESTURES, "circle"))[0] == "circle"
    # During cooldown (<2.0 s after t=0.6), even 3 consecutive runs must be suppressed
    assert gd.step(1.2, one_hot(GESTURES, "circle")) is None
    assert gd.step(1.4, one_hot(GESTURES, "circle")) is None
    assert gd.step(1.6, one_hot(GESTURES, "circle")) is None
    # After cooldown (>=2.0 s), 3rd run fires again
    assert gd.step(2.6, one_hot(GESTURES, "circle"))[0] == "circle"

    door = Door(awake=6.0)
    assert door.on_event(1.0, "gesture", "circle") is None  # asleep
    assert door.on_event(2.0, "gesture", "wave") == "visitor"
    assert door.on_event(3.0, "gesture", "circle") == "message"
    assert door.on_event(4.0, "word", "go") is None  # back asleep after one command


def test_defaults_preserve_baseline():
    assert DEFAULTS["circle_need"] == 0
    assert DEFAULTS["word_hop"] == 10 and DEFAULTS["word_thr"] == 0.80 and DEFAULTS["word_need"] == 2 and DEFAULTS["word_cool"] == 1.0
    assert DEFAULTS["gest_hop"] == 10 and DEFAULTS["gest_thr"] == 0.80 and DEFAULTS["gest_need"] == 2 and DEFAULTS["gest_cool"] == 2.0
    assert DEFAULTS["awake"] == 6.0


if __name__ == "__main__":
    tests = [v for k, v in list(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"All {len(tests)} regression tests passed.")
