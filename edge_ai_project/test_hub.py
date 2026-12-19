"""Focused tests for hub replies, DND behaviour, and live Assignment 1 integration."""
import json
import os
import time
import requests

os.environ["HUB_LM"] = "none"
from hub.reply import make_reply

A1_URL = "http://127.0.0.1:8001"
HUB_URL = "http://127.0.0.1:8000"


def wait_up(url, timeout=15.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            r = requests.get(url, timeout=2)
            if r.status_code == 200:
                return r.json()
        except Exception:
            time.sleep(0.3)
    raise RuntimeError(f"Service at {url} did not come up within {timeout}s")


def run_all():
    results = {"templates": {}, "a1_health": None, "a1_predict": None, "hub_health": None, "hub_start": None, "dnd_sequence": [], "passed": True}

    # 1. Unit tests on hub/reply.py templates
    for key in ("visitor", "ring", "message", "cancel", "urgent", "dnd_on", "dnd_off", "held_ring", "held_message"):
        act = key.replace("held_", "") if key.startswith("held_") else ("dnd" if key.startswith("dnd_") else key)
        txt_ok, src, _ = make_reply(act, "test", 42.5, 3, key if key in ("dnd_on", "dnd_off", "held_ring", "held_message") else None)
        txt_low, _, _ = make_reply(act, "test", 8.2, 1, key if key in ("dnd_on", "dnd_off", "held_ring", "held_message") else None)
        txt_na, _, _ = make_reply(act, "test", None, 2, key if key in ("dnd_on", "dnd_off", "held_ring", "held_message") else None)
        assert src == "template", f"expected template, got {src}"
        assert "42.5 days" in txt_ok and "3 visitors" in txt_ok, txt_ok
        assert "Charge soon" in txt_low and "1 visitor" in txt_low and "1 visitors" not in txt_low, txt_low
        assert "unavailable" in txt_na.lower() and "2 visitors" in txt_na, txt_na
        if key == "urgent":
            assert "not verified as an emergency" in txt_ok.lower(), txt_ok
        results["templates"][key] = {"normal": txt_ok, "low": txt_low, "unavailable": txt_na}

    assert results["templates"]["held_ring"]["normal"] != results["templates"]["held_message"]["normal"]
    assert "ring" in results["templates"]["held_ring"]["normal"].lower()
    assert "message" in results["templates"]["held_message"]["normal"].lower()
    print("PASS reply template unit tests")

    # 2. Live Assignment 1 health + predict
    a1h = wait_up(f"{A1_URL}/health")
    results["a1_health"] = a1h
    assert a1h.get("team") in (2, "2", "02", "team_02") or "02" in json.dumps(a1h) or "2" in json.dumps(a1h), a1h
    sample_reading = {"battery_v": 3.7, "temp_c": 28.0, "rings_per_day": 12, "wifi_rssi_dbm": -60, "age_months": 8}
    r = requests.post(f"{A1_URL}/predict", json=sample_reading, timeout=5)
    r.raise_for_status()
    a1p = r.json()
    results["a1_predict"] = a1p
    assert isinstance(a1p.get("days_left"), (int, float)) and a1p["days_left"] >= 0, a1p
    print(f"PASS A1 server /health={a1h} /predict days_left={a1p['days_left']}")

    # 3. Live Hub health + start + DND sequence
    hh = wait_up(f"{HUB_URL}/health")
    results["hub_health"] = hh
    assert hh.get("a1") == A1_URL, f"expected real A1 URL {A1_URL}, got {hh}"
    r = requests.post(f"{HUB_URL}/start", json={"team": 2, "status": sample_reading, "seconds": 300}, timeout=5)
    r.raise_for_status()
    hs = r.json()
    results["hub_start"] = hs
    assert hs.get("battery_ok") is True, hs

    seq = [
        ("visitor", "gesture:wave", True, False),
        ("dnd", "gesture:tilt", False, True),
        ("ring", "word:go", False, True),
        ("message", "gesture:circle", False, True),
        ("urgent", "gesture:shake", True, True),   # urgent MUST get through during DND!
        ("dnd", "gesture:tilt", False, False),
        ("ring", "word:go", True, False),
    ]
    for i, (act, cause, exp_notified, exp_dnd) in enumerate(seq):
        r = requests.post(f"{HUB_URL}/event", json={"team": 2, "t": float(i + 1), "action": act, "cause": cause}, timeout=5)
        r.raise_for_status()
        rep = r.json()
        assert rep["notified"] is exp_notified, f"{act}: notified={rep['notified']} expected {exp_notified}"
        assert rep["dnd"] is exp_dnd, f"{act}: dnd={rep['dnd']} expected {exp_dnd}"
        assert rep["battery_source"] == f"A1 server {A1_URL}", rep
        assert rep["reply_source"] == "template", rep
        assert rep["days_left"] is not None, rep
        results["dnd_sequence"].append({"action": act, "cause": cause, **rep})

    assert "ring held" in results["dnd_sequence"][2]["reply"].lower()
    assert "message request held" in results["dnd_sequence"][3]["reply"].lower()
    assert "not verified as an emergency" in results["dnd_sequence"][4]["reply"].lower()
    print("PASS live Hub + A1 + DND sequence tests")

    out_path = os.path.join(os.path.dirname(__file__), "hub_integration_test.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    run_all()
