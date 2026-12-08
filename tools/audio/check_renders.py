"""Meter the rendered PCM and recover event times from isolated waveforms."""
import argparse
import json
import re
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import ndimage, signal

SCENES = ("idle", "bft4", "bft5", "brake", "chisels")


def db(x):
    return 10 * np.log10(np.maximum(x, 1e-16))


def spectrum(x, rate):
    f, ps = signal.welch(np.mean(x, axis=1), rate, nperseg=8192)
    low = (f >= 20) & (f < 180)
    qs = np.interp([.1, .5, .9], np.cumsum(ps[low]) / sum(ps[low]), f[low])
    return {"bass_hz": qs.round(1).tolist(), "rms_dbfs": round(float(db(np.mean(x**2))), 2)}


def safety(path):
    meter = subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-nostats", "-i", str(path),
                            "-af", "ebur128=peak=true", "-f", "null", "-"], capture_output=True, check=True, text=True)
    summary = meter.stderr.rsplit("Summary:", 1)[1]
    level = float(re.search(r"I:\s+([-\d.]+) LUFS", summary)[1])
    peak = float(re.search(r"Peak:\s+([-\d.]+) dBFS", summary)[1])
    x, fs = sf.read(path, always_2d=True)
    assert x.shape == (fs * 20, 2)
    # At each ear compare the highest 4x oversampled peak in 20 ms to the preceding second's RMS.
    # During the first second the reference is that first second's RMS, to avoid dividing by startup silence.
    size = fs // 50
    blocks = np.mean(x.reshape(-1, size, 2)**2, axis=1)
    bed = np.array([np.mean(blocks[max(0, i-50):max(50, i)], axis=0) for i in range(len(blocks))])
    hi_res = signal.resample_poly(x, 4, 1, axis=0, window=("kaiser", 8.6))
    burst = np.max(np.abs(hi_res.reshape(-1, size*4, 2)), axis=1)
    rise = db(burst ** 2) - db(bed)
    i, _ = np.unravel_index(np.argmax(rise), rise.shape)
    return {"i_lufs": level, "peak_dbtp": peak, "crest_db": round(float(rise.max()), 2),
            "crest_at_s": i / 50, "startup_first_20ms_peak_dbfs": round(float(db(burst[0].max() ** 2)), 1),
            **spectrum(x, fs)}


def repeating(path, event, smooth_s, spacing_s, height, attack, tolerance):
    data = json.loads(path.with_suffix(".json").read_text())
    x, fs = sf.read(path)
    block = fs // 300
    rms = np.sqrt(np.maximum(0, ndimage.gaussian_filter1d(
        np.max(x*x, axis=1).reshape(-1, block).mean(axis=1), smooth_s*300)))
    times = signal.find_peaks(rms, distance=round(spacing_s*300), prominence=height*rms.max(),
                              height=height*rms.max())[0] / 300
    events = np.array(data["events"][event])
    # Peaks whose attacks land beyond the WAV boundary cannot be measured.
    expected = events[events + attack < len(x)/fs - .03]
    if len(expected) != len(times):
        raise ValueError(f"{event}: waveform has {len(times)} peaks for {len(expected)} complete events: {times}")
    delay = times - expected
    if max(abs(delay - np.median(delay))) > tolerance:
        raise ValueError(f"{event}: inconsistent waveform alignment {delay}")
    periods = np.diff(times)
    return {"events": len(times), "scheduled": len(events), "waveform_delay_ms": round(1000*np.median(delay), 1),
            "waveform_period_range_s": [round(float(periods.min()), 4), round(float(periods.max()), 4)],
            "waveform_mean_hz": round(float(1 / periods.mean()), 3),
            "expected_mean_hz": round(float(1 / np.diff(expected).mean()), 3),
            "max_period_error_ms": round(float(np.max(np.abs(periods-np.diff(expected))) * 1000), 2)}


def run(directory):
    mixes = {k: safety(directory / (k+".wav")) for k in SCENES}
    maximum = {k: safety(directory / (k+"-max.wav")) for k in SCENES}
    for k, record in mixes.items():
        assert abs(record["i_lufs"] + 23) <= 2, (k, record)
    for record in [*mixes.values(), *maximum.values()]:
        assert record["peak_dbtp"] <= -3 and record["crest_db"] <= 12.0, record
    rhythm = {}
    for stem, event, smooth, spacing, height, attack, tolerance in [
        ("bft4-cap-cap", "cap", .002, .075, .05, .022, .01),
        ("bft4-lantern-drive", "gearS", .002, .13, .05, .021, .01),
        ("bft4-lower-drive", "cam", .002, .095, .05, .021, .01),
        ("bft4-sails-river", "sail", .04, 1, .12, .277, .04),
        ("chisels-impacts-tub", "chisel", .003, .64, .18, .04, .025),
    ]:
        rhythm[event] = repeating(directory / (stem+".wav"), event, smooth, spacing, height, attack, tolerance)
    detail = {}
    for key in ["bft4-stone-bed", "bft4-stone-far"]:
        x, fs = sf.read(directory / (key+".wav")); detail[key] = spectrum(x, fs)
    assert abs(detail["bft4-stone-bed"]["bass_hz"][1]-73.3) < 8, detail
    assert detail["bft4-stone-bed"]["rms_dbfs"] > detail["bft4-stone-far"]["rms_dbfs"]+12, detail
    brake = json.loads((directory / "brake.json").read_text())
    stop = next(r["t"] for r in brake["trace"] if r["t"] > 2 and r["rpm"] == 0)
    friction, fs = sf.read(directory / "brake-brake-cap.wav")
    tail = float(np.max(np.abs(friction[round((stop + 1)*fs):])))
    assert tail < 2/32768, (stop, tail)
    assert not json.loads((directory / "idle.json").read_text())["events"]
    result = {"mixes": mixes, "full_volume": maximum, "rhythm": rhythm, "stones": detail,
              "brake_stop_s": stop, "brake_tail_peak_dbfs": float(db(tail**2))}
    (directory / "gate.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("renders", type=Path)
    run(parser.parse_args().renders)
