"""Extract the primary stereo track of every MOV and measure it without opening an audio device."""
import argparse
import hashlib
import json
import subprocess
import urllib.request
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf
from PIL import Image, ImageDraw
from scipy import ndimage, signal

VAD_URL = "https://raw.githubusercontent.com/SYSTRAN/faster-whisper/v1.2.1/faster_whisper/assets/silero_vad_v6.onnx"
VAD_SHA = "4cbf549b8326f60f80f2536d9eefeb450a9abe83365a098031c89719f1be17d2"
BANDS = [(20, 80), (80, 180), (180, 500), (500, 1800), (1800, 6000)]


def db(power):
    return 10 * np.log10(np.maximum(power, 1e-14))


def vad_session(path):
    if not path.exists():
        path.write_bytes(urllib.request.urlopen(VAD_URL, timeout=30).read())
    if hashlib.sha256(path.read_bytes()).hexdigest() != VAD_SHA:
        raise ValueError("Unexpected Silero weights")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


def speech_scores(stereo, rate, session):
    # Silero v6 uses a 32 ms window plus the preceding 4 ms of left context at 16 kHz.
    scores = []
    for channel in stereo.T:
        x = signal.resample_poly(channel, 16000, rate).astype("float32")
        blocks = np.pad(x, (0, -len(x) % 512)).reshape(-1, 512)
        left = np.pad(blocks[:-1, -64:], ((1, 0), (0, 0)))
        data = np.concatenate([left, blocks], axis=1)
        state = np.zeros((1, 1, 128), dtype="float32")
        scores.append(session.run(None, {"input": data, "h": state, "c": state})[0].ravel())
    return np.maximum.reduce(scores)


def intervals(mask, hop):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)
    return [[round(float(a * hop), 3), round(float(b * hop), 3)] for a, b in edges]


def spectrogram(path, freq, ts, power):
    width, height = 960, 280
    hz = np.geomspace(24, 10000, height)
    log_rows = np.array([np.interp(hz, freq, col) for col in power.T]).T
    img = Image.fromarray(np.uint8(255 * np.clip((db(log_rows[::-1]) + 98) / 60, 0, 1)))
    sheet = Image.new("RGB", (width + 70, height + 64), "white")
    sheet.paste(img.resize((width, height)), (60, 26))
    pen = ImageDraw.Draw(sheet)
    pen.text((60, 5), f"{path.stem}   mono  |  FFT 2048 Hann   |   black -98, white -38 dBFS/Hz", fill="black")
    for f in (25, 100, 500, 2000, 8000):
        y = 26 + height * (1 - np.log(f / 24) / np.log(10000 / 24))
        pen.text((4, y - 5), f"{f} Hz", fill="black")
    for t in np.linspace(0, ts[-1], 6):
        pen.text((min(width + 20, 60 + width * t / ts[-1]), height + 32), f"{t:.1f}s", fill="black")
    sheet.save(path)


def band_envelope(mono, rate, lo, hi, env_rate=100):
    filtered = signal.sosfilt(signal.butter(4, [lo, hi], btype="bandpass", fs=rate, output="sos"), mono)
    block = int(rate / env_rate)
    return db((filtered[:len(filtered) // block * block].reshape(-1, block) ** 2).mean(axis=1))


def repetitions(env, lo_s, hi_s):
    # Overlap-normalized Pearson correlation. A local maximum is evidence to examine, not an RPM reading.
    env = np.asarray(env)
    if len(env) < hi_s * 200:
        return []
    lags = np.arange(max(1, round(100 * lo_s)), round(100 * hi_s) + 1)
    vals = np.array([np.corrcoef(env[:-k], env[k:])[0, 1] for k in lags])
    peaks = signal.find_peaks(vals)[0]
    peaks = sorted(peaks, key=lambda i: -vals[i])[:4]
    return [[float(lags[i] / 100), round(float(vals[i]), 3)] for i in peaks]


def measure(wav, output, vad):
    stereo, rate = sf.read(wav, dtype="float32", always_2d=True)
    mono = np.mean(stereo, axis=1)
    freq, ts, power = signal.spectrogram(mono, rate, window="hann", nperseg=2048, noverlap=1024)
    spectrogram(output / "spectra" / f"{wav.stem}.png", freq, ts, power)
    f, ps = signal.welch(mono, rate, nperseg=8192)
    bin_hz = f[1]
    levels = [round(float(db(ps[(f >= a) & (f < b)].sum() * bin_hz)), 2) for a, b in BANDS]
    low = (f >= 20) & (f < 180)
    cdf = np.cumsum(ps[low]) / ps[low].sum()
    probs = speech_scores(stereo, rate, vad)
    # Guard from either channel, including 0.256 s before and after suspicious frames.
    clean = ndimage.maximum_filter1d(probs, 17) < 0.15
    grade = {f"{a}-{b}": repetitions(band_envelope(mono, rate, a, b), .7, 4)
             for a, b in [(30, 180), (180, 800), (800, 3200)]}
    windows = intervals(clean, .032)
    if windows:
        windows[-1][1] = min(windows[-1][1], round(len(mono) / rate, 3))
    envelope_peaks = {}
    for lo, hi in [(180, 800), (800, 3200)]:
        f_env, p_env = signal.periodogram(band_envelope(mono, rate, lo, hi), 100, window="hann")
        peaks = [i for i in signal.find_peaks(p_env)[0] if 2 <= f_env[i] <= 12]
        envelope_peaks[f"{lo}-{hi}"] = [round(float(f_env[i]), 2)
                                          for i in sorted(peaks, key=lambda i: -p_env[i])[:3]]
    item = dict(duration_s=round(len(mono) / rate, 3), rate=rate, channels=stereo.shape[1],
                rms_dbfs=round(float(db(np.mean(mono ** 2))), 2), band_dbfs=levels,
                low_quantiles_hz=[round(float(np.interp(q, cdf, f[low])), 1) for q in [.1, .5, .9]],
                vad_flag_pct=round(100 * float(np.mean(probs >= .5)), 1),
                low_speech_windows_s=windows, envelope_lags_s=grade, modulation_peaks_hz=envelope_peaks)
    return item


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    for directory in ("sources", "tracks", "spectra"):
        (args.output / directory).mkdir(exist_ok=True, parents=True)
    vad = vad_session(args.output / "sources/silero_vad_v6.onnx")
    report = {}
    for clip in sorted(args.capture.glob("*.mov")):
        wav = args.output / "tracks" / (clip.stem + ".wav")
        subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(clip),
                        "-map", "0:a:0", "-vn", "-c:a", "pcm_s16le", str(wav)], check=True)
        report[clip.stem] = measure(wav, args.output, vad)
    if not report:
        raise ValueError("No MOV files in capture directory")
    (args.output / "measurements.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
