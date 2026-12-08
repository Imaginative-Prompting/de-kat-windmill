"""Build the mono PCM sample bank from measured windows and pinned CC0 recordings."""
import argparse
import hashlib
import re
import subprocess
import urllib.request
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import ndimage, signal

RATE = 24000
# Sound page, Freesound HQ preview stem and SHA-256 of that exact preview.
SOURCES = {
    "creak": ("claretcanelon", "346140_1096807", "63c521d9b6a1c7a32323ea9f6f59cce2f2aed41f5c0b252e21bdbab611d9126a"),
    "thump": ("vibe_crc", "59319_333536", "d09631381f74e249a721463d816b0a6d9af8d54105a0e59dfee9ca96028a3128"),
    "rope": ("6polnic", "231438_2016452", "3beace17beb1b1a8bf67ecd1f70c9d2790cdd36b144fc994e5e93a31acccdd1f"),
    "wind": ("movingplaid", "165288_593444", "4b32d0470a329354b557842fc83ae926433a4e16acf7ff125d2ad855f503b818"),
}


def fetch(url):
    req = urllib.request.Request(url, headers={"User-Agent": "DeKatAudioResearch/1.0"})
    with urllib.request.urlopen(req, timeout=45) as response:
        return response.read()


def download(cache, key):
    author, stem, digest = SOURCES[key]
    number = stem.split("_")[0]
    page = cache / (key + ".html")
    if not page.exists():
        page.write_bytes(fetch(f"https://freesound.org/people/{author}/sounds/{number}/"))
    url = f"https://cdn.freesound.org/previews/{int(number) // 1000}/{stem}-hq.mp3"
    html = page.read_text()
    if url not in html or not re.search(r'href="https?://creativecommons.org/publicdomain/zero/1.0/"', html):
        raise ValueError(f"Missing CC0 declaration or mismatched preview for {key}")
    target = cache / (key + ".mp3")
    if not target.exists():
        data = fetch(url)
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Unexpected download for {key}")
        target.write_bytes(data)
    if hashlib.sha256(target.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Unexpected cached recording for {key}")
    return target


def excerpt(path, a, b):
    pcm = subprocess.check_output(["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(path),
                                   "-ss", str(a), "-t", str(b-a), "-ar", str(RATE), "-ac", "1",
                                   "-f", "f32le", "pipe:1"])
    return np.frombuffer(pcm, dtype="<f4").astype(float)


def band(x, lo, hi):
    filt = signal.butter(4, [lo, hi], fs=RATE, btype="bandpass", output="sos")
    return signal.sosfiltfilt(filt, x)


def stationary(x, seed):
    # Average the recording's PSD over time; independent phases discard speech and rhythmic content.
    hz, power = signal.welch(x, RATE, nperseg=1024)
    spectrum = np.sqrt(np.interp(np.fft.rfftfreq(len(x), 1 / RATE), hz, power))
    phases = np.random.default_rng(seed).uniform(-np.pi, np.pi, len(spectrum))
    y = np.fft.irfft(spectrum * np.exp(1j * phases), n=len(x))
    return y * np.std(x) / np.std(y)


def match_wind(x, ref):
    hz, src = signal.welch(x, RATE, nperseg=2048)
    _, dst = signal.welch(ref, RATE, nperseg=2048)
    correction = ndimage.gaussian_filter1d(np.log(np.maximum(dst, 1e-18) / np.maximum(src, 1e-18)), 3)
    gain = np.exp(.5 * np.interp(np.fft.rfftfreq(len(x), 1 / RATE), hz, correction))
    return np.fft.irfft(np.fft.rfft(x) * gain, n=len(x))


def loop(x, seconds):
    n = int(seconds * RATE)
    w = .5 - .5 * np.cos(np.pi * np.arange(n) / n)
    return np.r_[x[n:-n], x[-n:] * (1-w) + x[:n] * w]


def taper(x, attack, release):
    for end, duration in [(False, attack), (True, release)]:
        n = min(len(x) // 2, round(RATE * duration))
        ramp = np.sin(np.linspace(0, np.pi / 2, n)) ** 2
        if end:
            x[-n:] *= ramp[::-1]
        else:
            x[:n] *= ramp
    return x


def build(local, output):
    sources = local / "sources"
    sources.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    cc = {k: download(sources, k) for k in SOURCES}
    def field(ident, a, b):
        return excerpt(local / "tracks" / f"IMG_{ident}.wav", a, b)

    stone = field(2036, 6.60, 9.72)
    rumble = band(stone, 22, 172)
    # Balance the nearby runner's octave below 80 Hz against the full 2036 reference.
    # The short usable window is leaner here, and the near HRTF raises its upper bass.
    low = signal.sosfiltfilt(signal.butter(3, 83, fs=RATE, output="sos"), rumble)
    rumble = rumble + 1.32 * low
    grit = stationary(band(stone, 172, 4500), 36)
    sail = field(2039, 7.96, 8.60)
    air = stationary(band(sail, 65, 4200), 39)
    env = np.sqrt(ndimage.gaussian_filter1d(sail ** 2, RATE * .032))
    tap = stationary(band(field(2037, 5.02, 5.22), 90, 3800), 37)[:int(.065 * RATE)]
    wind = excerpt(cc["wind"], 34, 46)
    wind = band(match_wind(wind, field(2044, 1.20, 4.45)), 22, 7000)
    wind += .58 * signal.sosfiltfilt(signal.butter(3, 85, fs=RATE, output="sos"), wind)
    # The same rope recording supplies a short sail strain and a longer rubbed, looped brake texture.
    bank = {
        "runner": loop(rumble + grit, .24),
        "sail": taper(air * env, .17, .29),
        "tooth": taper(tap * np.exp(-np.arange(len(tap)) / (RATE * .014)), .0015, .025),
        "wind": loop(wind, .65),
        "creak": taper(band(excerpt(cc["creak"], 12.48, 13.16), 110, 3400), .055, .16),
        "thump": taper(band(excerpt(cc["thump"], 7.805, 8.43), 26, 4400), .003, .18),
        "rope": loop(band(excerpt(cc["rope"], 109.5, 112.85), 64, 2500), .23),
    }
    for name, x in bank.items():
        x = x - np.mean(x)
        sf.write(output / f"{name}.wav", x * (.83 / np.max(np.abs(x))), RATE, subtype="PCM_16")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("local", type=Path, help="analysis directory with tracks/ and sources/")
    parser.add_argument("output", type=Path, help="runtime audio directory")
    args = parser.parse_args()
    build(args.local, args.output)
