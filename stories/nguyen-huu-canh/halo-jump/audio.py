"""Synthesises the whole soundtrack with numpy, so no third-party recordings are needed.
blender -b --factory-startup -P audio.py -- <output folder>

Dialogue: voice/<name>.wav (16-bit) is used when present. Otherwise macOS `say` makes a scratch voice,
and on other systems the line is left out.
"""
import shutil
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from timeline import ALTIMETER, CANOPY_FRAME, EXPLOSIONS, FPS, GREEN_FRAME, TOTAL, VOICE, start  # noqa: E402

SR = 48000
N = TOTAL * SR // FPS
T = np.arange(N) / SR
rng = np.random.default_rng(1)


def band(x, lo, hi):
    """Zero-phase band-pass with soft edges."""
    f = np.fft.rfftfreq(len(x), 1 / SR)
    g = 1 / (1 + (f / hi) ** 6)
    if lo:
        g = g / (1 + (lo / np.maximum(f, 1e-6)) ** 6)
    return np.fft.irfft(np.fft.rfft(x) * g, len(x))


def noise(lo, hi, n=N):
    x = band(rng.standard_normal(n), lo, hi)
    return x / np.std(x)


def env(*points):
    """Gain curve through (seconds, gain) points."""
    t, g = zip(*points)
    return np.interp(T, t, g)


def slow(rate, lo, hi):
    """Slow random wobble between lo and hi."""
    k = int(N / SR * rate) + 3
    return np.interp(T * rate, np.arange(k), rng.uniform(lo, hi, k))


def put(bus, x, at, gain=1.0):
    i = int(at * SR)
    x = x[:max(0, N - i)]
    bus[i:i + len(x)] += x * gain


def thump(f0, f1, length, grit=.3):
    n = int(length * SR)
    t = np.arange(n) / SR
    f = f1 + (f0 - f1) * np.exp(-t * 14)
    body = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 5 / length)
    return body + noise(40, 900, n) * np.exp(-t * 9 / length) * grit


def tone(freq, length):
    n = int(length * SR)
    t = np.arange(n) / SR
    return np.sin(2 * np.pi * freq * t) * np.minimum(1, np.minimum(t, length - t) * 200)


def load_voice(name, text, work):
    src = HERE / "voice" / f"{name}.wav"
    if not src.exists():
        if not shutil.which("say"):
            return None
        src = work / f"{name}.wav"
        r = subprocess.run(["say", "-v", "Linh", "-r", "215", "--file-format=WAVE", "--data-format=LEI16@48000",
                            "-o", str(src), text], capture_output=True)
        if r.returncode:
            return None
    with wave.open(str(src)) as w:
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(float) / 32768
        x = x.reshape(-1, w.getnchannels()).mean(1)
        sr = w.getframerate()
    x = np.interp(np.arange(0, len(x), sr / SR), np.arange(len(x)), x)
    return x / (np.abs(x).max() + 1e-9)


def main():
    work = Path(sys.argv[sys.argv.index("--") + 1])
    work.mkdir(parents=True, exist_ok=True)
    s = {k: start(k) for k in ("sh020", "sh030", "sh040", "sh050", "sh060", "sh070", "sh080", "sh090")}
    end = TOTAL / FPS
    opening = s["sh030"] + 2.0
    left, right = np.zeros(N), np.zeros(N)

    def add(x, pan=0.0):
        left[:] += x * (1 - max(0, pan))
        right[:] += x * (1 + min(0, pan))

    # Four propellers, six blades at about 1,020 rpm, slightly out of step with each other.
    prop = np.zeros(N)
    for k, f in enumerate((101.3, 102.0, 102.6, 101.7)):
        for h, a in ((.5, .35), (1, 1), (2, .5), (3, .28), (4, .14)):
            prop += a * np.sin(2 * np.pi * f * h * T + k * 1.9 + h)
    prop = prop / np.std(prop) * slow(3, .85, 1.1)
    turbine = noise(1400, 4200) * .10
    engine = env((0, 0), (1.5, .10), (s["sh020"], .30), (s["sh020"] + .1, .62), (s["sh030"] - .02, .62),
                 (s["sh030"], .34), (opening, .36), (opening + 2, .50), (s["sh050"] - .02, .50), (s["sh050"], .62),
                 (s["sh050"] + 1.2, .30), (s["sh060"], .03), (s["sh060"] + 1, 0))
    add((prop * .5 + noise(60, 420) * .45 + turbine) * engine * .30)

    wind = env((0, 0), (s["sh020"], .08), (s["sh030"] - .02, .16), (s["sh030"], .03), (opening, .06),
               (opening + 2.5, .50), (s["sh050"] - .02, .55), (s["sh050"], .80), (s["sh060"] - .02, .85), (s["sh060"], .80),
               (s["sh070"], .78), (s["sh070"] + .02, .50), (s["sh080"], .55), (s["sh080"] + .02, .85),
               (s["sh080"] + CANOPY_FRAME / FPS, .9), (s["sh080"] + CANOPY_FRAME / FPS + .5, .20),
               (s["sh090"], .17), (end - .8, .17), (end, 0))
    for pan in (-.7, .7):
        gust = noise(90, 620) * slow(5, .55, 1.15) + noise(700, 3800) * slow(8, .10, .42)
        add(gust * wind * .22, pan)

    fx = np.zeros(N)
    # Ramp: hydraulic whine and a clunk at each end.
    n = int(3.4 * SR)
    t = np.arange(n) / SR
    whine = (np.sin(2 * np.pi * np.cumsum(330 + 50 * np.minimum(1, t)) / SR) * .5 + noise(300, 1500, n) * .25)
    put(fx, whine * np.minimum(1, np.minimum(t * 4, (3.4 - t) * 4)), opening, .10)
    put(fx, thump(150, 60, .5), opening, .40)
    put(fx, thump(120, 45, .6), opening + 3.4, .45)
    green = s["sh040"] + GREEN_FRAME / FPS
    for k in range(3):
        put(fx, tone(1180, .12), green + k * .17, .14)
    for k in range(8):
        put(fx, thump(130, 70, .16, .5), green + .45 + k * .21, .20)
    # Breathing in the mask.
    for k in range(6):
        at = s["sh060"] + .7 + k * 2.15
        if at > s["sh080"] - 1:
            break
        for off, length, lo, hi, g in ((0, .85, 900, 3600, .085), (1.02, .75, 350, 1500, .11)):
            m = int(length * SR)
            put(fx, noise(lo, hi, m) * np.sin(np.linspace(0, np.pi, m)) ** 1.4, at + off, g)
    hi, lo, last = ALTIMETER
    for value in range(hi // 100 * 100, lo - 1, -100):
        at = s["sh070"] + (hi - value) / (hi - lo) * (last - 1) / FPS
        put(fx, tone(1560, .09) if value > lo else tone(2080, .5), at, .17)
    # Canopy: rustle, then the snap.
    fill = s["sh080"] + CANOPY_FRAME / FPS
    m = int(.75 * SR)
    put(fx, noise(500, 5200, m) * np.linspace(.1, 1, m) ** 2 * (1 + .6 * np.sin(np.arange(m) / SR * 150)), fill - .72, .16)
    put(fx, thump(170, 42, 1.1, .8), fill, .95)
    put(fx, thump(90, 50, .5, .9), fill + .32, .35)
    # Distant blasts. Sound is brought close to the picture for clarity.
    for k, (_, _, size, f) in enumerate(EXPLOSIONS):
        put(fx, band(thump(70, 26, 2.4, 1.0), 0, 260), s["sh090"] + f / FPS + .45, .022 * size)
    for at in (s["sh020"] + 2.2, s["sh020"] + 4.1, s["sh060"] + 3.0, s["sh060"] + 6.2):
        put(fx, band(thump(55, 24, 2.6, .9), 0, 130), at, .30)
    for k in range(18):
        put(fx, band(thump(240, 110, .11, 1.2), 80, 1100), s["sh090"] + .5 + k * .115 + (k // 6) * .6, .05)
    add(fx)

    # Score: a low drone that thickens, a pulse under the jump, a fifth that opens with the canopy.
    def pad(freqs, g):
        x = np.zeros(N)
        for f in freqs:
            for d in (-.35, .0, .4):
                x += np.sin(2 * np.pi * (f + d) * T + f) + .35 * np.sin(4 * np.pi * (f + d) * T)
        return x / np.std(x) * g
    add(pad((36.7, 73.4, 110.0), env((0, 0), (2.5, .05), (s["sh030"], .035), (s["sh040"], .05), (green, .09),
                                     (s["sh060"], .08), (s["sh070"], .10), (fill, .12), (fill + .1, .05), (end - 1, .07), (end, 0))))
    add(pad((146.8, 174.6), env((0, 0), (s["sh060"], 0), (s["sh060"] + 4, .030), (s["sh070"], .035), (fill, .04), (fill + .3, 0), (end, 0))), -.3)
    add(pad((146.8, 220.0, 293.7), env((0, 0), (fill, 0), (fill + 2.5, .042), (end - 1, .05), (end, 0))), .3)
    at = s["sh030"] + .5
    while at < fill - .5:
        put(left, thump(62, 40, .30, .05), at, .24)
        put(right, thump(62, 40, .30, .05), at, .24)
        at += 1.0 if at < green else .75 if at < s["sh070"] else .5

    duck = np.ones(N)
    talk = np.zeros(N)
    for name, when, _, text in VOICE:
        v = load_voice(name, text, work)
        if v is None:
            print("VOICE missing:", name)
            continue
        v = np.tanh(band(v, 280, 3300) * 3.2)
        room = np.concatenate([v, np.zeros(int(.25 * SR))])
        for d, g in ((.031, .28), (.067, .18), (.113, .10)):
            k = int(d * SR)
            room[k:k + len(v)] += v * g
        put(talk, room, when, .46)
        i, j = int((when - .1) * SR), int((when + len(v) / SR + .15) * SR)
        duck[i:j] = .50
    k = int(.12 * SR)
    duck = np.convolve(duck, np.ones(k) / k, "same")
    out = np.stack([left * duck + talk, right * duck + talk], 1)
    out = np.tanh(out / np.percentile(np.abs(out), 99.9) * 1.05) * .89
    with wave.open(str(work / "mix.wav"), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((out * 32767).astype("<i2").tobytes())
    print("AUDIO", work / "mix.wav", round(len(out) / SR, 2), "s")


main()
