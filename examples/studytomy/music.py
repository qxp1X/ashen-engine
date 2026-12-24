"""Original 55-second cinematic score for the Studytomy intro, synthesised with NumPy.

120 BPM in A minor, lifting to C major. Piano, bass and atmosphere first; electronic
pulses and strings at 7 s; percussion grows from 16 s; brass and drums crescendo to a
climax at 43 s; the music settles under the narration and ends on a three-note
signature (E, G, C) that rings out to 55 s. Writes music.wav (48 kHz stereo float).
"""
from pathlib import Path

import numpy as np
from scipy.signal import fftconvolve, butter, sosfilt
import soundfile as sf

R = 48000
LEN = 55.0
N = int(R * LEN)
BEAT = .5
HERE = Path(__file__).resolve().parent
rng = np.random.default_rng(7)
L = np.zeros(N)
Rt = np.zeros(N)


def hz(note):
    names = {"C": 0, "C#": 1, "D": 2, "D#": 3, "E": 4, "F": 5, "F#": 6, "G": 7, "G#": 8, "A": 9, "A#": 10, "B": 11}
    name, octave = note[:-1], int(note[-1])
    return 440 * 2 ** ((names[name] + 12 * (octave + 1) - 69) / 12)


def add(sig, t0, pan=0., gain=1.):
    i = int(t0 * R)
    if i >= N:
        return
    sig = sig[:N - i] * gain
    L[i:i + len(sig)] += sig * np.sqrt((1 - pan) / 2)
    Rt[i:i + len(sig)] += sig * np.sqrt((1 + pan) / 2)


def env(n, a, d, s=0., r=None):
    t = np.arange(n) / R
    e = np.minimum(t / max(a, 1e-4), 1) * (s + (1 - s) * np.exp(-np.maximum(t - a, 0) / max(d, 1e-4)))
    if r:
        e *= np.clip((n / R - t) / r, 0, 1)
    return e


def piano(note, t0, vel=.5, dur=3.5, pan=0.):
    n = int(dur * R)
    t = np.arange(n) / R
    f = hz(note)
    s = sum(np.sin(2 * np.pi * f * k * (1 + .0004 * k * k) * t) * np.exp(-t * (1.2 + .9 * k)) / k ** 1.4
            for k in range(1, 8))
    s *= np.minimum(t / .004, 1)
    add(s * vel * .5, t0, pan)


def saw(f, n, harmonics=14, detune=(0.,)):
    t = np.arange(n) / R
    out = np.zeros(n)
    for dt in detune:
        ff = f * (1 + dt)
        ph = rng.uniform(0, 2 * np.pi)
        for k in range(1, harmonics + 1):
            if ff * k > 16000:
                break
            out += np.sin(2 * np.pi * ff * k * t + ph * k) / k
    return out / len(detune)


def pad(notes, t0, dur, vel=.12, attack=1.2, harmonics=9, pan_spread=.6):
    n = int(dur * R)
    e = env(n, attack, 99, 1, r=min(1.2, dur * .4))
    for j, note in enumerate(notes):
        s = saw(hz(note), n, harmonics, (-.004, .0, .005))
        add(s * e * vel, t0, pan=pan_spread * (j / max(1, len(notes) - 1) * 2 - 1))


def brass(notes, t0, dur, vel=.14):
    n = int(dur * R)
    t = np.arange(n) / R
    bright = np.clip(t / .35, 0, 1)
    for j, note in enumerate(notes):
        f = hz(note)
        s = sum(np.sin(2 * np.pi * f * k * t + k) * (bright ** (k * .35)) / k ** 1.05 for k in range(1, 12) if f * k < 14000)
        add(s * env(n, .12, 99, 1, r=.35) * vel, t0, pan=(j - 1) * .35)


def bass(note, t0, dur, vel=.4):
    n = int(dur * R)
    t = np.arange(n) / R
    f = hz(note)
    s = np.sin(2 * np.pi * f * t) + .35 * np.sin(4 * np.pi * f * t) + .12 * np.sin(6 * np.pi * f * t)
    add(s * env(n, .02, 99, 1, r=.15) * vel, t0)


def pluck(note, t0, vel=.1, pan=0.):
    n = int(.35 * R)
    s = saw(hz(note), n, 10) * env(n, .003, .09)
    add(s * vel, t0, pan)


def kick(t0, vel=.8):
    n = int(.5 * R)
    t = np.arange(n) / R
    f = 45 + 95 * np.exp(-t * 28)
    s = np.sin(2 * np.pi * np.cumsum(f) / R) * np.exp(-t * 7)
    add(s * vel, t0)


def snare(t0, vel=.35):
    n = int(.3 * R)
    t = np.arange(n) / R
    noise = sosfilt(butter(2, [1200, 9000], "band", fs=R, output="sos"), rng.normal(size=n))
    s = noise * np.exp(-t * 18) * .8 + np.sin(2 * np.pi * 190 * t) * np.exp(-t * 25) * .5
    add(s * vel, t0, pan=.05)


def hat(t0, vel=.08, pan=.25):
    n = int(.08 * R)
    noise = sosfilt(butter(2, 7000, "high", fs=R, output="sos"), rng.normal(size=n))
    add(noise * np.exp(-np.arange(n) / R * 60) * vel, t0, pan)


def tom(t0, f=110, vel=.5):
    n = int(.5 * R)
    t = np.arange(n) / R
    s = np.sin(2 * np.pi * np.cumsum(f * (1 + .6 * np.exp(-t * 20))) / R) * np.exp(-t * 6)
    add(s * vel, t0)


def swell(t0, dur, vel=.25, lo=300, hi=9000):
    n = int(dur * R)
    noise = rng.normal(size=n)
    out = np.zeros(n)
    blocks = 24
    for b in range(blocks):
        a, z = b * n // blocks, (b + 1) * n // blocks
        fc = lo * (hi / lo) ** (b / blocks)
        out[a:z] = sosfilt(butter(2, fc, "low", fs=R, output="sos"), noise[a:z])
    add(out * (np.arange(n) / n) ** 2.2 * vel, t0)


def crash(t0, vel=.4):
    n = int(3.0 * R)
    noise = sosfilt(butter(2, 3500, "high", fs=R, output="sos"), rng.normal(size=n))
    add(noise * np.exp(-np.arange(n) / R * 1.6) * vel, t0)


def bell(note, t0, vel=.35, dur=4.5, pan=0.):
    n = int(dur * R)
    t = np.arange(n) / R
    f = hz(note)
    s = (np.sin(2 * np.pi * f * t) + .45 * np.sin(2 * np.pi * f * 2.01 * t) * np.exp(-t * 2)
         + .25 * np.sin(2 * np.pi * f * 3.98 * t) * np.exp(-t * 3.5) + .12 * np.sin(2 * np.pi * f * 5.43 * t) * np.exp(-t * 6))
    add(s * np.exp(-t * .9) * np.minimum(t / .003, 1) * vel, t0, pan)


CHORDS = {"Am": ("A2", ["A3", "C4", "E4"]), "F": ("F2", ["F3", "A3", "C4"]),
          "C": ("C3", ["C4", "E4", "G4"]), "G": ("G2", ["G3", "B3", "D4"]), "Fsus": ("F2", ["F3", "G3", "C4"])}
ARP = {"Am": ["A4", "C5", "E5", "C5"], "F": ["F4", "A4", "C5", "A4"], "C": ["C5", "E5", "G5", "E5"],
       "G": ["G4", "B4", "D5", "B4"], "Fsus": ["F4", "G4", "C5", "G4"]}

# --- 0-7 s: drone, piano, atmosphere
bass("A1", 0, 7.4, .32)
swell(0, 7.0, .1, 200, 3000)
pad(["A3", "E4"], 0, 7.5, .05, attack=3.5, harmonics=6)
for t0, note, v in ((.4, "E5", .35), (1.6, "A4", .3), (2.4, "C5", .3), (3.6, "E5", .32), (4.4, "B4", .28),
                    (5.2, "C5", .3), (6.0, "E5", .34), (6.5, "A5", .3)):
    piano(note, t0, v, pan=-.2 + .1 * (t0 % 4))

# --- 7-36 s: progression with pulses, strings and growing percussion
prog = ["Am", "F", "C", "G"] * 4 + ["Am", "F", "C", "G", "Am", "F", "Fsus", "G"]
t = 7.0
for i, ch in enumerate(prog):
    if t >= 36:
        break
    root, notes = CHORDS[ch]
    dur = min(2.0, 36 - t)
    bass(root, t, dur, .3 + .1 * (t > 16))
    pad(notes, t, dur + .4, .05 + .035 * min(1, (t - 7) / 18), attack=.8)
    for b in range(8):
        tb = t + b * .25
        if tb >= 36:
            break
        pluck(ARP[ch][b % 4], tb, .05 + .03 * min(1, (t - 7) / 10), pan=.4 * np.sin(b))
    if t >= 16:
        for b in range(4):
            kick(t + b * BEAT, .45 + .2 * (t > 26))
            hat(t + b * BEAT + .25, .05 + .03 * (t > 26))
    if t >= 26:
        snare(t + .5, .22)
        snare(t + 1.5, .22)
    if i % 2 == 0:
        piano(ARP[ch][2], t + .02, .22, pan=.3)
    t += 2.0

# --- 36-46 s: crescendo to the climax at 43 s
climb = ["Am", "F", "C", "G"]
t = 36.0
k = 0
while t < 43:
    ch = climb[k % 4]
    root, notes = CHORDS[ch]
    dur = min(2.0, 43 - t)
    lvl = (t - 36) / 7
    bass(root, t, dur, .42)
    pad(notes, t, dur + .3, .08 + .06 * lvl, attack=.3, harmonics=11)
    brass([n.replace("3", "4").replace("4", "4") for n in notes], t, dur, .07 + .1 * lvl)
    for b in range(int(dur / BEAT)):
        kick(t + b * BEAT, .65 + .2 * lvl)
        hat(t + b * BEAT + .25, .07 + .04 * lvl)
        if b % 2:
            snare(t + b * BEAT, .3 + .15 * lvl)
    for b in range(int(dur / .25)):
        pluck(ARP[ch][b % 4], t + b * .25, .07 + .03 * lvl, pan=.5 * np.sin(b * 1.3))
    t += 2.0
    k += 1
for j, tt in enumerate(np.arange(41.5, 43.0, .125)):
    tom(tt, 90 + 12 * (j % 4), .3 + .3 * j / 12)
swell(40.6, 2.4, .35, 400, 12000)
# Impact
kick(43.0, 1.0)
crash(43.0, .45)
brass(["C4", "E4", "G4", "C5"], 43.0, 3.4, .22)
pad(["C3", "G3", "C4", "E4", "G4"], 43.0, 4.2, .12, attack=.05, harmonics=12)
bass("C2", 43.0, 3.0, .5)
for b in range(1, 6):
    kick(43.0 + b * BEAT, .5 * (1 - b / 7))
    hat(43.0 + b * BEAT + .25, .05)

# --- 46-55 s: settle under the brand line, then the signature
pad(["F3", "A3", "C4"], 46.2, 3.6, .07, attack=.8)
bass("F2", 46.2, 3.4, .25)
pad(["G3", "B3", "D4"], 49.6, 3.0, .05, attack=1.0)
swell(48.9, 1.5, .12, 600, 8000)  # the light sweep
for t0, note in ((52.6, "E5"), (52.95, "G5"), (53.3, "C6")):
    bell(note, t0, .32, pan={"E5": -.2, "G5": .0, "C6": .2}[note])
    piano(note.replace("5", "4").replace("6", "5"), t0, .22)
pad(["C3", "G3", "C4", "E4"], 53.3, 1.7, .06, attack=.15)
bass("C2", 53.3, 1.7, .25)

mix = np.stack([L, Rt], axis=1)
# Hall reverb: decaying stereo noise impulse response.
ir_n = int(2.6 * R)
tt = np.arange(ir_n) / R
ir = rng.normal(size=(ir_n, 2)) * np.exp(-tt * 2.6)[:, None]
ir = sosfilt(butter(1, 6000, "low", fs=R, output="sos"), ir, axis=0)
ir /= np.sqrt((ir ** 2).sum(axis=0))
wet = np.stack([fftconvolve(mix[:, c], ir[:, c])[:N] for c in range(2)], axis=1)
mix = mix * .8 + wet * .55
fade = np.clip((LEN - np.arange(N) / R) / 1.6, 0, 1) ** 1.5
mix *= fade[:, None]
mix /= np.abs(mix).max() / .7
sf.write(HERE / "music.wav", mix.astype(np.float32), R, subtype="FLOAT")
print("music.wav", mix.shape, float(np.abs(mix).max()))
