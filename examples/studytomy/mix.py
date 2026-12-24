"""Mix narration over the score, duck the music under speech and master to -16 LUFS."""
import json
from pathlib import Path
import numpy as np
import pyloudnorm as pyln
import soundfile as sf
from scipy.signal import resample_poly, butter, sosfilt

HERE = Path(__file__).resolve().parent
R = 48000
music, r = sf.read(HERE / "music.wav")
assert r == R
N = len(music)
vo = np.zeros(N)
lines = json.loads((HERE / "vo/lines.json").read_text())
for line in lines:
    a, rate = sf.read(HERE / "vo" / f"{line['name']}.wav")
    a = resample_poly(a, R, rate) if rate != R else a
    a = sosfilt(butter(2, 80, "high", fs=R, output="sos"), a)
    i = int(line["at"] * R)
    vo[i:i + len(a)] += a[:N - i]
vo /= np.abs(vo).max() / .85
# Gentle compression on the voice.
envv = np.sqrt(np.convolve(vo ** 2, np.ones(480) / 480, "same"))
gain = np.where(envv > .25, (.25 / np.maximum(envv, 1e-9)) ** .4, 1)
vo *= gain
# Duck the score while the narrator speaks (about -8 dB), with smooth attack and release.
speech = np.convolve((envv > .02).astype(float), np.ones(int(.35 * R)) / int(.35 * R), "same")
duck = 1 - .6 * np.clip(speech * 1.6, 0, 1)
mixed = music * duck[:, None] * .55 + vo[:, None] * 1.0
meter = pyln.Meter(R)
loud = meter.integrated_loudness(mixed)
mixed *= 10 ** ((-16 - loud) / 20)
# True-peak safety: 4x oversampled peak below -1.2 dBTP via a soft knee limiter.
peak = np.abs(resample_poly(mixed, 4, 1, axis=0)).max()
ceiling = 10 ** (-1.2 / 20)
if peak > ceiling:
    knee = .7 * ceiling
    over = np.abs(mixed) > knee
    mixed[over] = np.sign(mixed[over]) * (knee + (ceiling - knee) * np.tanh((np.abs(mixed[over]) - knee) / (ceiling - knee)))
loud = meter.integrated_loudness(mixed)
mixed *= 10 ** ((-16 - loud) / 20)
peak = 20 * np.log10(np.abs(resample_poly(mixed, 4, 1, axis=0)).max())
sf.write(HERE / "mix.wav", mixed.astype(np.float32), R, subtype="FLOAT")
print(f"integrated {meter.integrated_loudness(mixed):.2f} LUFS, true peak {peak:.2f} dBTP")


def stamp(x):
    ms = int(round(x * 1000))
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


captions = {"brand": "Studytomy. Epitome of E-Tutoring.",
            "pace": "With AI-assisted learning and expert teacher guidance, every student can learn at their own pace."}
srt = []
for k, line in enumerate(lines, 1):
    srt.append(f"{k}\n{stamp(line['at'])} --> {stamp(line['at'] + line['seconds'] + .25)}\n{captions.get(line['name'], line['text'])}\n")
(HERE / "studytomy-intro.srt").write_text("\n".join(srt))
