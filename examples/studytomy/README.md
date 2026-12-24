# Studytomy intro: The Moment Understanding Begins

A 55-second cinematic brand intro rendered with Ashen on Linux: a question assembles from particles, a flight through a universe of knowledge, a mechanical book that brings ideas to life, personalised learning paths, a brain sculpture of thousands of components, and an animated logo reveal. The brand files are not included. Supply the client's logo yourself.

| File | What it makes |
| --- | --- |
| `studytomy_intro.py` | The six 3D scenes as an Ashen Python shot, with SKY, SURFACE and POST hooks (Metal syntax, also translated for Linux) |
| `produce.py` | Renders the shot, adds the titles, the light bursts between scenes and the logo reveal, and writes a silent H.264 film |
| `tts.py` | British English narration with Kokoro-82M (voice `bf_emma`) through kokoro-onnx |
| `music.py` | The original 120 BPM score, synthesised with NumPy |
| `mix.py` | Ducks the score under the narration, masters to −16 LUFS and writes captions |

## Build

```sh
./run.sh setup                                   # Linux renderer and its pinned runtime
cd examples/studytomy
python3 -m venv .tts && .tts/bin/pip install kokoro-onnx==0.6.1 soundfile pyloudnorm scipy
mkdir -p models fonts
curl -L -o models/kokoro-v1.0.onnx https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx
curl -L -o models/voices-v1.0.bin https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin
# Put Inter-SemiBold.otf (SIL OFL) in fonts/ and the full logo as Logo.jpg here.
.tts/bin/python tts.py && .tts/bin/python music.py && .tts/bin/python mix.py
../../.venv-linux/bin/python -I -B produce.py --size 4k --samples 2 --blur 2 --out film.mp4
ffmpeg -i film.mp4 -i mix.wav -map 0:v -map 1:a -c:v libx264 -crf 17 -preset slow -pix_fmt yuv420p \
       -c:a aac -b:a 256k -movflags +faststart studytomy-intro-4k.mp4
```

Preview one moment with `./run.sh shot examples/studytomy/studytomy_intro.py --at 43`. On a 4-core CPU without a GPU the 4K render with two motion-blur subframes per frame takes about an hour split over two workers (`--start` and `--end`).
