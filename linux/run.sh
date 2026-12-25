#!/bin/bash
# Headless Linux renderer for Ashen. ./run.sh forwards here on Linux.
# Modified 2026-12-24 and 2026-12-25 by qxp1X, unofficial Linux work: help for the new settings and commands.
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1-}" in
    -h|--help|help)
        cat <<'HELP'
Ashen for Linux (headless OpenGL through EGL)

  ./run.sh setup                             Install locally and check the OpenGL device
  ./run.sh doctor                            Show the OpenGL device and test shadows
  ./run.sh photo                             Render the arch at full resolution
  ./run.sh full --fps 60 --format mp4        Render an eight-second flight
  ./run.sh full --fps 60 --no-pngs           Encode the flight while it is drawn, without PNGs
  ./run.sh preview                           Render a small draft
  ./run.sh compare OLD NEW                   Compare two folders under takes/
  ./run.sh encode takes/NAME                 Make an MP4 from a completed take
  ./run.sh flicker takes/NAME/film.mp4       Measure how much a movie flickers

Bridge modes include still, preview, photo, gate, crossing and full.
Use ./run.sh full --help for the available camera and output options.

  ./run.sh shot examples/observatory.py       Preview a trusted Python shot
  ./run.sh shot examples/observatory.py render --size 4k --fps 60
  ./run.sh shot examples/titles.py --at 4    Letters that stand in the scene
  ./run.sh agent guide                       JSON scene and command guide
  ./run.sh agent describe "how do I ..."     Ask in plain words
  ./run.sh agent preview start               Render a data-only scene
  ./run.sh agent preview examples/two-voices.json --at 3.6
                                             Focus on who speaks
  ./run.sh agent bring robot.glb             Bring in a 3D model with its pictures, bones and clips
  ./run.sh agent bring PICTURE               Turn a picture into a figure that walks, or a place
  ./run.sh agent sculpt smaug --start dragon Sculpt something. Needs a C++ compiler once
  ./run.sh agent serve                       Local MCP over stdio
  ./run.sh agent film FOLDER                 Make a film from a folder of pictures
  ASHEN_EDIT_LOG=takes/edits.jsonl ./run.sh agent preview start
                                             Also note what an edit changed, as a line of JSON.
                                             The file names scene objects and your graphics card

  ./run.sh core render meridian --output takes/meridian.png
  ./run.sh core sequence mobile --frames 24 --fps 24 --output takes/mobile
  ./run.sh script path/to/my_scene.py
  ./run.sh gallery shot "Take 1"
  ./run.sh gallery scene "Take 2" --film

ASHEN_RENDERER picks what draws: auto (default) uses a GPU if it can and Mesa llvmpipe
if not, gpu stops if there is no GPU, and software uses llvmpipe even with one.
On WSL2 auto and gpu ask for the Windows GPU.
ASHEN_GL_BACKEND=x11 uses an X display instead of EGL. ASHEN_EGL_DEVICE=N picks
an EGL device. ASHEN_FFMPEG=/path/to/ffmpeg replaces the bundled FFmpeg.
ASHEN_ENCODER picks the MP4 encoder: libx264, h264_nvenc, hevc_nvenc or auto, which
uses an NVIDIA card if a test encode works. Bridge movies and encode take --encoder too.
ASHEN_SPEECH=piper or espeak speaks dialogue lines through an engine you install yourself.
If something is missing, the message says what to run, how big it is and its licence.
ASHEN_THREADS=N sets how many threads sculpting uses. The default is all processors.
Use a new name for each take. Relative paths start at the checkout root. See LINUX.md.
HELP
        exit 0
        ;;
esac
if [[ "$(uname -s)" != "Linux" ]]; then
    echo "linux/run.sh runs on Linux. On a Mac use ./run.sh." >&2
    exit 1
fi
machine=$(uname -m)
case "$machine" in
    x86_64|amd64) binary=(--only-binary :all:) ;;
    aarch64|arm64)
        # moderngl and glcontext ship no aarch64 wheels. Build only those two from
        # their hash-pinned source releases. This needs a C compiler and Python headers.
        binary=(--only-binary pillow --only-binary numpy --only-binary scipy --only-binary imageio-ffmpeg) ;;
    *)
        echo "Ashen for Linux supports x86_64 and aarch64, not $machine." >&2
        exit 1 ;;
esac

env_dir=.venv-linux
python="$env_dir/bin/python"
if [[ ! -x "$python" ]] || ! cmp -s linux.lock "$env_dir/installed.lock"; then
    export PATH="$PATH:$HOME/.local/bin:$HOME/.cargo/bin"
    if ! command -v uv >/dev/null; then
        echo "Install uv from https://docs.astral.sh/uv/ and run this command again." >&2
        exit 1
    fi
    export UV_PYTHON_INSTALL_DIR="$PWD/.python"
    if [[ ! -x "$python" ]]; then
        if [[ -e "$env_dir" ]]; then
            echo "$env_dir is incomplete. Move it aside before retrying setup." >&2
            exit 1
        fi
        # A fixed uv release knows this exact Python even with an older host uv.
        uv tool run --from uv==0.14.0 uv venv --managed-python --python 3.14.11 "$env_dir"
    fi
    uv pip install --python "$python" "${binary[@]}" --require-hashes -r linux.lock
    cp linux.lock "$env_dir/installed.lock"
fi

mkdir -p .build takes
exec "$python" -I -B linux/main.py "$@"
