# Running Ashen on Linux

Linux renders headless through OpenGL and EGL. No display, desktop session or GPU is needed: on a server without a GPU, Mesa's llvmpipe rasteriser draws every frame on the CPU. A GPU with an EGL driver (NVIDIA, AMD or Intel) is used when present, and so is the Windows GPU under WSL2. The same `./run.sh` commands as on the Mac produce the same take folders: PNGs, an MP4, `settings.json` and `receipt.json`.

## Set up

You need x86_64 or aarch64 Linux with glibc 2.28 or newer, [uv](https://docs.astral.sh/uv/), internet access for the first launch and the Mesa EGL libraries:

```sh
sudo apt install libegl1 libgl1-mesa-dri          # Debian, Ubuntu
sudo dnf install mesa-libEGL mesa-dri-drivers      # Fedora
```

Then, from the repository root:

```sh
./run.sh setup
./run.sh photo
./run.sh full --fps 60
```

On Linux `./run.sh` hands over to [linux/run.sh](linux/run.sh). The launcher creates `.python/`, `.venv-linux/`, `.build/` and `takes/` locally. It installs CPython 3.14.11 and the hash-locked packages in [linux.lock](linux.lock): the versions pinned by the original Bridge kit (Pillow, NumPy, SciPy, ModernGL and glcontext) plus imageio-ffmpeg, which bundles the FFmpeg used for MP4 export. `./run.sh setup` and `./run.sh doctor` print the OpenGL device and render a small shadowed test scene. `./run.sh test` runs the Linux checks.

On aarch64 the launcher builds ModernGL and glcontext from their pinned source releases. Install a C/C++ toolchain and the OpenGL and X11 development headers first. On Debian or Ubuntu, run `sudo apt install build-essential libgl-dev libx11-dev`. The managed Python provides its own headers.

| Setting | Effect |
| --- | --- |
| `ASHEN_RENDERER=auto` | Default. Use a GPU if there is one, otherwise llvmpipe on the CPU |
| `ASHEN_RENDERER=gpu` | Stop with an explanation if only software rendering is available |
| `ASHEN_RENDERER=software` | Draw with llvmpipe, also on a machine with a GPU. Ignores `ASHEN_EGL_DEVICE` |
| `ASHEN_GL_BACKEND=x11` | Use the X display in `DISPLAY` instead of EGL. Works with all three modes |
| `ASHEN_EGL_DEVICE=1` | Pick another EGL device when a machine exposes several. They count from 0 |
| `ASHEN_FFMPEG=/usr/bin/ffmpeg` | Use your own FFmpeg (it needs libx264) |

`./run.sh doctor` prints the device, whether it is hardware or software, and the mode:

```text
OpenGL · llvmpipe (LLVM 21.1.8, 256 bits) · software · ASHEN_RENDERER=auto
```

A GPU and llvmpipe draw nearly the same picture, but not an identical one. Finish a film with the renderer you started with.

### WSL2

Ashen reaches the Windows GPU through Mesa's d3d12 driver and the libraries in `/usr/lib/wsl/lib`. No display is needed. Mesa does not try that driver by itself, so `auto` and `gpu` ask for it. If it does not start, `auto` draws with llvmpipe and prints the reason, and `gpu` stops. To draw on the CPU, set `ASHEN_RENDERER=software`. If you set `GALLIUM_DRIVER` or `LIBGL_ALWAYS_SOFTWARE` yourself, Ashen leaves the choice to you.

On a computer with two GPUs, choose one by part of its name:

```sh
MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA ./run.sh doctor
```

Starting on the Windows GPU can take ten seconds or more the first time. For a single small still, `ASHEN_RENDERER=software` is just as good.

This was tested with one GeForce RTX 5060. Native Linux with a GPU, AMD and Intel cards, and computers with two GPUs have not been tested with these settings.

### If something stops

| Message | What to do |
| --- | --- |
| `Could not load libEGL.so.1` or `libGL.so.1` | Install the package the message names |
| `EGL found no usable OpenGL driver` | Install `libgl1-mesa-dri` or `mesa-dri-drivers`, or your GPU vendor's driver |
| `Studio and Core scenes need OpenGL 4.1, but this device offers …` | Update the driver, or set `ASHEN_RENDERER=software` |
| `ASHEN_RENDERER=gpu, but OpenGL offers only llvmpipe` | Check the GPU driver and access to `/dev/dri/renderD*`. Unset `LIBGL_ALWAYS_SOFTWARE` and `GALLIUM_DRIVER` |
| `the Windows GPU is not available`, or `no Windows GPU:` after the device | Follow the reason after it. Usually WSL or the Windows GPU driver needs an update |
| `ASHEN_EGL_DEVICE=3 does not exist` | Choose a lower number. The message says how many devices there are |
| `Could not create an OpenGL context on the X display` | Check `DISPLAY`, or unset `ASHEN_GL_BACKEND` |

## Bridge

Every Bridge mode from the [Mac guide](MAC.md#bridge) works: `photo`, `gate`, `crossing`, `full`, `full --fps 60`, `still` and `preview`, with `--edit Lower.json`, `--format mp4|webm|both|png`, `./run.sh compare OLD NEW` and `./run.sh encode takes/NAME`.

Linux runs the original Reach passes and GLSL shaders from `Ashen Bridge/` through the original Core renderer, unchanged, so a Linux take shows the original OpenGL look rather than the Mac's Metal re-implementation. [linux/bridge.py](linux/bridge.py) adds the Mac fork's 60 fps frame plan, the four scene settings, the release checks, the resource audit and the receipt. Full-size modes draw 1920 × 1080 with eight jittered passes per frame. The original release refuses software rasterisers because its takes were matched to one GPU. The Linux launcher allows llvmpipe and records it in the receipt (`software_rasteriser`). Pass `--require-gpu` or set `ASHEN_RENDERER=gpu` to stop instead.

## Shots, agent scenes and Core

```sh
./run.sh shot examples/observatory.py board
./run.sh shot examples/observatory.py render --size 4k --fps 60
./run.sh agent preview start
./run.sh core render meridian --time 2.5 --output takes/meridian.png
./run.sh gallery scene "Take 2" --film
```

Python shots, the data-only agent and MCP server, Core scenes, `./run.sh script` and the gallery behave as described in [STUDIO.md](STUDIO.md) and [AGENTS.md](AGENTS.md). They render with [linux/core.glsl](linux/core.glsl), an OpenGL port of the Mac's `Core.metal` with the same clouds, stars, emission, tags, reflections and shader hooks. The Meridian House regression test checks that the mean absolute difference from the original rc6 render stays below 0.5 on an 8-bit channel scale. Movies are H.264 MP4 (High profile, BT.709, the Mac bit rates) or ProRes 422 with `--codec prores`, written by FFmpeg. A shot's `score(t)` is mixed in as AAC.

The launcher translates a subset of Metal in `COMMON`, `SKY`, `MOVE`, `SURFACE` and `POST` hooks to GLSL. The translation handles the vector and matrix types, `constexpr`, `saturate`, `f` and `h` literal suffixes, scalar vector and array initialisers, `in.field` and `image.read`. It cannot translate everything Metal allows, such as comparisons between whole vectors. If a hook fails to compile, the error names the line. Add a `GLSL_SKY`, `GLSL_MOVE`, `GLSL_SURFACE`, `GLSL_POST` or `GLSL_COMMON` string to the shot with a GLSL version of that hook. Linux uses it and the Mac ignores it. In GLSL hooks write `vec3` and `fragIn.tag`, and read the frame with `imageRead(uvec2)`.

## Render times

Measured on 22 December 2026 in a 4-core x86_64 cloud VM without a GPU (Mesa 25.2.8 llvmpipe, 15 GB memory). A machine with a GPU is far faster.

| Render | Frames | Time |
| --- | ---: | ---: |
| `./run.sh core render meridian --width 1920 --height 1080` | 1 | 1.3 s |
| `./run.sh shot examples/observatory.py --size full --samples 4` | 1 | 2.8 s |
| `./run.sh shot examples/observatory.py render --size draft --fps 24` with score | 144 | 48.3 s |
| `./run.sh still` | 1 | 13.2 s (1.2 s drawing) |
| `./run.sh preview` | 48 | 57.2 s (41.1 s drawing) |
| `./run.sh photo` | 1 | 48.8 s (36.1 s drawing) |

Bridge setup (terrain, visibility and shadow maps) takes about 12 seconds per take. At the photo's 36 seconds per 1080p frame, `./run.sh full` would take about 2.4 hours and `./run.sh full --fps 60` about 4.8 hours on this VM. Peak memory for the photo was 1.3 GB.

## What differs from the Mac

- Bridge uses the original OpenGL renderer, not the Mac's Metal port, so lighting and effects follow the original rc6 release.
- Export uses FFmpeg and libx264 instead of VideoToolbox. Files carry the same codec, profile, colour tags and keyframe interval.
- Generated characters use plain matte materials. The Mac's skin, hair, fabric and eye shading, and its softer shadows on faces, are Metal only.
- Glass draws as a solid surface, area lights fall back to the sun direction and smoke is left out. There is no lens blur, so a focus pull keeps everything sharp.
- Swarms become ordinary triangles, up to 8 million in a scene. Cloth from `studio.cloth` needs the Mac, so [Standard](examples/standard.py) stops with a message here.
- The MCP server identifies itself as `ashen-opengl`. Check the device and sample counts with `./run.sh agent capabilities`. Studio uses standard SDR at native resolution with `--geometry auto` or `--geometry original`. Metal-specific presets, HDR and MetalFX are unavailable.
- Plan a movie without rendering frames with `./run.sh agent render start --size 4k --fps 60 --dry-run`.
- For Core scenes and shots on an NVIDIA CUDA worker there is also the separate Warp backend in [gpu/README.md](gpu/README.md). It does not render Bridge.
- Windows keeps the original guide in [WINDOWS.md](WINDOWS.md).
