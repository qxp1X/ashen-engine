# Running Ashen on Linux

Linux renders headless through OpenGL and EGL. No display, desktop session or GPU is needed: on a server without a GPU, Mesa's llvmpipe rasteriser draws every frame on the CPU. A GPU with an EGL driver (NVIDIA, AMD or Intel) is used when present, and so is the Windows GPU under WSL2. The same `./run.sh` commands as on the Mac produce the same take folders: PNGs, an MP4, `settings.json` and `receipt.json`.

## Set up

You need x86_64 or aarch64 Linux with glibc 2.28 or newer, [uv](https://docs.astral.sh/uv/), internet access for the first launch and the OpenGL libraries:

```sh
sudo apt install libegl1 libgl1 libgl1-mesa-dri              # Debian, Ubuntu
sudo dnf install mesa-libEGL mesa-libGL mesa-dri-drivers     # Fedora
```

Studio, Core scenes and Python shots need OpenGL 4.1. The original Bridge renderer needs 3.3. Mesa's llvmpipe offers both.

Then, from the repository root:

```sh
./run.sh setup
./run.sh photo              # One picture. About 50 seconds on four CPU cores
./run.sh full --fps 60      # The 8-second film. Hours on a CPU, about 5 on four cores. A GPU is far faster
```

On Linux `./run.sh` hands over to [linux/run.sh](linux/run.sh). The launcher creates `.python/`, `.venv-linux/`, `.build/` and `takes/` locally. It installs CPython 3.14.11 and the hash-locked packages in [linux.lock](linux.lock): the versions pinned by the original Bridge kit (Pillow, NumPy, SciPy, ModernGL and glcontext) plus imageio-ffmpeg, which bundles the FFmpeg used for MP4 export. `./run.sh setup` and `./run.sh doctor` print the OpenGL device and render a small shadowed test scene.

`./run.sh test` runs the Linux checks on the device that Ashen would draw with. The whole suite passes in software rendering. This gives the reference run:

```sh
ASHEN_RENDERER=software ./run.sh test
```

With an NVIDIA card also set `ASHEN_ENCODER=libx264`, as that run did. The suite also passed on an RTX 5060 through WSL2: 203 tests, run file by file at the commit *Allow Direct3D's rounding when tests compare 8 and 16 bits on Linux*. The one test added beside it has only run in software.

On aarch64 the launcher builds ModernGL and glcontext from their pinned source releases. Install a C/C++ toolchain and the OpenGL and X11 development headers first. On Debian or Ubuntu, run `sudo apt install build-essential libgl-dev libx11-dev`. The managed Python provides its own headers.

## Choose what draws

`./run.sh doctor` prints the device, whether it is hardware or software, and the mode:

```text
OpenGL · llvmpipe (LLVM 21.1.8, 256 bits) · software · ASHEN_RENDERER=auto
```

Its `FFmpeg` line names the FFmpeg that Ashen installed or the one in `ASHEN_FFMPEG`. Movies may use your system's FFmpeg for NVENC instead, so look at the `Encoder` line that each MP4 render prints before its first frame.

| Setting | Effect |
| --- | --- |
| `ASHEN_RENDERER=auto` | Default. Use a GPU if there is one, otherwise llvmpipe on the CPU |
| `ASHEN_RENDERER=gpu` | Stop with an explanation if only software rendering is available |
| `ASHEN_RENDERER=software` | Draw with llvmpipe, also on a machine with a GPU. Ignores `ASHEN_EGL_DEVICE` |
| `ASHEN_GL_BACKEND=x11` | Use the X display in `DISPLAY` instead of EGL. Works with all three modes |
| `ASHEN_EGL_DEVICE=1` | Pick another EGL device when a machine exposes several. They count from 0 |
| `ASHEN_FFMPEG=/usr/bin/ffmpeg` | Use only this FFmpeg. It needs libx264 for MP4 on the CPU |
| `ASHEN_ENCODER=libx264` | Choose the [movie encoder](#movies) |

A GPU and llvmpipe draw nearly the same picture, but not an identical one. One character still differed by 0.02 on average on the 0 to 255 scale. Finish a film with the renderer you started with.

### WSL2

Ashen reaches the Windows GPU through Mesa's d3d12 driver and the libraries in `/usr/lib/wsl/lib`. No display is needed. Mesa does not try that driver by itself, so `auto` and `gpu` ask for it. If it does not start, `auto` draws with llvmpipe and prints the reason, and `gpu` stops. If you set `GALLIUM_DRIVER` or `LIBGL_ALWAYS_SOFTWARE` yourself, Ashen leaves the choice to you.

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
| `Cannot use h264_nvenc: …` | Follow the reason, or use `--encoder auto` |
| `libEGL warning: Not allowed to force software rendering …` | Nothing. Mesa prints it in software mode and the picture is fine |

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

| `--size` | Pixels |
| --- | --- |
| `draft` | 640 × 360, the smallest. Default for pictures |
| `hd` | 1280 × 720 |
| `full` | 1920 × 1080. Default for movies (`render`) |
| `4k` | 3840 × 2160 |

`board` takes no `--size`. A scene with `"aspect": "portrait"` swaps the two numbers, and `"square"` uses the smaller one for both.

Python shots, the data-only agent and MCP server, Core scenes, `./run.sh script` and the gallery behave as described in [STUDIO.md](STUDIO.md) and [AGENTS.md](AGENTS.md). They render with [linux/core.glsl](linux/core.glsl), an OpenGL port of the Mac's `Core.metal` with its clouds, stars, emission, tags, water reflection and shader hooks. The filtering of shadows, clouds, stars, surface grain and highlights comes from an earlier version of that shader, so those details differ from the Mac's. The Meridian House regression test checks that the mean absolute difference from the original rc6 render stays below 0.5 on an 8-bit channel scale. A shot's `score(t)` is mixed in as AAC.

The launcher translates a subset of Metal in `COMMON`, `SKY`, `MOVE`, `SURFACE` and `POST` hooks to GLSL. The translation handles the vector and matrix types, `constexpr`, `saturate`, `f` and `h` literal suffixes, scalar vector and array initialisers, `in.field` and `image.read`. It cannot translate everything Metal allows, such as comparisons between whole vectors. If a hook fails to compile, the error names the line. Add a `GLSL_SKY`, `GLSL_MOVE`, `GLSL_SURFACE`, `GLSL_POST` or `GLSL_COMMON` string to the shot with a GLSL version of that hook. Linux uses it and the Mac ignores it. In GLSL hooks write `vec3` and `fragIn.tag`, and read the frame with `imageRead(uvec2)`.

## Image options

These options work with `agent preview`, `board` and `render`, and with `shot`. In a JSON request or an MCP call use the same names with underscores, such as `"area_light": "disk"`. Without them every picture stays as it was. The receipt lists the ones in use.

| Option | Values, default first | What it does | Processor time for a 640 × 360 still | Compared with the Mac |
| --- | --- | --- | --- | --- |
| `--quality` | `standard`, `film` | Film draws each frame several times and averages the light. Moving things blur, edges and reflections get smooth | 2.3 s standard, 3.5 s film | No glow, local contrast or dither. 4K stays `standard` unless you ask |
| `--subframes` | 1 to 32. Film uses 4, lens blur and soft shadows 16 | Draws per frame | 8 take 5.0 s, 16 take 8.2 s | Every one is a full draw. The Mac blends motion on the GPU above 8 |
| `--shutter` | 0 to 360 degrees. `film` uses 180 | How long motion blurs, measured against `--fps`. 0 freezes it | Included above | Same rules |
| `--exposure` | 0, from -6 to 6 stops | Brighter or darker | None | Always uses the film curve |
| `--aperture` | 0, up to 150 mm | Blurs what is in front of and behind the focus | 2.4 s closed, 3.3 s with 16 subframes | 0 also for scenes with a focus distance, where the Mac opens 6 mm |
| `--focus` | Metres, 0.001 to 10000 | Focus distance. Without it, the scene's focus, then the camera target | None | Same |
| `--smoke` | `off`, `blend` | Draws smoke as soft puffs, also mirrored in water | None measured with 900 puffs | Smooth without subframes. Casts no shadow |
| `--figures` | `matte`, `shaded` | Shades skin, hair, eyes and fabric, with soft shadows on faces | 3.1 s matte, 4.0 s shaded, 4 samples | Ported from the Mac shader |
| `--area-light` | `sun`, `disk`, `soft` | `disk` lights a scene from its lamp. Near things get more light. `soft` also casts the lamp's shadows, which get softer with distance. It needs `--quality film` | `disk`: none measured. `soft`: 14.0 s instead of 11.3 s, 16 subframes | With `disk`, shadows stay sharp and follow `light.direction`. `soft` uses shadow maps, where the Mac traces rays |
| `--glass` | `solid`, `tint`, `refract` | `tint` colours glass by its thickness and the sky, and brushes metal. `refract` also shows what is behind the glass, bent | `tint`: none measured. `refract`: 9.4 s instead of 3.4 s, 4 samples | Follows light through the picture instead of tracing rays, see [below](#seeing-through-glass) |

The times are processor seconds of whole commands on one core of an Intel Core i5-14400F, about 1.7 seconds of each being start-up. The rows use different scenes: `shallows` for film, `reverse` for the lens, `dialogue` for figures, `reverse` for soft shadows and `glass` for refraction. Soft shadows were measured on two cores and refraction on four. There was no Mac to compare pictures with, so the last column comes from reading both shaders.

### Good to know

- `--subframes` selects film by itself, and so does a `--shutter`, `--exposure` or `--aperture` other than 0.
- Four subframes suit slow motion. Fast motion needs 16 or 32, or separate copies show.
- `area_light`, `glass`, `figures` and `smoke` change nothing in a scene without a lamp, glass or brushed metal, a generated character or smoke.
- Without `--area-light disk` or `soft`, a scene with a lamp uses the lamp's power for the sun.
- With `--glass tint`, thin glass such as the bottle in the `glass` scene looks pale and frosted. A larger `thickness` gives it a stronger colour.
- Large puffs of smoke close to the camera show straight edges.

### Lens blur

```sh
./run.sh agent preview reverse --at 0.9 --aperture 60 --subframes 32
```

With too few subframes, strongly blurred edges show steps. At 640 × 360 the `reverse` scene is smooth with `--aperture 60 --subframes 32`. With 60 and 8 it shows steps.

| `--subframes` | Hides steps up to a blur of about |
| --- | --- |
| 8, for a quick look | 6 pixels |
| 16, the default with an aperture | 10 pixels |
| 32 | 18 pixels |

- Blur grows with the opening and the picture size. The same opening blurs three times as many pixels at 1920 × 1080, so 32 subframes hide there with `--aperture 20` what they hide in a draft with 60.
- Thin bright details, such as the marks on the dial of `examples/escapement.py`, show copies earlier: there already with `--aperture 20 --subframes 16`.
- Set `camera.focus` or `--focus` for a close face. The camera target can lie inside the head, and then the lens blurs the eyes.

### Soft shadows

```sh
./run.sh agent preview reverse --at 0.6 --samples 1 --quality film --figures shaded --area-light soft
```

Every subframe looks from another point of the lamp. The average is a shadow that starts sharp where an object stands and gets softer farther away. A larger `area_radius` makes it softer.

- The lamp may stand anywhere, also between the objects. What lies inside its radius, such as a glowing bulb, casts no shadow.
- A scene without a lamp keeps the hard shadow of the sun.
- Four subframes are enough for a quick look, but show small steps. Thin things in front of a large lamp can show faint stripes. Use 32 there.
- Glass casts a full shadow and smoke casts none.

Pictures were made in software only, up to 640 × 360. Its tests also pass on an RTX 5060 through WSL2.

### Seeing through glass

`--glass refract` bends the view behind a bottle, pane or ball. It has these limits:

- Only what is in the picture shows through the glass. Past its edge the sky continues.
- At most four surfaces of glass count for one pixel, for example both walls of one bottle or two panes.
- Smoke behind glass shows through it. The mirror image in water draws glass as `tint`.
- Glass casts a full shadow. Rough glass does not blur the view.
- What a `SURFACE` hook does to glass does not show where you see that glass through other glass. The Mac has the same limit.
- Glass edges narrower than a pixel can show single bright dots.

It takes time without a graphics card, most of all with 4 samples. `--quality film --samples 1` smooths the glass for less.

### The best picture

```sh
./run.sh agent preview reverse --at 0.9 --quality film --subframes 32 --aperture 60 \
  --figures shaded --area-light disk --glass refract --smoke blend
```

This still took about 20 processor seconds, against 4.5 for the plain one with `--samples 4`. It has no glass, so `refract` costs nothing here. The face is sharp and the mug in front is soft. At `--at 2.2` the focus has moved to the mug. Use `--subframes 4` while you work.

More to try:

```sh
./run.sh agent preview keyfall --at 0.28 --fps 24 --quality film --subframes 16
./run.sh agent preview dialogue --at 0.99 --figures shaded
./run.sh agent preview shallows --at 0.8 --smoke blend
./run.sh agent preview glass --at 1.0 --samples 4 --area-light disk --glass refract
```

## Movies

Movies are H.264 MP4 (High profile, BT.709), or ProRes 422 with `--codec prores`, written by FFmpeg. Film can also become a [10-bit or HDR movie](#10-bit-movies). H.264 gets about 26 Mbit/s at 1080p30 and 52 at 1080p60, by the Mac's formula. The limit here is 80 Mbit/s and on the Mac 150, so 4K and 1080p120 movies get fewer bits than there.

MP4 can be encoded on an NVIDIA card (NVENC) or on the CPU (libx264). By default Ashen tries the card: before the first frame it encodes four test frames at the size and rate of your movie. If that fails, it uses libx264 and prints why.

The test cannot tell whether the card will last. If it fails later in the movie, Ashen does not start again on the CPU: it stops, names the encoder and keeps no movie file. Render again with `--encoder libx264`, or `libx265` for a 10-bit movie. Bridge keeps its pictures, so `./run.sh encode takes/NAME --encoder libx264` is enough there.

| `--encoder` or `ASHEN_ENCODER` | Effect |
| --- | --- |
| `auto` | Default. H.264 on an NVIDIA card if the test works, otherwise libx264. Never HEVC |
| `libx264` | H.264 on the CPU |
| `h264_nvenc` | H.264 on an NVIDIA card. Stops before the first frame if that does not work |
| `hevc_nvenc` | HEVC on an NVIDIA card. Stops in the same way. Not every player opens HEVC |
| `libx265` | 10-bit HEVC on the CPU. Only for `--codec hevc10` and `hdr`, and only as `--encoder` |

`--encoder` wins over the variable. It works for `agent render`, `shot FILE render`, `./run.sh encode` and the Bridge movies `preview`, `crossing` and `full`.

```sh
./run.sh agent render start --size draft --fps 24 --encoder libx264
```

The chosen encoder is printed, for example `Encoder h264_nvenc · FFmpeg 8.0.1-3ubuntu2`. The receipt records `encoder`, `encoder_requested` and `ffmpeg_version`: in `plan` for Studio, at the top level for Bridge. A dry run does not test the card, so its plan can say `auto`. ProRes and WebM have their own encoders.

The FFmpeg that Ashen installs has no NVENC. Install your distribution's FFmpeg as well and Ashen finds it. To find it, `auto` and the NVENC encoders start each `ffmpeg` on your `PATH` in turn until one works, so every folder there must be one you trust. On a computer that you share, set `ASHEN_FFMPEG` to the one program to use, or use `--encoder libx264`, which takes the FFmpeg that Ashen installed. The RTX 5060 refused H.264 at 128 × 128 and 4320 × 7680, and accepted 160 × 90 and 3840 × 2160. NVENC was tested under WSL2 only, not on native Linux.

FFmpeg 7 and 8 both write complete BT.709 colour tags. FFmpeg 8 ignores two of them when they are only given as output options, so Ashen now sets them on the frames.

One clip of 120 frames at 1280 × 720 with the same target bit rate, on the [desktop described below](#on-a-desktop-under-wsl2) while it was busy:

| Encoder | Time | PSNR | SSIM |
| --- | ---: | ---: | ---: |
| `libx264` on four cores | 9.0 s | 50.7 dB | 0.996 |
| `h264_nvenc` | 3.4 s | 51.1 dB | 0.996 |
| `hevc_nvenc` | 3.3 s | 51.8 dB | 0.996 |

Higher PSNR and SSIM mean closer to the source. The NVENC files were 1 to 9 % larger, so call the quality equal. Drawing usually takes much longer than encoding.

### 10-bit movies

Dark skies and soft light can show bands in an 8-bit movie. Film can carry more than 8 bits from the scene to the file:

```sh
./run.sh agent render start --quality film --codec hevc10
```

| `--codec` | File | Bits per channel |
| --- | --- | --- |
| `h264` (default) | H.264 MP4 | 8 |
| `hevc10` | HEVC Main 10 MP4, BT.709 | 10, needs film |
| `prores` | ProRes 422 MOV, BT.709 | 10 with film. Otherwise the 8 bits of Standard in a 10-bit file |
| `hdr` | HEVC Main 10 MP4, Rec.2020 PQ | 10, needs film |

Standard draws in 8 bits, so `hevc10` and `hdr` stop with a message there. Previews, boards and Bridge movies stay 8-bit. The receipt records `bit_depth`.

With `auto`, HEVC comes from an NVIDIA card if a test encode works and from libx265 otherwise. `ASHEN_ENCODER` applies too: `libx264` stands for the CPU and `h264_nvenc` for the card. Not every player opens HEVC.

To check that the extra bits arrive, a dark ramp from 4 to 14 percent brightness was drawn at 1280 × 720, encoded, decoded and counted:

| Movie | Brightness levels across the ramp | Widest band |
| --- | ---: | ---: |
| H.264, 8 bits | 23 | 101 pixels |
| HEVC, 10 bits | 88 | 18 pixels |
| ProRes from film, 10 bits | 89 | 16 pixels |

A perfect 10-bit ramp has 88 or 89. Not tested: 10-bit movies above 720p or longer than 48 frames, and playback in any player.

### HDR

`--codec hdr` uses the Mac's conversion: white is 203 nits, and brighter light rolls off toward 1,000 nits. The brightness and colour codes and the file's tags were checked against the published PQ and Rec.2020 formulas. **Nobody has viewed it on an HDR display yet.**

Like the Mac's files, these carry no mastering metadata. Previews show the SDR picture. Shots with a `POST` hook are refused, because the hook grades the SDR picture. Use `hevc10` for them.

## Spoken lines

Dialogue lines can be spoken by [Piper](https://github.com/OHF-Voice/piper1-gpl) or [eSpeak NG](https://github.com/espeak-ng/espeak-ng). Speech is off until you choose an engine:

```sh
ASHEN_SPEECH=piper ./run.sh agent render examples/dialogue.json --mix @examples/dialogue.mix.json --size draft --fps 24
```

Both are separate programs under the GPL, version 3 or later. Ashen starts them, but does not contain, import or download them or any voice. If something is missing, it stops before the first frame and prints the commands, sizes, sources and licences. Piper takes about 79 MB to download and 180 MB on disk, and each voice 63 MB. eSpeak NG is about 12 MB from your distribution. After that no internet is needed.

| `ASHEN_SPEECH` | English | Czech |
| --- | --- | --- |
| `off` (default) | Lines are refused | Lines are refused |
| `piper` | Piper, `en_US-joe-medium` | eSpeak NG, `espeak-cs` |
| `espeak` | eSpeak NG, `espeak-en` | eSpeak NG, `espeak-cs` |

On Linux a line can also have a `language` (`en` or `cs`, default `en`) and a `voice`. The Mac refuses these two fields.

```json
{"dialogue":[
  {"at":0.3,"duration":3,"text":"The morning fog lifts slowly from the quiet harbour."},
  {"at":4,"duration":3,"language":"cs","text":"Mlha se pomalu zvedá."}
]}
```

`cs_CZ-jirka-medium` is a Czech Piper voice that speaks only when a line names it. Its card and the maintainer of Piper call the recordings CC0, but no published statement by the speaker was found. Weak r and ř have been reported. Credit the Hi-Fi TTS dataset (NVIDIA, CC BY 4.0) when you publish with it.

Only the four voices named here can speak, and voice files must match a list of SHA-256 hashes. For each line that Piper speaks, Ashen checks a temporary copy of the voice, 63 MB, and Piper reads that copy. Voice cloning and voices of your own are not supported, so that nobody is imitated without their consent. The speech is computer generated: say so where your audience could take it for a person.

The receipt records the voices, their licences and hashes, and the version of the engine under `sound.speech`. A dry run checks the files and asks the engine for its version, but speaks nothing.

| Setting | Effect |
| --- | --- |
| `ASHEN_SPEECH_HOME` | Folder for the engine and voices. Default `~/.cache/ashen-engine/speech`, or under `XDG_CACHE_HOME` |
| `ASHEN_PIPER`, `ASHEN_ESPEAK` | Use this `piper-tts` or `espeak-ng` program |

Piper 1.9.2 was tested under WSL2, where the same line gave the same sound file twice. eSpeak NG was only tested with a stand-in program. How the voices sound has not been judged by ear.

## Render times

### On a small cloud machine

Measured by nirzaf on 22 December 2026 in a 4-core x86_64 cloud VM without a GPU (Mesa 25.2.8 llvmpipe, 15 GB memory).

| Render | Frames | Time |
| --- | ---: | ---: |
| `./run.sh core render meridian --width 1920 --height 1080` | 1 | 1.3 s |
| `./run.sh shot examples/observatory.py --size full --samples 4` | 1 | 2.8 s |
| `./run.sh shot examples/observatory.py render --size draft --fps 24` with score | 144 | 48.3 s |
| `./run.sh still` | 1 | 13.2 s (1.2 s drawing) |
| `./run.sh preview` | 48 | 57.2 s (41.1 s drawing) |
| `./run.sh photo` | 1 | 48.8 s (36.1 s drawing) |

Bridge setup (terrain, visibility and shadow maps) takes about 12 seconds per take. At the photo's 36 seconds per 1080p frame, `./run.sh full` would take about 2.4 hours and `./run.sh full --fps 60` about 4.8 hours on this VM. Peak memory for the photo was 1.3 GB.

### On a desktop under WSL2

Measured on 23 December 2026 on an Intel Core i5-14400F with an NVIDIA GeForce RTX 5060, Ubuntu 26.04 under WSL2, Mesa 26.0.8. The computer was busy with other work, so read the numbers as a rough guide.

| `halo` at 1920 × 1080, 4 samples | llvmpipe, four cores | RTX 5060 |
| --- | ---: | ---: |
| Drawing one frame | 3.2 s | 0.8 s |
| of which preparing triangles in Python | 0.7 s | 0.6 s |
| Movie of 90 frames, `./run.sh agent render halo --size full --fps 30` | About 4 minutes, estimated from 10 frames | 68 s with NVENC |

On the GPU most of each frame goes into preparing triangles on the CPU. Bridge's `./run.sh photo`, one picture of 1920 × 1080, took 19.3 s on the RTX 5060 with all CPU cores free to use. Drawing was 0.79 s of that. Bridge movies have not been measured on a GPU.

## What differs from the Mac

- Bridge uses the original OpenGL renderer, not the Mac's Metal port, so lighting and effects follow the original rc6 release.
- Export uses FFmpeg instead of VideoToolbox. H.264 files carry the same profile, colour tags and keyframe interval.
- Film, lens blur, character shading, lamps, glass and smoke are [options](#image-options) here and off by default. The table there says how each one differs.
- Lamps cast [soft shadows](#soft-shadows) in film only, and glass casts a full shadow. Ray-traced reflections, bounced light and shadows that let light through glass need the Mac.
- Dialogue uses [Piper or eSpeak NG](#spoken-lines) instead of the macOS voice, and is off by default.
- [Bringing in a picture](PICTURES.md) and [sculpting](SCULPTING.md) need the Mac. A figure that was brought in bends and moves here too, but with a plain matte finish in the light of the scene, where the Mac shows the colours of the picture as they are. `--figures shaded` stops with a message for it.
- The `lamps` of a scene, the `MATERIAL` hook, and `clear` and `mark` in a `SURFACE` hook need the Mac. Nothing is drawn without them unseen: a scene or shot that uses them stops here, and the message names what to take out. A shot can carry `GLSL_MATERIAL = ""` or its own `GLSL_SURFACE` to draw without them on Linux and with them on the Mac. The area light of `light.area_position` is something else and works with `--area-light`.
- Swarms become ordinary triangles, up to 8 million in a scene. Cloth from `studio.cloth` needs the Mac, so [Standard](examples/standard.py) stops with a message here.
- The MCP server identifies itself as `ashen-opengl`. Check the device and sample counts with `./run.sh agent capabilities`. Studio renders at native resolution with `--geometry auto` or `--geometry original`. The Mac's Quick, Cinema and Master presets and MetalFX are unavailable. HDR needs film.
- Plan a movie without rendering frames with `./run.sh agent render start --size 4k --fps 60 --dry-run`.
- For Core scenes and shots on an NVIDIA CUDA worker there is also the separate Warp backend in [gpu/README.md](gpu/README.md). Its pictures follow the OpenGL renderer with the image options off, and [a test](gpu/README.md#parity-with-opengl) compares four stills. It does not render Bridge or shader hooks.
- Windows keeps the original guide in [WINDOWS.md](WINDOWS.md).
