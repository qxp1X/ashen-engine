# Ashen Engine for Linux and WSL2 (unofficial fork)

> **Unofficial community fork.** This is [qxp1X/ashen-engine](https://github.com/qxp1X/ashen-engine), a Linux and WSL2 fork of [embwl0x/ashen-engine](https://github.com/embwl0x/ashen-engine), the Mac fork. That one is an independent fork of [Nick’s Ashen Engine](https://github.com/nkieswetter/ashen-engine), the original. This fork is not affiliated with either of them or endorsed by them.

Ashen Engine renders short 3D films on your own computer, from JSON scenes or Python shots. The renderer here draws with OpenGL and needs no display. Under WSL2, Mesa's d3d12 driver takes it to the graphics card in Windows. Without a card, Mesa draws on the processor.

This fork adds more image options to that renderer, drawing on the Windows card, and movie encoding on NVIDIA cards. It also brings the pictures of nirzaf's CUDA renderer, which uses NVIDIA Warp, closer to the OpenGL ones. Not every Mac feature is there. [The guide lists what differs](LINUX.md#what-differs-from-the-mac).

![A brass armillary sphere on a stone terrace above still water, with four towers behind it](gpu/references/meridian-4.png)

*Meridian House, a scene by Nick from Ashen Core, drawn by the Linux renderer in software at 320 × 180. Scene © 2026 Nick, [Apache License 2.0](Ashen%20Core/LICENSE.txt).*

[Set up Linux or WSL](LINUX.md) · [CUDA renderer](gpu/README.md) · [Who made what, and licences](LINUX-PORT.md) · [Mac build and downloads](https://github.com/embwl0x/ashen-engine)

## Run it in three steps

You need:

- Linux, or Windows with WSL2, on an x86_64 computer. For aarch64 see the [Linux guide](LINUX.md#set-up)
- git, and [uv](https://docs.astral.sh/uv/getting-started/installation/), which fetches Python and the packages
- an internet connection for the first run
- the OpenGL libraries. On Ubuntu or Debian:

  ```sh
  sudo apt install libegl1 libgl1 libgl1-mesa-dri
  ```

To encode movies on an NVIDIA card, also install your distribution's `ffmpeg` package. The FFmpeg that Ashen downloads can only encode on the processor.

Get the source:

```sh
git clone https://github.com/qxp1X/ashen-engine
cd ashen-engine
```

1. Render one still of Nick's Bridge scene, at 1920 × 1080. The first run also installs the renderer into this folder.

   ```sh
   bash run.sh photo
   ```

2. Render the same moment with the camera 2.35 metres lower.

   ```sh
   bash run.sh photo --edit Lower.json
   ```

3. Render the whole flight: 480 frames, eight seconds at 60 fps, as PNGs and an MP4.

   ```sh
   bash run.sh full --fps 60
   ```

Every run makes a new folder in `takes/` and prints its path.

### Without an NVIDIA card

The same commands work. If Ashen finds no graphics card it can use, it draws on the processor with Mesa's llvmpipe. A still is fine that way, but the whole flight takes hours.

| Setting | Effect |
| --- | --- |
| `ASHEN_RENDERER=auto` | Default. Use a graphics card if there is one, otherwise the processor |
| `ASHEN_RENDERER=software` | Always use the processor |
| `ASHEN_RENDERER=gpu` | Stop with an explanation if there is no usable card |

`bash run.sh doctor` shows which device Ashen will use. The Linux additions have been tried on the processor and on one graphics card, a GeForce RTX 5060 through WSL2. Linux with a card but without WSL2 is untested, and so are AMD and Intel graphics.

## What this fork adds

Picture options work with `agent preview`, `agent board`, `agent render` and `shot`. **They are all off by default**, so a scene looks as it did before until you ask for one.

| To get | Add |
| --- | --- |
| Motion blur and smooth edges | `--quality film`, tuned with `--subframes`, `--shutter` and `--exposure` |
| Lens blur and focus pulls | `--aperture 60`, and `--focus` for a fixed distance in metres |
| Shaded skin, hair, eyes and fabric | `--figures shaded` |
| Light from the scene's area light | `--area-light disk`, or `soft` with film for soft shadows |
| Glass you can see through | `--glass refract`, or `tint` for colour only |
| Smoke | `--smoke blend` |
| 10-bit movies | `--quality film` with `--codec hevc10` or `prores` |
| HDR movies | `--quality film --codec hdr`. Its numbers were checked, but nobody has viewed it on an HDR display |
| Spoken lines in English and Czech | `ASHEN_SPEECH=piper` or `espeak`. You install the speech program yourself |

For example, a still with most of them on:

```sh
bash run.sh agent preview reverse --at 0.9 --quality film --subframes 32 --aperture 60 \
  --figures shaded --area-light disk --glass refract --smoke blend
```

One thing is on by default: Ashen encodes MP4 on an NVIDIA card (NVENC) if a short test encode works, and on the processor if it doesn't. `--encoder libx264` always uses the processor.

The [Linux guide](LINUX.md#image-options) explains each option, its cost and its limits.

There is also nirzaf's separate [CUDA renderer](gpu/README.md) for Core scenes and Studio shots. It has its own setup, and it does not draw Bridge or the picture options above.

## What still needs the Mac

The code here is based on embwl0x's [Studio Sculpt](https://github.com/embwl0x/ashen-engine/releases/tag/mac-studio-sculpt) version, commit `8cf10e6`. Its newest features draw with Metal and have not been brought to Linux.

| Feature | On Linux |
| --- | --- |
| [Figures from pictures](PICTURES.md), with their bones and moves | Drawn with a plain matte finish in the light of the scene, where the Mac shows the colours of the picture as they are. `--figures shaded` stops with a message |
| [Sculpting](SCULPTING.md) and cloth | Stops with a message |
| [`lamps`](STUDIO.md#lamps) | Stops with a message. A single area light is an [option](LINUX.md#image-options) |
| The [`MATERIAL` shader hook](STUDIO.md#custom-metal) | Stops with a message, also for `clear` and `mark` in a `SURFACE` hook |
| Ray-traced reflections and bounced light, MetalFX, and the Quick, Cinema and Master presets | Not available |
| Film's glow and local contrast (`--bloom`, `--detail`) | Not available |

Bridge also looks different from the Mac version, because Linux uses Nick's original OpenGL shaders. The full list is in [What differs from the Mac](LINUX.md#what-differs-from-the-mac).

For a Mac, use [embwl0x/ashen-engine](https://github.com/embwl0x/ashen-engine). Its downloads, films and Mac guide are there. This fork leaves the Metal renderers as they are, but it changes shared Python code in `mac/studio/`: six files are edited and one is new. The [list](LINUX-PORT.md#files-changed) says what for. None of that has been tested on a Mac.

## Render times

The [Linux guide](LINUX.md#render-times) lists measured times with the computer and conditions behind each one. The full Bridge flight has not been timed on a graphics card yet.

## Guides

| To | Read |
| --- | --- |
| Install, choose a device or solve a problem | [LINUX.md](LINUX.md) |
| Use CUDA | [gpu/README.md](gpu/README.md) |
| Write a scene or a Python shot | [STUDIO.md](STUDIO.md) |
| Work with an agent or MCP | [AGENTS.md](AGENTS.md) |
| Animate a person | [CHARACTERS.md](CHARACTERS.md) |
| Add music and effects | [SOUND.md](SOUND.md) |

All but the first two were written by embwl0x for the Mac. Where they differ from LINUX.md, follow LINUX.md.

## Credits

- **[Nick](https://github.com/nkieswetter)** created and directed Ashen Engine and Ashen Reach, the world of the Bridge scene.
- **[embwl0x](https://github.com/embwl0x)** made the Mac fork that this one is built on: the Metal renderers, Studio, sound, characters, examples and guides.
- **[nirzaf](https://github.com/nirzaf)** wrote the first Linux renderer and the CUDA renderer.
- **[qxp1X](https://github.com/qxp1X)** made the additions in this fork. Several of them port embwl0x's Metal shaders. [LINUX-PORT.md](LINUX-PORT.md) lists the additions.

Nick, embwl0x and nirzaf have not endorsed this fork. Please don't take Linux problems from here to them.

Ashen Bridge 0.1.0rc6 artwork © 2026 Nick, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), supplied without warranty. This also applies to the artwork visible in the Bridge pictures in `docs/`, which embwl0x rendered in Metal. The fictional terrain is adapted from U.S. Geological Survey 3DEP n44w111 20250122. No endorsement is implied.

## Licences

No single licence covers this repository. There is no licence file in the root. The licence texts are in `Ashen Core/` and `Ashen Bridge/`.

| Part | Terms |
| --- | --- |
| Nick's eligible original code, as listed in the notices | [Apache License 2.0](Ashen%20Core/LICENSE.txt) |
| Nick's pictures and textures named in the notices | CC BY 4.0 |
| Terrain data | U.S. Geological Survey, outside both licences |
| embwl0x's and nirzaf's own work | No licence of their own stated so far. Some files adapted from Nick's code name him and Apache 2.0, but don't say whether that covers what was added. Ask the authors before you reuse it |
| This fork's own additions | Apache License 2.0, without warranty, only for what is this fork's own work. Code taken or ported from embwl0x or nirzaf, and their files that this fork changed, are not relicensed |

Read the [Core notices](Ashen%20Core/NOTICES.md) and [Bridge notices](Ashen%20Bridge/NOTICES.md) for the full credits and terms, and [LINUX-PORT.md](LINUX-PORT.md#licences) for the details of this fork.
