# Ashen Engine for Linux and WSL2 (unofficial fork)

> **Unofficial community fork.** This is [qxp1X/ashen-engine](https://github.com/qxp1X/ashen-engine), a Linux and WSL2 fork of [embwl0x/ashen-engine](https://github.com/embwl0x/ashen-engine), the Mac fork. That one is an independent fork of [Nick’s Ashen Engine](https://github.com/nkieswetter/ashen-engine), the original. This fork is not affiliated with either of them or endorsed by them.

Ashen Engine renders short 3D films on your own computer, from JSON scenes or Python shots. On Linux it draws with OpenGL and needs no display.

This fork is based on embwl0x's version at commit [`5e7c55b`](https://github.com/embwl0x/ashen-engine/tree/5e7c55b). **The picture on Linux is the work of embwl0x and nirzaf.** Their shader and renderer draw here, with the `standard`, `film` and `high` [qualities](LINUX.md#quality), and so do their [films from a list of shots](FILMS.md), titles, pictures on panels and HEVC. This fork adds to the renderer what 3D models from files, places from pictures, the skin and hair of sculptures and a lens that follows a subject need. Around it, it adds drawing on the Windows graphics card under WSL2, encoding movies on NVIDIA cards, sculpting, cloth, letters that stand in the scene, films from a folder of pictures, help in plain words and fixes to the export. If you need none of [the additions](#what-this-fork-adds), use [embwl0x's version](https://github.com/embwl0x/ashen-engine).

[Set up Linux or WSL](LINUX.md) · [Who made what, and licences](LINUX-PORT.md) · [CUDA renderer](gpu/README.md) · [Mac build and downloads](https://github.com/embwl0x/ashen-engine)

## Run it in three steps

You need:

- Linux, or Windows with WSL2, on an x86_64 computer. For aarch64 see the [Linux guide](LINUX.md#set-up)
- git, and [uv](https://docs.astral.sh/uv/getting-started/installation/), which fetches Python and the packages
- an internet connection for the first run
- the OpenGL libraries. On Ubuntu or Debian:

  ```sh
  sudo apt install libegl1 libgl1 libgl1-mesa-dri
  ```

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

Every run makes a new folder in `takes/` and prints its path. For a scene that you can edit, continue with `bash run.sh agent preview start --quality film` and the [Studio guide](STUDIO.md).

### How long the flight takes

On one GeForce RTX 5060 under WSL2, the 480 frames took 161 seconds to render. Encoding them into a movie took another 35 seconds.

These are the middle values of three full runs on 24 December 2026, with no other heavy work on the computer: 160 to 164 seconds for rendering and 35 for encoding. Ashen could use three logical processors, one on each of three cores of an Intel Core i5-14400F. Two threads saved the PNGs, and the processor encoded the movie. Rendering includes preparing the scene and saving every frame as a PNG.

For the Mac fork, [ashenengine.com/mac](https://ashenengine.com/mac/) gives 55.55 seconds for rendering and 15.56 for encoding, measured by embwl0x in one run on an M5 Max, with the Mac's own video encoder. Ours are the middle values of three runs, with libx264 on the processor. So our rendering took 2.9 times as long and our encoding 2.3 times. The Mac saves PNGs on up to four threads and has a renderer of its own, so the numbers do not compare the two computers.

### Without an NVIDIA card

The same commands work. If Ashen finds no graphics card it can use, it draws on the processor with Mesa's llvmpipe. A still is fine that way, but the whole flight takes hours. `bash run.sh doctor` shows which device Ashen will use.

This fork's choice of card and its NVIDIA encoding have been tried on one card, a GeForce RTX 5060 through WSL2. Linux with a card but without WSL2 is untested with them, and so are AMD and Intel graphics.

## What this fork adds

| Addition | How to use it |
| --- | --- |
| Drawing on the Windows graphics card under WSL2, through Mesa's d3d12 driver | On by default. `ASHEN_RENDERER=auto` uses a card if it can, `gpu` stops if there is none, `software` always uses the processor |
| Movie encoding on NVIDIA cards (NVENC) | Off by default. Set `ASHEN_ENCODER=auto`, also for films and HEVC, or add `--encoder auto` to Bridge movies. It needs your distribution's `ffmpeg` package |
| Safer export: an error instead of a shortened movie, no hang when FFmpeg prints many messages | Always on |
| Saving the PNGs of Bridge on separate threads while the next frame is drawn. On the computer above with three logical processors, two such threads cut a 1080p frame from 0.68 to 0.33 seconds, without the movie | Always on. `--png-writers N` sets the number of threads, and `--png-level 1` makes [faster, larger files](LINUX.md#bridge) |
| Bridge movies encoded while they are drawn, without saving PNGs | Off by default. Add `--no-pngs` to `preview`, `crossing` or `full`. [What you give up](LINUX.md#bridge) |
| Studio movies that draw while they are encoded | Always on, with the same pixels. [How it works](LINUX.md#movies) |
| [3D models from files](LINUX.md#3d-models-from-files): `.glb`, `.gltf`, `.fbx`, `.obj`, `.stl` and `.ply` with pictures, bones, clips and face shapes | `./run.sh agent bring robot.glb`, then follow `next` |
| Films from a folder of pictures, and pictures as shots of any film | `./run.sh agent film FOLDER`. [How it works](LINUX.md#a-film-from-a-folder-of-pictures) |
| Correcting one shot of a film by its name | `--set '{"shots": {"NAME": {"seconds": 6}}}'` |
| Focus that follows who speaks, or stays on one person or thing | Off by default. Add `--subject auto` or a name. [What it does](LINUX.md#focus-that-follows-who-speaks) |
| Help in plain words, and errors that name the next step | `./run.sh agent describe "how do I blur the background"`. [More](LINUX.md#ask-in-plain-words) |
| Films: right pictures where one shot blends into another with different settings or shader hooks | Always on. Blends drawn by an earlier version are drawn again |
| Measuring how much a finished movie flickers | `./run.sh flicker takes/NAME/film.mp4`. `--help` explains the numbers and limits |
| Spoken lines in English and Czech | `ASHEN_SPEECH=piper` or `espeak`. You [install the speech program](LINUX.md#spoken-lines) yourself |
| For agents: what an edit changed in the scene, where in the picture and how long it took, as a line of JSON for each preview | Off by default. Set `ASHEN_EDIT_LOG=takes/edits.jsonl` |
| Figures and places from pictures. On a Mac Studio also finds people and things in a whole scene, here you draw round them | `./run.sh agent bring PICTURE`, then follow `next`. [What differs](LINUX.md#figures-and-places-from-pictures) |
| [Sculptures](SCULPTING.md), cloth and hair, built with the Mac's own C++ code | `./run.sh agent sculpt smaug --start dragon`. It needs a [C++ compiler](LINUX.md#cloth-sculptures-and-hair) once |
| Letters that stand in the scene, in any font on this computer | `s.text` in a Python shot, `shape: text` in a scene. [More](LINUX.md#letters-in-the-scene) |
| Starting from a copy without the permission to execute, such as a ZIP unpacked on Windows | `bash run.sh` instead of `./run.sh` |
| Corrections to nirzaf's CUDA renderer: water reflections, pixel edges and the colours of painted figures | Always on in the [CUDA renderer](gpu/README.md), which has its own setup. Its light and metal are those of an older version and no longer match the OpenGL picture |

Two fixes that began here are now part of embwl0x's version: complete colour tags in movies written by FFmpeg 8 ([#5](https://github.com/embwl0x/ashen-engine/pull/5)) and drawing through an X display with `ASHEN_GL_BACKEND=x11` ([#6](https://github.com/embwl0x/ashen-engine/pull/6)).

**If you used this fork before 24 December 2026:** movies were then encoded with `auto`, on an NVIDIA card if one worked. The default is now `libx264`, on the processor. The fork's own picture options (`--figures`, `--area-light`, `--glass`, `--smoke`) and its 10-bit and HDR movies are gone from here and stay on the [`linux-all`](https://github.com/qxp1X/ashen-engine/tree/linux-all) branch. [What to use instead](LINUX.md#if-you-used-an-earlier-version-of-this-fork).

### NVENC against libx264

One clip of 120 frames at 1280 × 720 and 30 fps, encoded from the same pictures with the same target bit rate:

| Encoder | File | PSNR | SSIM |
| --- | ---: | ---: | ---: |
| `libx264`, FFmpeg 7.0.2 | 6.04 MB | 50.7 dB | 0.996 |
| `h264_nvenc`, FFmpeg 8.0.1 | 6.58 MB | 51.1 dB | 0.996 |

Higher PSNR and SSIM mean closer to the source. The NVENC file is 9 % larger, so call the quality equal. Measured on 23 December 2026 under WSL2 with a GeForce RTX 5060, while the computer was busy with other work.

## What differs from the Mac

Ray-traced light, the Mac's `cinema` and `master` presets and HDR need the Mac. On Linux, `high` stands in for `cinema` with reflections and bounced light taken from what is on screen. Bridge looks different too, because Linux runs Nick's original OpenGL shaders. The [Linux guide](LINUX.md#what-differs-from-the-mac) has the full list.

**Studio Places works here, but finds nothing by itself.** Places turns a whole picture into layers a camera can fly through. On a Mac Apple's Vision framework finds the people, things and eyes in the picture. It has no Linux version, so here you draw round each thing that stands in front. The bundled `citadel` example has its outlines and draws as it is.

Camera roll, up to 128 subframes and formula-based shot lengths from the same release work on Linux.

For a Mac, use [embwl0x/ashen-engine](https://github.com/embwl0x/ashen-engine). This fork leaves the Metal renderers as they are, but in the shared Python code in `mac/studio/` it edits 24 files and adds one. The [list](LINUX-PORT.md#files-changed) says what for. None of that has been tested on a Mac.

## Help

[LINUX.md](LINUX.md#if-something-stops) explains the messages you may see. Please report problems with this fork in [its issues](https://github.com/qxp1X/ashen-engine/issues), not to Nick, embwl0x or nirzaf.

## Credits

- **[Nick](https://github.com/nkieswetter)** created and directed Ashen Engine and Ashen Reach, the world of the Bridge scene.
- **[embwl0x](https://github.com/embwl0x)** made the Mac fork that this one is built on: the Metal renderers, Studio, sound, characters, examples and guides. The Mac's look on Linux is embwl0x's work too: characters, glass, metal, lamps, smoke, films, titles and shader hooks.
- **[nirzaf](https://github.com/nirzaf)** wrote the first Linux renderer, its film and high qualities, and the CUDA renderer.
- **[qxp1X](https://github.com/qxp1X)** made the additions in this fork. [LINUX-PORT.md](LINUX-PORT.md#what-this-fork-adds) lists them.

Ashen Bridge 0.1.0rc6 artwork © 2026 Nick, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), supplied without warranty. This also applies to the artwork visible in the Bridge pictures in `docs/`, which embwl0x rendered in Metal. The fictional terrain is adapted from U.S. Geological Survey 3DEP n44w111 20250122. No endorsement is implied.

## Licences

No single licence covers this repository. There is no licence file in the root. The licence texts are in `Ashen Core/` and `Ashen Bridge/`.

| Part | Terms |
| --- | --- |
| Nick's eligible original code, as listed in the notices | [Apache License 2.0](Ashen%20Core/LICENSE.txt) |
| Nick's pictures and textures named in the notices | [CC BY 4.0](Ashen%20Core/CC-BY-4.0.txt) |
| Terrain data | U.S. Geological Survey, outside both licences |
| embwl0x's and nirzaf's own work | No licence of their own stated so far. Some files adapted from Nick's code name him and Apache 2.0, but don't say whether that covers what was added. Ask the authors before you reuse it |
| This fork's own additions | Apache License 2.0, without warranty, only for what is this fork's own work. Code taken or ported from embwl0x or nirzaf, and their files that this fork changed, are not relicensed |

Read the [Core notices](Ashen%20Core/NOTICES.md) and [Bridge notices](Ashen%20Bridge/NOTICES.md) for the full credits and terms, and [LINUX-PORT.md](LINUX-PORT.md#licences) for the details of this fork.
