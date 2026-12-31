# Ashen Core on NVIDIA GPUs

Modified 2026-12-28 by qxp1X, unofficial Linux work: what differs from the OpenGL picture.

Run Core 0.1.0rc6 scenes, Python shots or the data-only Studio tools on a CUDA worker. The backend uses [NVIDIA Warp](https://pypi.org/project/warp-lang/1.20.1/) and runs without a desktop or window server. The existing Mac launcher, Bridge and both upstream release trees remain separate.

Use Warp for single SDR shots with plain geometry. For a detailed city, imported model, sculpture, solid letters, picture, weather, volumes, waves, multiple suns or moons, layered mist, custom shaders or a [film of several shots](../FILMS.md), choose [Linux OpenGL](../LINUX.md) or Mac Metal. Figures made from pictures need one of those two as well. Bridge needs the full repository and the platform launcher.

## Setup on a Linux worker

The [Linux engine package](../LINUX.md#set-up) includes this backend. From the checkout root, use CPython 3.14 and a driver compatible with the installed Warp wheel. Run `nvidia-smi` on the worker first. For movie export, install FFmpeg with libx264 and/or prores_ks on PATH, or name its file in `ASHEN_FFMPEG`. The checkout needs writable `takes/` and the user needs a writable Warp kernel cache.

The default lock uses the CUDA 13 distribution. For a Linux x86-64 CUDA 12 worker, substitute `gpu/requirements-cu12.lock` in the install command. The latter pins NVIDIA's CUDA 12 wheel and was exercised on a driver 570 RTX 4090. Use a fresh environment when switching wheels. The lock files constrain the platform and Python version by wheel hash.

```sh
python3.14 -m venv .venv
. .venv/bin/activate
python -m pip install --only-binary=:all: --require-hashes -r gpu/requirements.lock
python -m pip check
python -I -B gpu core doctor
python -I -B gpu/test_backend.py
```

After an interrupted update the GPU launcher checks for unfinished work before loading the renderer.

The first render compiles the kernels. Check that the doctor returns `passed: true`, a CUDA device name and a `shadow_changed_pixels` count above eight. The default is `cuda:0`. Use `python -I -B gpu --device cuda:1 core doctor` for a second visible card. If CUDA is missing, the command fails. To test the same kernel on a CPU explicitly, add `--device cpu` before `core`, `agent` or `shot`, or run `python -I -B gpu/test_backend.py --device cpu`.

## Render

```sh
python -I -B gpu agent capabilities
python -I -B gpu agent preview start --at 0.75
python -I -B gpu agent board start
python -I -B gpu agent render start --size 4k --samples 4 --fps 60 --dry-run
python -I -B gpu core render colonnade --output colonnade.png
```

Open the preview and board at `file`. Check the plan, then remove `--dry-run` to draw the movie. Use `python -I -B gpu agent watch MOVIE` on the returned file. Open `look`, check `found` and verify the movie before delivery. Studio writes a new directory per take. Its JSON receipt records the device, samples, shader hash, dimensions, timing and output path. Use `--codec prores` for an editing copy. FFmpeg encodes on the CPU, so cards without an onboard video encoder can export movies. On a preemptible worker, keep source assets and completed frames off the worker. For resumable ranges of a built-in scene, use `core sequence --help` and select a distinct directory per range. Copy the outputs and check them before stopping an ephemeral worker.

For a trusted local [Python shot](../STUDIO.md#python-shots), use `python -I -B gpu shot takes/my_shot.py board`. The same command with `render --size 4k --fps 60` exports the shot and includes its optional Python score. Local Python files can execute arbitrary code. The MCP stdio command `python -I -B gpu agent serve` only exposes the data tools.

## What runs where

1. The shared Python scene code builds world-space triangles, normals, material parameters and a shadow-caster subset each frame. The camera supplies perspective, clipping and the viewing basis.
2. Warp builds a triangle acceleration structure on the selected device. The ray kernel evaluates direct light, shadow visibility, material highlights, procedural sky, fog and one planar reflection. Choose 1, 2 or 4 spatial samples per pixel. Ray shadows ignore the Metal shadow-map resolution.
3. The renderer returns RGB8 to Studio for image output or streaming through FFmpeg. A higher sample count can soften jagged edges. Detail and realism still depend on geometry, animation, lighting and the shader.

Warp uses `standard` at native size. Generated characters have plain matte materials and glass is solid. Area lights fall back to sun direction. Focus is omitted. A scene with `lamps` and a shot with shader hooks stop with a message. Material recipes use average colour and finish without textures or relief. Use `s.title` for flat captions with [local fonts](../LINUX.md#films-and-titles). For [Film or High](../LINUX.md#quality) use OpenGL. Cinema, Master, MetalFX and HDR need a compatible Mac.

Pixel edges, the planar reflection and the colours of painted figures follow OpenGL's `standard`. Its light from an area, glass and metal that shows the scene are not here. At 640 x 360 with 4 samples the two pictures were apart by 0.2 of 255 on average in `person`, 0.8 in `keyfall`, 3.6 in `shallows`, 5.5 in `start` and 18 in `halo`, which is metal. Finish a film with the renderer you started with.

## Reusing geometry

When Studio marks a shot's geometry and materials as static, Warp keeps the meshes, normals and materials on the selected device while the camera and lighting change. Changing shadow mode or switching to a different scene releases the previous cache. Closing the renderer releases it too. Ordinary Core scenes and changing poses are packed on every frame.

For material tracks on plain Studio meshes, Warp can keep the geometry and refresh just the material rows. This requires identical read-only position and normal arrays, placement, draw order and shadow membership. A change to any of these rebuilds the scene. A swarm can animate per-copy colors, emission and finish while its read-only source mesh and each copy’s placement and normal transform stay fixed. The renderer snapshots 21 floats per copy for these comparisons and rebuilds when the count changes. Indexed meshes and meshes with per-vertex materials use the full packing path when their scene is animated.

## Validation scope

| GPU | CUDA target | Evidence |
| --- | --- | --- |
| GeForce MX330 | sm_61 | Linux driver 580.196.07 with the CUDA 12 wheel. Doctor, renderer tests and a 320 × 180 camera move passed. |
| GeForce RTX 4090 | sm_89 | Doctor, renderer tests, 4K preview and movie export passed. |
| GeForce RTX 5060 | sm_120 | WSL2 with the Windows driver 621.47. Renderer tests and five 640 × 360 stills passed. |
| GeForce RTX 5090 | sm_120 | Kernels compiled only. |
| A100 | sm_80 | Kernels compiled only. |
| H100 | sm_90 | Kernels compiled only. |

But for the RTX 5060, these are earlier checks of [nirzaf](https://github.com/nirzaf)’s CUDA port. Use the doctor on the actual worker. Architecture compilation alone cannot verify driver compatibility, image quality, available memory or throughput.
