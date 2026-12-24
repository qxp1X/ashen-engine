# Ashen Core on NVIDIA GPUs

Run Core 0.1.0rc6 scenes, Python shots or the data-only Studio tools on a CUDA worker. The backend uses [NVIDIA Warp](https://pypi.org/project/warp-lang/1.20.1/) and runs without a desktop or window server. The existing Mac launcher, Bridge and both upstream release trees remain separate.

## Setup on a Linux worker

From the checkout root, use CPython 3.14 and a driver compatible with the installed Warp wheel. Run `nvidia-smi` on the worker first. For movie export, install FFmpeg with libx264 and/or prores_ks on PATH. The checkout needs writable `takes/` and the user needs a writable Warp kernel cache.

```sh
python3.14 -m venv .venv
. .venv/bin/activate
python -m pip install --only-binary=:all: --require-hashes -r gpu/requirements.lock
python -m pip check
python -I -B gpu core doctor
python -I -B gpu/test_backend.py
```

The default lock uses the CUDA 13 distribution. For a Linux x86-64 CUDA 12 worker, substitute `gpu/requirements-cu12.lock` in the install command. The latter pins NVIDIA's CUDA 12 wheel and was exercised on a driver 570 RTX 4090. Use a fresh environment when switching wheels. The lock files constrain the platform and Python version by wheel hash.

The first render compiles the kernels. Check that the doctor returns `passed: true`, a CUDA device name and a positive number of changed shadow pixels. The default is `cuda:0`. Use `python -I -B gpu --device cuda:1 core doctor` for a second visible card. If CUDA is missing, the command fails. To test the same kernel on a CPU explicitly, add `--device cpu` before `core`, `agent` or `shot`, or run `python -I -B gpu/test_backend.py --device cpu`.

## Render

```sh
python -I -B gpu agent capabilities
python -I -B gpu agent preview start --at 0.75
python -I -B gpu agent board start
python -I -B gpu agent render start --size 4k --samples 4 --fps 60
python -I -B gpu core render colonnade --output colonnade.png
```

Studio writes a new directory per take. Its JSON receipt records the device, samples, shader hash, dimensions, timing and output path. Use `--codec prores` for an editing copy. FFmpeg encodes on the CPU, so cards without an onboard video encoder can export movies. On a preemptible worker, keep source assets and completed frames off the worker. For resumable ranges of a built-in scene, use `core sequence --help` and select a distinct directory per range. Copy the outputs and check them before stopping an ephemeral worker.

For a trusted local [Python shot](../STUDIO.md#python-shots), use `python -I -B gpu shot takes/my_shot.py board`. The same command with `render --size 4k --fps 60` exports the shot and includes its optional Python score. Local Python files can execute arbitrary code. The MCP stdio command `python -I -B gpu agent serve` only exposes the data tools.

## What runs where

1. The shared Python scene code builds world-space triangles, normals, material parameters and a shadow-caster subset each frame. The camera supplies perspective, clipping and the viewing basis.
2. Warp builds a triangle acceleration structure on the selected device. The ray kernel evaluates direct light, shadow visibility, material highlights, procedural sky, fog and one planar reflection. Choose 1, 2 or 4 spatial samples per pixel. Ray shadows ignore the Metal shadow-map resolution.
3. The renderer returns RGB8 to Studio for image output or streaming through FFmpeg. A higher sample count can soften jagged edges. Detail and realism still depend on geometry, animation, lighting and the shader.

Use the standard SDR preset at all sizes, including 4K. The CLI and MCP expose samples and geometry options for this backend. Use the Mac launcher for Film, Cinema, Master, MetalFX and HDR. This backend has its own copy of the [OpenGL renderer's](../linux/core.glsl) formulas, and [a test](#parity-with-opengl) holds the two together. Metal-specific `COMMON`, `SKY`, `MOVE`, `MATERIAL`, `SURFACE` and `POST` hooks require the Mac launcher, and so do the `lamps` of a scene. A scene or shot that has them stops with a message. Characters, glass, area lights, smoke and focus draw as in the [Linux OpenGL renderer](../LINUX.md#image-options) with its image options off. Bridge is outside the CUDA port.

## Parity with OpenGL

`gpu/test_parity.py` draws four stills and compares them with pictures that the Linux OpenGL renderer drew. Without CUDA it takes under half a minute:

```sh
python -I -B gpu/test_parity.py --device cpu
```

Rays through the scene first sort the pixels into classes, so that a difference in shading cannot pass for a soft shadow or an outline. These are mean differences in steps of 1/255 at 320 x 180, measured on Warp's CPU device against Mesa's software OpenGL:

| Still, samples | Interior | Outlines | Near a shadow edge | Reflective surface |
| --- | --- | --- | --- | --- |
| Meridian, 1 | 0.003 | 0.67 | 1.89 | 1.72 |
| Halo, 1 | 0.001 | 1.39 | 2.87 | |
| Portrait without shadows, 1 | 0.000 | 0.000 | | |
| Meridian without shadows, sharp OpenGL reflection, 1 | 0.002 | 0.13 | | 0.36 |
| Meridian, 4 | 0.38 | 1.90 | 5.92 | 1.47 |

What stays different, by design:

- **Shadow edges.** OpenGL looks shadows up in a map and blurs them over a few texels. Warp casts one ray per sample, so its edges are sharp at any distance. A larger OpenGL map moves its picture toward Warp's.
- **Shadows on distant ground.** Warp, like the Mac, shades ground that lies behind every caster as seen from the sun. OpenGL leaves such ground lit.
- **Reflections.** OpenGL reads them from a picture of half the size. Warp traces them at full size.
- **Fine grain.** With 2 or 4 samples OpenGL shades each surface once per pixel. Warp shades every sample, so distant grain is smoother.

After a deliberate change to `linux/core.glsl`, make the same change in `gpu/kernels.py` and draw the pictures again with the OpenGL environment from `./run.sh setup`:

```sh
for scene in meridian halo portrait water; do
    LIBGL_ALWAYS_SOFTWARE=1 .venv-linux/bin/python -I -B gpu/reference.py $scene gpu/references/$scene-1.png --samples 1
done
LIBGL_ALWAYS_SOFTWARE=1 .venv-linux/bin/python -I -B gpu/reference.py meridian gpu/references/meridian-4.png
```

To look at one still, `python -I -B gpu/parity.py halo gpu/references/halo-1.png --samples 1 --save FOLDER` prints the numbers and writes the picture, the differences and the classes.

## Validation scope

| GPU | CUDA target | Evidence |
| --- | --- | --- |
| GeForce RTX 4090 | sm_89 | Daytona Spot hardware. Doctor, renderer tests, 4K preview and movie export passed. |
| GeForce RTX 5060 | sm_120 | WSL2, Windows driver 621.47, Warp 1.20.1. The parity test passed. The first still took about 3 s with compilation. After that, 1920 x 1080 stills with 4 samples took 48 to 239 ms in two built-in scenes, on a machine busy with other work. No movie or 4K run. |
| GeForce RTX 5090 | sm_120 | Kernels compiled. Hardware run pending. |
| A100 | sm_80 | Kernels compiled. Hardware run pending. |
| H100 | sm_90 | Kernels compiled. Hardware run pending. |

For other cloud workers, use the doctor and test suite on the actual device. Architecture compilation alone cannot verify driver compatibility, image quality, available memory or throughput.
