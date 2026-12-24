# Bring in your own 3D models

[Agent workflow](AGENTS.md) · [Shot reference](STUDIO.md) · [Pictures to figures](PICTURES.md) · [Sculpting](SCULPTING.md)

Give Ashen an `.fbx` file from Blender, Maya, 3ds Max, Cinema 4D, a scan or a store. It reads the meshes, pictures, bones, clips and face shapes itself. Nothing else needs to be installed and nothing is uploaded.

## One command

```bash
./run.sh agent bring robot.fbx
```

Look at the sheet in `look`: the model from four sides, then in each of its clips. When `ready` is true, run `next` to film it.

| Field | What it holds |
| --- | --- |
| `do` | The one thing to do now |
| `change`, `size` | Ready lines that turn the model round or give it its real height |
| `next` | The exact line to run when you agree |
| `use` | One line each for a JSON scene and a Python shot |
| `clips`, `shapes`, `bones` | What it can play, the names of its face shapes and how many bones it has |
| `materials` | Which picture went where, by material |
| `notes` | Anything in the file that Ashen left out |

The model is kept under its file name in `takes/models/` and opens at once from then on. Run `bring` with its name for the same answer again, or with the file after you exported a new version.

Over MCP call `ashen_bring` with `{"model": "/path/robot.fbx"}`. `./run.sh agent call` takes `{"action": "bring", "model": "/path/robot.fbx"}`.

## Pictures

Pictures inside the file are used as they are. Others are looked for beside the file, in folders such as `textures`, and where the file says they were. Ashen also finds the rest of a set by its names: `Robot_BaseColor.png` brings `Robot_Normal.png`, `Robot_Roughness.png`, `Robot_Metallic.png`, `Robot_AO.png`, `Robot_Emission.png` and `Robot_Opacity.png` with it.

If some are missing, the answer lists them and asks for their folder.

```bash
./run.sh agent bring robot --set '{"pictures": "/path/to/textures"}'
```

PNG, JPEG, TGA, TIFF, PSD, DDS, BMP and WebP work, up to 8192 pixels a side. Larger ones are scaled down.

## Set it right

Send only what changes. `null` takes a setting back.

| Need | `--set` |
| --- | --- |
| It lies down or faces away | `{"turn": [90, 0, 180]}`, degrees about X, Y and Z |
| It came in the wrong size | `--height 1.8`, in metres |
| Another picture for a material | `{"materials": {"Body": {"base": "body.png", "normal": "body_n.png"}}}`. Also `rough`, `gloss`, `metal`, `ao`, `glow`, `opacity` and `packed` for one picture that holds occlusion, roughness and metal. |
| Plain numbers for a material | `{"materials": {"Body": {"color": "#aa3322", "roughness": 0.4, "metallic": 1}}}`. Also `see_through` and `glows`. |
| Bumps that look pressed in | `{"materials": {"Body": {"normals": "directx"}}}`, or `opengl` if it already was |
| Keep the place it has in its file | `{"keep_origin": true}`. Otherwise it stands on the floor in the middle. |
| Leave out colors painted on its corners | `{"vertex_colors": false}` |

## Use it in a scene

In JSON a model is one object.

```json
"robot": {"shape": "model", "model": "robot", "material": "floor", "position": [0, 0, 0], "rotation": [0, 0, 30],
          "clip": [{"clip": "Walk", "from": 0, "to": 3}, {"clip": "Wave", "from": 3, "blend": 0.4}],
          "shapes": {"Smile": 0.7}, "pose": {"Head": [0, 0, 20]}}
```

- `clip` is one name, or a list with `from` and `to` in seconds of the scene. `start` is where in the clip it begins, `speed` how fast it runs, `loop` whether it repeats and `blend` how long it takes over from the one before. `"none"` holds the pose it was built in. Without `clip` it plays its first one.
- `shapes` sets face shapes from 0 to 1. Move one over time with a track such as `"objects.robot.shapes.Smile": [[0, 0], [1, 1]]`.
- `pose` turns bones in degrees, on top of the clip.
- Position, rotation and scale move with [tracks](STUDIO.md#scene-format) as they do for any object. It keeps its own colors, whatever `material` says.

In Python use [`s.model`](STUDIO.md#python-shots).

```python
parts = s.model("robot", (0, 0, 0), clip="Walk", heading=30)
hand = next(iter(parts.values())).joints["Hand.R"]       # where a bone is now
s.lamp(hand, "#66ccff", power=2, radius=.03)

s.model("robot", places, headings=None or angles)        # N places make a crowd
```

## Size and speed

Bones, face shapes and pictures run on the GPU, so big models play as easily as small ones. Measured on an M5 Max with 128 GB:

| Model | Result |
| --- | --- |
| 157,000 triangles, 56 bones, sixteen 2K pictures | On the sheet in 3 s. A four-second film at 1080p60 took 1.4 s. |
| 20 million triangles with 8K pictures | From file to sheet in 9 s with 8 GB of memory |
| Six models with 36 million triangles, up to 120 bones each | A two-second film at 1080p60 with `--quality film` took 7.3 s and 4.8 GB |

The limit of 750,000 triangles for JSON scenes does not count models.

## What it reads

Text and binary files from FBX 6.0 to 7.7, 32 and 64 bit. Any unit and any up axis. Polygons with any number of corners, hard and smooth edges, more than one material on a mesh, copies of one mesh, pivots, every rotation order, animated nodes, skeletons, face shapes with steps in between, and see-through pictures.

- Skinning is linear. A file made for dual quaternions says so in `notes` and may look thinner at a twisted joint.
- NURBS and patches are left out. Turn them into polygons before you export.
- Cameras and lights are listed by name but do not light or film your scene.
- Hair and cloth simulated in another program come in only when they were baked to bones or face shapes.
- Files from before 2011 were tested with converted copies, not with originals of that time. If one looks wrong, save it again as FBX 2013 or later.
