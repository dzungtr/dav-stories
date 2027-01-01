# dav-stories

Movie as code: short 3D films of the fictional April 1st stories by dav, built with
[Sculta](https://www.npmjs.com/package/sculta-3d) and Blender.

Every story here is fiction. The operations, and some of the equipment shown, do not exist.

## Sequences

| Story | Sequence | Length |
|---|---|---|
| Chiến dịch Nguyễn Hữu Cảnh | [`halo-jump`](stories/nguyen-huu-canh/halo-jump/) | 50 s |

## Rendering

Needs Blender 5.3, ffmpeg and Python 3.9 or newer. Sculta is only needed to change a model:
the generated `.glb` files are committed.

```sh
python3 render.py --preset draft     # 640x360, to check motion and framing
python3 render.py --preset laptop    # 1280x720
python3 render.py --preset final     # 1920x1080, for the render machine
python3 render.py --preset final4k   # 3840x2160
```

- The film lands in `out/halo-jump/<preset>/halo-jump-<preset>.mp4`.
- Finished frames are kept, so the same command continues a stopped render.
- After changing code, add `--force`, with `--shots sh060` to redo only some shots.
- If Blender is not on `PATH`, set `BLENDER=/path/to/blender`.
- A render machine needs a GPU that Blender's EEVEE supports.
- `--jobs 2` renders two shots at once if the GPU has the memory for it.

Sound is synthesised by `audio.py`. Dialogue uses `voice/*.wav` if present. Without them, macOS
makes a scratch voice and other systems leave the lines silent.

## Layout

```
render.py                     renders the shots, then sound, titles and edit
dav/                          Blender library: soldier, canopy, aircraft, night world
  soldier.py                  rig, poses and the two outfits: "jump" (default) and "ground"
  soldier_body.py             skeleton, face and hands
  soldier_uniform.py          simulated cloth, pockets, collar, patch
  soldier_look.py             camouflage, cloth, skin and worn gear surfaces
assets/<name>/<name>.sculta   model source, with its generated .glb
stories/<story>/<sequence>/
  timeline.py                 shot order, lengths, cues, dialogue
  shots.py                    one function per shot
  audio.py, titles.py         soundtrack, subtitles and watermark
  voice/                      recorded dialogue
```
