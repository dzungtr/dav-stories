# dav-stories

Movie as code: short 3D films of the fictional April 1st stories by dav, built with
[Sculta](https://www.npmjs.com/package/sculta-3d) and Blender.

Every story here is fiction. The operations, and some of the equipment shown, do not exist.

## Sequences

| Story | Sequence | Length |
|---|---|---|
| Chiến dịch Nguyễn Hữu Cảnh | [`halo-jump`](stories/nguyen-huu-canh/halo-jump/) | 50 s |

## Rendering

Needs Blender 5.3, ffmpeg and Python 3.9 or newer. Sculta and MPFB are only needed to change a model:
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
  soldier_rig.py              skeleton, and the finger joints stored in the body file
  soldier_body.py             head and hands from the body file, gloves, skin paint, weights
  soldier_uniform.py          simulated cloth, pockets, collar, patch
  soldier_look.py             camouflage, cloth, skin and worn gear surfaces
assets/<name>/<name>.sculta   model source, with its generated .glb
assets/commando/build.py      makes commando_body.glb, the soldier's head, hands and body, with MPFB
stories/<story>/<sequence>/
  timeline.py                 shot order, lengths, cues, dialogue
  shots.py                    one function per shot
  audio.py, titles.py         soundtrack, subtitles and watermark
  voice/                      recorded dialogue
```

## The commando's body

Head, hands and the body under the cloth come from [MPFB](https://github.com/makehumancommunity/mpfb2) 2.0.18,
the MakeHuman add-on for Blender. To change the face or the build, edit the sliders at the top of
`assets/commando/build.py`, then run:

```sh
curl -L -o mpfb.zip https://extensions.blender.org/download/sha256:c075b3e9b94b8e5556a5f03f4653602d02ea306de08126e8f55ed6dee28a2dad/add-on-mpfb-v2.0.18.zip
export BLENDER_USER_RESOURCES=$PWD/out/mpfb-profile    # keeps MPFB out of your own Blender
blender -b --command extension install-file -r user_default --enable mpfb.zip
blender -b --factory-startup --python-exit-code 3 -P assets/commando/build.py
```

- The face is invented and shows no real person.
- MPFB's code is GPL-3.0-or-later and is not part of this repository. Its human mesh and sliders are CC0,
  so the generated `.glb` may be committed and used freely.
