# Repo conventions

- Code is the source of truth. `.blend` files, frames and videos are generated into `out/` and never committed.
- Hard-surface models are written in Sculta under `assets/<name>/`. Commit the `.sculta` and its `.glb` together.
- Characters, cloth, terrain, fire and smoke are built in Blender Python under `dav/`.
- One sequence per folder under `stories/<story>/`. Shot lengths and cues live only in `timeline.py`.
- Every film keeps its fiction notice at the start and the watermark throughout.
- Third-party photos, footage, music and recordings are not committed.
- Check a change with `render.py --preset draft --shots <shot> --force` and look at the frames before committing.
- Changes go through a git worktree and a PR, with conventional commits.
