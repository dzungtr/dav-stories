#!/usr/bin/env python3
"""Render a sequence and cut it together. Needs Blender 5.x and ffmpeg, and Python 3.9 or newer.

  python3 render.py --preset draft                 quick look, 640x360
  python3 render.py --preset laptop                1280x720
  python3 render.py --preset final                 1920x1080, for the render machine
  python3 render.py --preset final --shots sh060   one shot only
  python3 render.py --preset final --edit-only     sound and edit from frames already rendered

Finished frames are kept in out/, so running the same command again continues a stopped render.
After changing code, add --force to redo the chosen shots.
"""
import argparse
import importlib.util
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SIZES = {"draft": (640, 360), "laptop": (1280, 720), "final": (1920, 1080), "final4k": (3840, 2160)}


def find_blender():
    for c in (os.environ.get("BLENDER"), shutil.which("blender"),
              "/Applications/Blender.app/Contents/MacOS/Blender"):
        if c and Path(c).exists():
            return c
    sys.exit("Blender not found. Put it on PATH or set BLENDER=/path/to/blender")


def blender(exe, script, args, log):
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w") as f:
        r = subprocess.run([exe, "-b", "--factory-startup", "--python-exit-code", "3", "-P", str(script), "--",
                            *map(str, args)], stdout=f, stderr=subprocess.STDOUT)
    if r.returncode:
        raise SystemExit(f"{script.name} {args[0]} failed, see {log}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sequence", default="stories/nguyen-huu-canh/halo-jump")
    ap.add_argument("--preset", choices=SIZES, default="draft")
    ap.add_argument("--shots", nargs="*", help="default: all")
    ap.add_argument("--jobs", type=int, default=1, help="shots rendered at once; each needs its own GPU memory")
    ap.add_argument("--force", action="store_true", help="delete the chosen shots' frames in out/ first")
    ap.add_argument("--edit-only", action="store_true")
    a = ap.parse_args()

    seq = ROOT / a.sequence
    spec = importlib.util.spec_from_file_location("timeline", seq / "timeline.py")
    tl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tl)
    shots = dict(tl.SHOTS)
    chosen = a.shots or list(shots)
    unknown = set(chosen) - set(shots)
    if unknown:
        sys.exit(f"unknown shots: {', '.join(sorted(unknown))}")
    exe = find_blender()
    if not shutil.which("ffmpeg"):
        sys.exit("ffmpeg not found on PATH")
    out = ROOT / "out" / seq.name / a.preset

    def have(name):
        return len(list((out / name).glob("[0-9]*.png")))

    def shoot(name):
        if a.force and (out / name).exists():
            shutil.rmtree(out / name)
        todo = shots[name] - have(name)
        if todo:
            t = time.time()
            blender(exe, seq / "shots.py", [name, a.preset, out], out / "log" / f"{name}.log")
            dt = time.time() - t
            print(f"{name}: {todo} frames in {dt:.0f} s, {dt / todo:.2f} s/frame", flush=True)
        else:
            print(f"{name}: already done", flush=True)

    if not a.edit_only:
        with ThreadPoolExecutor(a.jobs) as pool:
            list(pool.map(shoot, chosen))
    missing = {n: k - have(n) for n, k in shots.items() if have(n) < k}
    if missing:
        print("No edit yet, frames missing:", ", ".join(f"{n} ({k})" for n, k in missing.items()))
        return

    w, h = SIZES[a.preset]
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(lambda j: blender(exe, *j), [
            (seq / "audio.py", [out / "audio"], out / "log" / "audio.log"),
            (seq / "titles.py", [w, h, out / "titles"], out / "log" / "titles.log")]))
    cmd = ["ffmpeg", "-v", "error", "-y"]
    for n in shots:
        cmd += ["-framerate", str(tl.FPS), "-i", str(out / n / "%04d.png")]
    k = len(shots)
    cmd += ["-i", str(out / "titles/watermark.png")]
    for v in tl.VOICE:
        cmd += ["-i", str(out / "titles" / f"{v[0]}.png")]
    cmd += ["-i", str(out / "audio/mix.wav")]
    total = tl.TOTAL / tl.FPS
    first = shots[next(iter(shots))] / tl.FPS
    g = "".join(f"[{i}:v]" for i in range(k)) + f"concat=n={k}:v=1:a=0,format=gbrp,vignette=PI/5,noise=alls=5:allf=t[v0];"
    g += f"[v0][{k}:v]overlay=enable='gte(t,{first})'[v1];"
    for i, (_, t, subtitle, _) in enumerate(tl.VOICE):
        hold = max(1.3, len(subtitle) * .085)
        g += f"[v{i + 1}][{k + 1 + i}:v]overlay=enable='between(t,{t:.3f},{t + hold:.3f})'[v{i + 2}];"
    g += f"[v{len(tl.VOICE) + 1}]fade=t=in:d=0.5,fade=t=out:st={total - .8:.3f}:d=0.8,format=yuv420p[v]"
    movie = out / f"{seq.name}-{a.preset}.mp4"
    cmd += ["-filter_complex", g, "-map", "[v]", "-map", f"{k + 1 + len(tl.VOICE)}:a", "-c:v", "libx264",
            "-preset", "slow", "-crf", "17", "-c:a", "aac", "-b:a", "256k", "-movflags", "+faststart",
            "-t", f"{total:.3f}", str(movie)]
    subprocess.run(cmd, check=True)
    print(f"Done: {movie}")


main()
