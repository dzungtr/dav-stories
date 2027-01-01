"""Renders the fiction watermark and the subtitles as transparent PNGs.
blender -b --factory-startup -P titles.py -- <width> <height> <output folder>
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[2]), str(HERE)]

import bpy  # noqa: E402
from mathutils import Quaternion  # noqa: E402

from dav.core import camera, emission, link, reset  # noqa: E402
from timeline import VOICE  # noqa: E402

width, height, out = sys.argv[sys.argv.index("--") + 1:]
scene = reset(1)
r = scene.render
r.engine = "BLENDER_EEVEE"
r.resolution_x, r.resolution_y = int(width), int(height)
r.film_transparent = True
r.image_settings.file_format, r.image_settings.color_mode = "PNG", "RGBA"
scene.view_settings.view_transform = "Standard"
cam = camera()
cam.data.type, cam.data.ortho_scale = "ORTHO", 16
cam.location, cam.rotation_quaternion = (0, 0, 10), Quaternion()


def card(name, body, size, x, y, align, gray, alpha_shadow=True):
    made = []
    for dx, dy, z, c in ((.018, -.018, 0, 0), (0, 0, .1, gray)) if alpha_shadow else ((0, 0, .1, gray),):
        cu = bpy.data.curves.new("t", "FONT")
        cu.body, cu.size, cu.align_x, cu.align_y = body, size, align, "CENTER"
        cu.materials.append(emission("t", (c, c, c), 1))
        ob = link(bpy.data.objects.new("t", cu))
        ob.location = (x + dx, y + dy, z)
        made.append(ob)
    r.filepath = str(Path(out).resolve() / f"{name}.png")
    bpy.ops.render.render(write_still=True)
    for ob in made:
        bpy.data.objects.remove(ob)


card("watermark", "PHIM HƯ CẤU", .22, 7.6, 4.15, "RIGHT", .55)
for name, _, subtitle, _ in VOICE:
    card(name, subtitle, .40, 0, -3.75, "CENTER", .95)
