"""Ram-air canopy with suspension lines. Origin sits between the riser ends, flight direction +X."""
import math

import bpy
import numpy as np
from mathutils import Vector

from .core import link, material, mesh_object, principled

SPAN, CHORD, HEIGHT, CELLS = 8.6, 3.1, 5.6, 9


def _fabric():
    m = bpy.data.materials.get("canopy")
    if m:
        return m
    m, n = material("canopy")
    uv = n.new("ShaderNodeSeparateXYZ", {0: n.new("ShaderNodeTexCoord").outputs["UV"]})
    seam = n.math("ABSOLUTE", n.math("SUBTRACT", n.math("FRACT", n.math("MULTIPLY", uv.outputs[0], CELLS)), .5))
    col = n.mix(n.remap(seam, .47, .5), (.085, .105, .060, 1), (.030, .036, .022, 1))
    a = n.new("ShaderNodeBsdfDiffuse", {"Color": col}).outputs[0]
    b = n.new("ShaderNodeBsdfTranslucent", {"Color": col}).outputs[0]
    n.out(n.new("ShaderNodeMixShader", {0: .35, 1: a, 2: b}).outputs[0])
    return m


def _arc(s):
    """Spanwise position s in -1..1 -> (y, z, tilt) on the canopy arc."""
    half = math.radians(34)
    r = SPAN / 2 / half
    a = s * half
    return r * math.sin(a), HEIGHT + r * (math.cos(a) - 1), a


def canopy(parent=None):
    ns, nc = CELLS * 10, 22
    verts, faces, uvs = [], [], []
    for side in (1, -1):
        base = len(verts)
        for i in range(ns + 1):
            s = -1 + 2 * i / ns
            y, z, a = _arc(s)
            cell = abs(math.sin(math.pi * i / ns * CELLS)) ** .6
            edge = 1 - .12 * abs(s) ** 4
            for j in range(nc + 1):
                c = j / nc
                t = 2.6 * .16 * (1.48 * math.sqrt(c) - .63 * c - 1.76 * c ** 2 + 1.42 * c ** 3 - .51 * c ** 4)
                h = (t * (.80 + .20 * cell) if side > 0 else -t * .18 * (1 + .6 * (1 - cell))) * CHORD * .75
                x = CHORD * (.32 - c * edge)
                h += -.10 * c * CHORD * .35
                verts.append((x, y + math.sin(a) * h, z + math.cos(a) * h))
                uvs.append((i / ns, c))
        for i in range(ns):
            for j in range(nc):
                q = (base + i * (nc + 1) + j, base + (i + 1) * (nc + 1) + j, base + (i + 1) * (nc + 1) + j + 1, base + i * (nc + 1) + j + 1)
                faces.append(q if side > 0 else tuple(reversed(q)))
    ob = mesh_object("canopy", verts, faces, _fabric(), parent)
    layer = ob.data.uv_layers.new(name="UVMap")
    for loop in ob.data.loops:
        layer.data[loop.index].uv = uvs[loop.vertex_index]
    # Lines: four rows per rib, meeting at the slider and then at the risers.
    cu = bpy.data.curves.new("lines", "CURVE")
    cu.dimensions, cu.bevel_depth, cu.bevel_resolution = "3D", .0035, 0
    def line(a, b):
        sp = cu.splines.new("POLY")
        sp.points.add(1)
        sp.points[0].co, sp.points[1].co = (*a, 1), (*b, 1)
    for i in range(0, CELLS + 1):
        y, z, _ = _arc(-1 + 2 * i / CELLS)
        sgn = 1 if y > 0 else -1
        for row, c in enumerate((.06, .32, .58, .84)):
            line((.02 - row * .03, sgn * .27, 1.25), (CHORD * (.32 - c), y, z - .03))
    for sgn in (1, -1):
        for x in (.03, -.07):
            line((x, sgn * .14, 0), (x, sgn * .27, 1.25))
        line((.05, sgn * .30, .35), (-CHORD * .66, sgn * SPAN * .42, _arc(.9)[1] - .1))
    cu.materials.append(principled("line", (.30, .31, .26), .9))
    lines = link(bpy.data.objects.new("lines", cu), ob)
    sl = mesh_object("slider", [(-.16, -.27, 1.25), (.10, -.27, 1.25), (.10, .27, 1.25), (-.16, .27, 1.25)], [(0, 1, 2, 3)], _fabric(), ob)
    return ob
