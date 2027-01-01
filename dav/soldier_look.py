"""Surfaces of the paratrooper: uniform, gloves, boots and gear. Patterns use rest-pose metres."""
import bpy
import bmesh
import numpy as np
from mathutils.kdtree import KDTree

from .core import material


def _rest(n):
    return n.new("ShaderNodeAttribute", attribute_name="rest").outputs["Vector"]


def _value(n, name):
    return n.new("ShaderNodeAttribute", attribute_name=name).outputs["Fac"]


def _scaled(n, vec, k):
    return n.new("ShaderNodeVectorMath", {0: vec, 1: k if isinstance(k, tuple) else (k, k, k)},
                 operation="MULTIPLY").outputs[0]


def _weave(n, vec, pitch):
    """Threads on a surface facing any way: sum of sines along the three axes, 0..1."""
    xyz = n.new("ShaderNodeSeparateXYZ", {0: _scaled(n, vec, 6.2832 / pitch)})
    s = [n.math("SINE", o) for o in xyz.outputs]
    return n.math("MULTIPLY_ADD", n.math("ADD", n.math("ADD", s[0], s[1]), s[2]), 1 / 6, .5)


def _surface(n, color, rough, metal, *bumps):
    """bumps: (height, distance in metres), stacked."""
    normal = None
    for h, d in bumps:
        values = {"Strength": .8, "Distance": d, "Height": h}
        if normal:
            values["Normal"] = normal
        normal = n.new("ShaderNodeBump", values).outputs[0]
    values = {"Base Color": color, "Roughness": rough, "Metallic": metal}
    if normal:
        values["Normal"] = normal
    n.out(n.new("ShaderNodeBsdfPrincipled", values).outputs[0])


def _dusty(n, vec, color, amount, dirt=(.070, .056, .038, 1)):
    """Patchy dust. Returns the colour and the dust mask."""
    mask = n.math("MULTIPLY", n.remap(n.noise(vec, 9, 5.0, .62), .46, .70), amount)
    return n.mix(mask, color, dirt), mask


def camo():
    """Four-colour woodland pattern in rest-pose space, so it sticks to the cloth."""
    m, n = material("camo")
    rest = _rest(n)
    col = (.105, .135, .060, 1)
    for i, (c, lim) in enumerate([((.052, .075, .032, 1), .52), ((.105, .066, .036, 1), .575), ((.016, .018, .014, 1), .625)]):
        v = n.new("ShaderNodeVectorMath", {0: rest, 1: (i * 3.1, i * 1.7, i * 5.3)}, operation="ADD").outputs[0]
        col = n.mix(n.remap(n.noise(v, 7.5 + i, 3.0), lim, lim + .012), col, c)
    col, dust = _dusty(n, rest, col, .35)
    _surface(n, col, n.math("MULTIPLY_ADD", dust, .1, .84), 0.0, (n.noise(rest, 70, 3.0), .0025), (_weave(n, rest, .0011), .00006))
    return m


def cloth(name, color, rough):
    m, n = material(name)
    rest = _rest(n)
    col, _ = _dusty(n, rest, (*color, 1), .30)
    _surface(n, col, rough, 0.0, (n.noise(rest, 90, 3.0), .0012), (_weave(n, rest, .0011), .00006))
    return m


# Gear: weave (pitch, depth), grain (scale, depth), dust, worn-edge colour and amount, roughness spread, bare metal.
_GEAR = {
    "webbing": dict(weave=(.0026, .0005), dust=.45, edge=(.27, .27, .17), wear=.22, spread=.10),
    "pack": dict(weave=(.0034, .0007), grain=(55, .0025), dust=.55, edge=(.33, .32, .22), wear=.12, spread=.10),
    "helmet": dict(grain=(420, .0004), dust=.35, edge=(.30, .31, .23), wear=.30, spread=.22),
    "rubber": dict(grain=(260, .0003), dust=.28, edge=(.085, .085, .085), wear=.35, spread=.20),
    "leather": dict(grain=(150, .0007), dust=.30, edge=(.075, .066, .056), wear=.35, spread=.14),
    "sole": dict(grain=(120, .0008), dust=.80, edge=(.060, .055, .048), wear=.50, spread=.15),
    "laces": dict(weave=(.0016, .0003), dust=.25, edge=(.05, .05, .05), wear=.2, spread=.05),
    "steel": dict(grain=(300, .0001), dust=.25, edge=(.62, .63, .64), wear=.50, spread=.30),
    "gunmetal": dict(grain=(500, .0001), dust=.15, edge=(.34, .34, .35), wear=.30, spread=.18, metal=.9),
}


def gear_material(old):
    """Replace a flat Sculta colour by a surface with weave or grain, dust, worn edges and uneven gloss."""
    name = old.name.split(".")[0]
    look = _GEAR.get(name)
    if not look:
        return old
    done = bpy.data.materials.get(f"{name}_worn")
    if done:
        return done
    p = next(x for x in old.node_tree.nodes if x.type == "BSDF_PRINCIPLED").inputs
    color, rough, metal = tuple(p["Base Color"].default_value), p["Roughness"].default_value, p["Metallic"].default_value
    m, n = material(f"{name}_worn")
    rest = _rest(n)
    patch = n.noise(rest, 24, 5.0, .6)

    def shade(k):
        return (*(c * k for c in color[:3]), 1)
    tone = n.mix(n.remap(n.noise(rest, 6, 4.0), .35, .65), shade(.78), shade(1.18))
    edge = n.math("MULTIPLY", n.math("MULTIPLY", _value(n, "wear"), n.remap(n.noise(rest, 70, 5.0, .65), .42, .66)), look["wear"], clamp=True)
    col, dust = _dusty(n, rest, tone, look["dust"])
    col = n.mix(n.math("MULTIPLY", _value(n, "hollow"), .55), col, shade(.35))
    col = n.mix(edge, col, (*look["edge"], 1))
    spread = look["spread"]
    gloss = n.math("MULTIPLY_ADD", patch, spread * 2, rough - spread)
    gloss = n.math("ADD", gloss, n.math("MULTIPLY", dust, .3), clamp=True)
    bumps = []
    if "grain" in look:
        bumps.append((n.noise(rest, look["grain"][0], 3.0), look["grain"][1]))
    if "weave" in look:
        bumps.append((_weave(n, rest, look["weave"][0]), look["weave"][1]))
    if "metal" in look:
        metal = n.math("MULTIPLY_ADD", edge, look["metal"] - metal, metal)
    _surface(n, col, gloss, metal, *bumps)
    return m


def finish(ob, longest=.022, reach=.0045):
    """Bake where edges wear and where dirt gathers, then swap the materials."""
    me = ob.data
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    bmesh.ops.triangulate(bm, faces=bm.faces)
    for _ in range(4):
        long = [e for e in bm.edges if e.calc_length() > longest]
        if not long:
            break
        bmesh.ops.subdivide_edges(bm, edges=long, cuts=1)
        bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 3])
    points = {1: [], -1: []}
    for e in bm.edges:
        if len(e.link_faces) == 2:
            a = e.calc_face_angle_signed(0)
            if abs(a) > .30:
                p, q = e.verts[0].co.copy(), e.verts[1].co.copy()
                points[1 if a > 0 else -1] += [p, q, (p + q) / 2]
    near = {}
    for side, pts in points.items():
        near[side] = np.zeros(len(bm.verts), dtype=np.float32)
        if pts:
            tree = KDTree(len(pts))
            for i, p in enumerate(pts):
                tree.insert(p, i)
            tree.balance()
            near[side][:] = [np.exp(-(tree.find(v.co)[2] / reach) ** 2) for v in bm.verts]
    bm.to_mesh(me)
    bm.free()
    if "custom_normal" in me.attributes:
        me.attributes.remove(me.attributes["custom_normal"])
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    me.set_sharp_from_angle(angle=.70)
    for name, side in (("wear", 1), ("hollow", -1)):
        me.attributes.new(name, "FLOAT", "POINT").data.foreach_set("value", near[side])
    co = np.empty(len(me.vertices) * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co)
    me.attributes.new("rest", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", co)
    bpy.context.view_layer.objects.active = ob
    mod = ob.modifiers.new("weighted", "WEIGHTED_NORMAL")
    mod.keep_sharp = True
    bpy.ops.object.modifier_apply(modifier=mod.name)
    for i, m in enumerate(me.materials):
        if m:
            me.materials[i] = gear_material(m)
