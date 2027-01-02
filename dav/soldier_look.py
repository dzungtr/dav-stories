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


def camo(name="camo", shift=(0, 0, 0), tone=1.0):
    """Light grey cloth with mid-grey patches and thin charcoal slashes lying across the body. tone: darker below 1."""
    m, n = material(name)
    rest = _rest(n)
    pattern = n.new("ShaderNodeVectorMath", {0: rest, 1: shift}, operation="ADD").outputs[0]
    bend = n.new("ShaderNodeTexNoise", {"Vector": pattern, "Scale": 6.0, "Detail": 2.0}).outputs["Color"]
    warp = n.new("ShaderNodeVectorMath", {0: pattern, 1: _scaled(n, bend, .10)}, operation="ADD").outputs[0]

    def field(offset, scale, stretch, detail):
        v = n.new("ShaderNodeVectorMath", {0: _scaled(n, warp, stretch), 1: offset}, operation="ADD").outputs[0]
        return n.noise(v, scale, detail, .5)
    col = (.300, .288, .282, 1)
    for offset, scale, stretch, lim, c in [((3.1, 1.7, 5.3), 9, (1, 1, 1.9), .525, (.150, .150, .160, 1)),
                                           ((7.7, 4.1, 2.2), 11, (1, 1, 1.9), .60, (.420, .405, .395, 1))]:
        col = n.mix(n.remap(field(offset, scale, stretch, 2.0), lim, lim + .010), col, c)
    slash = n.remap(field((1.3, 8.8, 6.1), 10.5, (.95, .95, 3.0), 2.5), .600, .610)
    col = n.mix(slash, col, (.022, .019, .020, 1))
    if tone != 1:
        col = _scaled(n, col, tone)
    col, dust = _dusty(n, rest, col, .12, tuple(c * tone for c in (.26, .23, .19)) + (1,))
    _surface(n, col, n.math("MULTIPLY_ADD", dust, .1, .84), 0.0, (n.noise(rest, 70, 3.0), .0016), (_weave(n, rest, .0011), .00006))
    return m


SKIN = (.430, .240, .148)


def paint(me, color, hair):
    """Skin colour and density of short hair, per vertex."""
    rgba = np.concatenate([np.asarray(color), np.ones((len(color), 1))], 1).astype(np.float32)
    me.color_attributes.new("paint", "FLOAT_COLOR", "POINT").data.foreach_set("color", rgba.reshape(-1))
    me.attributes.new("hair", "FLOAT", "POINT").data.foreach_set("value", np.asarray(hair, dtype=np.float32))


def skin():
    """Colour and hair come from paint(). Pores, blotches and single hairs are added here."""
    done = bpy.data.materials.get("skin")
    if done:
        return done
    m, n = material("skin")
    rest = _rest(n)
    col = n.new("ShaderNodeAttribute", attribute_name="paint").outputs["Color"]
    col = n.mix(n.math("MULTIPLY", n.remap(n.noise(rest, 60, 6.0, .7), .40, .70), .22), col, (.33, .15, .095, 1))
    strands = n.noise(_scaled(n, rest, (1, 1, .28)), 2600, 2.0, .6)
    hair = _value(n, "hair")
    hair = n.math("MULTIPLY", n.remap(n.math("ADD", hair, n.math("MULTIPLY", n.math("SUBTRACT", strands, .5), 1.5)), .28, .62),
                  n.remap(hair, .05, .30))
    col = n.mix(hair, col, (.014, .011, .010, 1))
    pores = n.noise(rest, 1100, 3.0, .7)
    bump = n.new("ShaderNodeBump", {"Strength": .6, "Distance": .0004, "Height": pores})
    bump = n.new("ShaderNodeBump", {"Strength": .4, "Distance": .0010, "Height": n.noise(rest, 160, 4.0), "Normal": bump.outputs[0]})
    gloss = n.math("MULTIPLY_ADD", n.noise(rest, 90, 4.0), .24, .46)
    gloss = n.math("MULTIPLY_ADD", hair, .2, gloss)
    n.out(n.new("ShaderNodeBsdfPrincipled", {"Base Color": col, "Roughness": gloss, "Normal": bump.outputs[0],
                                             "Specular IOR Level": .35, "Subsurface Weight": .06,
                                             "Subsurface Radius": (.006, .002, .001), "Subsurface Scale": 1.0}).outputs[0])
    return m


def eye():
    done = bpy.data.materials.get("eye")
    if done:
        return done
    m, n = material("eye")
    col = n.new("ShaderNodeAttribute", attribute_name="paint").outputs["Color"]
    n.out(n.new("ShaderNodeBsdfPrincipled", {"Base Color": col, "Roughness": .12}).outputs[0])
    return m


def cloth(name, color, rough, dust=.08):
    m, n = material(name)
    rest = _rest(n)
    col, _ = _dusty(n, rest, (*color, 1), dust)
    _surface(n, col, rough, 0.0, (n.noise(rest, 90, 3.0), .0012), (_weave(n, rest, .0011), .00006))
    return m


# Gear: weave (pitch, depth), grain (scale, depth), dust, worn-edge colour and amount, roughness spread, bare metal.
_GEAR = {
    "webbing": dict(weave=(.0026, .0005), dust=.15, edge=(.20, .21, .18), wear=.15, spread=.10),
    "pack": dict(weave=(.0034, .0007), grain=(55, .0025), dust=.20, edge=(.24, .24, .21), wear=.12, spread=.10),
    "strap": dict(weave=(.0022, .0004), dust=.20, edge=(.07, .07, .07), wear=.25, spread=.08),
    "olive": dict(grain=(260, .0003), dust=.10, edge=(.14, .16, .09), wear=.35, spread=.15),
    "rubber": dict(grain=(260, .0003), dust=.28, edge=(.085, .085, .085), wear=.35, spread=.20),
    "leather": dict(grain=(150, .0007), dust=.30, edge=(.075, .066, .056), wear=.35, spread=.14),
    "sole": dict(grain=(120, .0008), dust=.80, edge=(.060, .055, .048), wear=.50, spread=.15),
    "laces": dict(weave=(.0016, .0003), dust=.25, edge=(.05, .05, .05), wear=.2, spread=.05),
    "steel": dict(grain=(300, .0001), dust=.25, edge=(.62, .63, .64), wear=.50, spread=.30),
    "gunmetal": dict(grain=(500, .0001), dust=.05, edge=(.20, .20, .21), wear=.16, spread=.12, metal=.9),
}


def gear_material(old):
    """Replace a flat Sculta colour by a surface with weave or grain, dust, worn edges and uneven gloss."""
    name = old.name.split(".")[0]
    if name == "camo":
        return bpy.data.materials.get("camo_kit") or camo("camo_kit", (2.9, 6.3, 4.4))   # cut from another part of the roll
    if name == "camo_dark":                                # heavier cloth of the vest, so that it stands apart from the shirt
        return bpy.data.materials.get("camo_vest") or camo("camo_vest", (5.3, 1.9, 7.7), .42)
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
