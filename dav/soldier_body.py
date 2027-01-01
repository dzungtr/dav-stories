"""Body of the paratrooper: skeleton, uniform mesh and five-finger gloves. Boots and gear come from Sculta."""
import math

import bpy
import bmesh
import numpy as np
from mathutils import Vector
from mathutils.noise import fractal, noise

from .core import link
from .soldier_look import camo, cloth

# Rest pose: feet at z=0, facing +X, left side +Y. name: (parent, head, tail, skin radius)
_SIDE = {
    "upperarm": ("chest", (0, .185, 1.415), (0, .395, 1.215), .062),
    "forearm": ("upperarm", (0, .395, 1.215), (.02, .575, 1.010), .050),
    "hand": ("forearm", (.02, .575, 1.010), (.035, .645, .925), .040),
    "thigh": ("pelvis", (0, .095, .930), (.015, .130, .500), .090),
    "shin": ("thigh", (.015, .130, .500), (-.015, .150, .095), .064),
    "foot": ("shin", (-.015, .150, .095), (.165, .170, .035), .050),
}
BONES = {
    "pelvis": (None, (0, 0, .930), (0, 0, 1.060), .140),
    "spine": ("pelvis", (0, 0, 1.060), (0, 0, 1.220), .140),
    "chest": ("spine", (0, 0, 1.220), (0, 0, 1.450), .150),
    "head": ("chest", (0, 0, 1.470), (0, 0, 1.700), .090),
}
for _n, (_p, _h, _t, _r) in _SIDE.items():
    for _s, _k in (("l", 1), ("r", -1)):
        BONES[f"{_n}_{_s}"] = (_p if _p in BONES else f"{_p}_{_s}",
                               (_h[0], _h[1] * _k, _h[2]), (_t[0], _t[1] * _k, _t[2]), _r)
ROOT_Z = 0.930

# Fingers, thumb first: knuckle (along the hand, toward the thumb side), fan angle, three lengths, radius.
_DIGITS = [((.030, .024), 0, (.038, .029, .022), .0120),
           ((.092, .0325), 5, (.041, .025, .020), .0103),
           ((.096, .0108), 1.5, (.045, .028, .021), .0105),
           ((.092, -.0108), -2, (.041, .026, .020), .0103),
           ((.084, -.0315), -6, (.033, .020, .018), .0094)]


def _hand_axes(k):
    """Along the hand, toward the thumb, and out of the palm. k: 1 left, -1 right."""
    _, h, t, _ = BONES["hand_l" if k > 0 else "hand_r"]
    along = (Vector(t) - Vector(h)).normalized()
    thumb = Vector((1, 0, 0))
    thumb = (thumb - along * thumb.dot(along)).normalized()
    palm = along.cross(thumb) * k
    return along, thumb, palm


def _fingers():
    """name: (parent, head, tail, radius, direction the joint curls toward)"""
    out = {}
    for s, k in (("l", 1), ("r", -1)):
        along, thumb, palm = _hand_axes(k)
        wrist = Vector(BONES[f"hand_{s}"][1])
        for i, ((a, b), fan, lengths, r) in enumerate(_DIGITS):
            p = wrist + along * a + thumb * b
            if i == 0:
                p += palm * .008
                d = (along * .72 + thumb * .60 + palm * .34).normalized()
                curl = palm * .55 - thumb * .80
            else:
                d = along * math.cos(math.radians(fan)) + thumb * math.sin(math.radians(fan))
                curl = palm
            curl = (curl - d * curl.dot(d)).normalized()
            parent = f"hand_{s}"
            for j, n in enumerate(lengths):
                name = f"finger{i}{'abc'[j]}_{s}"
                out[name] = (parent, p, p + d * n, r * (1 - .09 * j), curl)
                parent, p = name, p + d * n
    return out


FINGERS = _fingers()


def _limb(bm, a, b, ra, rb, flat=1.0, steps=10, ring=16):
    """Closed tapered capsule from a to b."""
    a, b = Vector(a), Vector(b)
    q = (b - a).to_track_quat("Z", "X")
    length = (b - a).length
    rows = []
    prof = [(-ra * math.cos(t * math.pi / 8), ra * math.sin(t * math.pi / 8)) for t in range(1, 4)]
    prof += [(length * i / steps, ra + (rb - ra) * i / steps) for i in range(steps + 1)]
    prof += [(length + rb * math.sin(t * math.pi / 8), rb * math.cos(t * math.pi / 8)) for t in range(1, 4)]
    for z, r in prof:
        rows.append([bm.verts.new(a + q @ Vector((r * math.cos(k * math.tau / ring),
                                                 r * flat * math.sin(k * math.tau / ring), z))) for k in range(ring)])
    for r0, r1 in zip(rows, rows[1:]):
        for k in range(ring):
            bm.faces.new((r0[k], r0[(k + 1) % ring], r1[(k + 1) % ring], r1[k]))
    bm.faces.new(reversed(rows[0]))
    bm.faces.new(rows[-1])


def _torso(bm):
    ring = 28
    prof = [(.845, .060, .080), (.870, .115, .150), (.930, .128, .170), (1.02, .112, .150), (1.12, .112, .148),
            (1.24, .124, .168), (1.35, .128, .186), (1.42, .112, .180), (1.465, .082, .120), (1.50, .058, .062),
            (1.55, .056, .056)]
    rows = [[bm.verts.new((rx * math.cos(k * math.tau / ring), ry * math.sin(k * math.tau / ring), z))
             for k in range(ring)] for z, rx, ry in prof]
    for r0, r1 in zip(rows, rows[1:]):
        for k in range(ring):
            bm.faces.new((r0[k], r0[(k + 1) % ring], r1[(k + 1) % ring], r1[k]))
    bm.faces.new(reversed(rows[0]))
    bm.faces.new(rows[-1])


def _segment_distance(co, a, b):
    ab = b - a
    t = np.clip(((co - a) @ ab) / (ab @ ab), 0, 1)
    return np.linalg.norm(co - (a + t[:, None] * ab), axis=1)


def _modify(ob, kind, **props):
    bpy.context.view_layer.objects.active = ob
    mod = ob.modifiers.new(kind, kind)
    for a, v in props.items():
        setattr(mod, a, v)
    bpy.ops.object.modifier_apply(modifier=mod.name)


def _fused(name, bm, voxel, factor, iterations):
    """Melt overlapping closed parts into one smooth skin."""
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    ob = link(bpy.data.objects.new(name, me))
    _modify(ob, "REMESH", mode="VOXEL", voxel_size=voxel)
    _modify(ob, "SMOOTH", factor=factor, iterations=iterations)
    ob.data.polygons.foreach_set("use_smooth", [True] * len(ob.data.polygons))
    return ob


def coords(me):
    co = np.empty(len(me.vertices) * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co)
    return co.reshape(-1, 3)


def assign(ob, weights):
    """Vertex groups from {bone: weight per vertex}, normalised."""
    total = sum(weights.values())
    for b, x in weights.items():
        g = ob.vertex_groups.new(name=b)
        x = x / total
        for i in np.nonzero(x > .01)[0]:
            g.add([int(i)], float(x[i]), "REPLACE")


def _glove(k):
    """Palm and five separate fingers. Each finger only follows its own bones, so neighbours never stick."""
    s = "l" if k > 0 else "r"
    along, thumb, palm = _hand_axes(k)
    wrist = Vector(BONES[f"hand_{s}"][1])

    def at(a, b, c=0.0):
        return wrist + along * a + thumb * b + palm * c
    bm = bmesh.new()
    _limb(bm, at(-.045, 0), at(.012, 0), .034, .030, flat=.86)
    for i in range(1, 5):
        (a, b), _, _, r = _DIGITS[i]
        _limb(bm, at(.006, b * .55), at(a, b), .0165, r * 1.16)
        _limb(bm, at(a - .008, b * .98, -.0065), at(a + .010, b * 1.02, -.0065), .0072, .0060)   # knuckle pad
    _limb(bm, at(.014, .010, .007), at(.052, .027, .010), .0170, .0125)     # ball of the thumb
    _limb(bm, at(.014, -.014, .007), at(.060, -.022, .007), .0140, .0110)   # heel of the hand
    for b, (_, h, t, r, _) in FINGERS.items():
        if b.endswith(s):
            _limb(bm, h, t, r, r * .93, steps=4, ring=14)
    ob = _fused(f"glove_{s}", bm, .0023, .5, 3)
    co = coords(ob.data)
    chains = [np.min([_segment_distance(co, np.array(h), np.array(t)) for b, (_, h, t, _, _) in FINGERS.items()
                      if b.startswith(f"finger{i}") and b.endswith(s)], axis=0) for i in range(5)]
    nearest = np.argmin(chains, axis=0)
    w = {}
    for b in (f"forearm_{s}", f"hand_{s}"):
        _, h, t, _ = BONES[b]
        w[b] = 1 / (_segment_distance(co, np.array(h), np.array(t)) / .030 + .05) ** 7
    for b, (_, h, t, r, _) in FINGERS.items():
        if b.endswith(s):
            own = nearest == int(b[6])
            w[b] = own / (_segment_distance(co, np.array(h), np.array(t)) / r + .05) ** 7
    assign(ob, w)
    ob.data.materials.append(bpy.data.materials.get("glove") or cloth("glove", (.034, .037, .026), .82))
    return ob


def _uniform():
    bm = bmesh.new()
    _torso(bm)
    _limb(bm, (.012, 0, 1.56), (.012, 0, 1.665), .082, .088, flat=.88)
    for k in (1, -1):
        def p(x, y, z):
            return (x, y * k, z)
        _limb(bm, p(0, .165, 1.405), p(0, .395, 1.215), .070, .056)
        _limb(bm, p(0, .395, 1.215), p(.018, .560, 1.026), .057, .043)
        _limb(bm, p(0, .098, .900), p(.015, .130, .500), .098, .068)
        _limb(bm, p(.015, .130, .500), p(-.006, .147, .345), .072, .070)
        _limb(bm, p(-.006, .147, .345), p(-.012, .150, .255), .070, .044)   # bloused into the boot
    ob = _fused("soldier_body", bm, .0095, .6, 7)
    me = ob.data
    # Cloth folds: stretched noise, strongest near the joints, none on the head.
    joints = [Vector(BONES[b][1]) for b in BONES if b.split("_")[0] in ("forearm", "shin", "thigh", "upperarm")]
    normals = [v.normal.copy() for v in me.vertices]   # reading them while moving vertices recomputes all of them
    for v, normal in zip(me.vertices, normals):
        c = v.co
        if c.z < .28 or c.z > 1.5:
            continue
        near = max(math.exp(-((c - j).length / .11) ** 2) for j in joints)
        q = Vector((c.x * 9, c.y * 9, c.z * 26))
        fold = 1 - abs(noise(q + Vector((fractal(c * 6, 1, 2, 3) * 2,) * 3)))
        v.co += normal * ((fold - .72) * (.007 + .016 * near))
    me.materials.append(camo())
    me.materials.append(cloth("balaclava", (.014, .015, .013), .95))
    for f in me.polygons:
        f.material_index = 1 if f.center.z > 1.50 else 0
    # Weights fall off with distance measured in bone radii.
    co = coords(me)
    w = {}
    for b, (_, h, t, r) in BONES.items():
        w[b] = 1 / (_segment_distance(co, np.array(h), np.array(t)) / r + .05) ** 7
        if b.endswith("_l"):
            w[b] *= co[:, 1] > -.004
        elif b.endswith("_r"):
            w[b] *= co[:, 1] < .004
    assign(ob, w)
    return ob


def rest_attribute(me):
    """Rest-pose position in metres, so that patterns stick to a bending surface."""
    me.attributes.new("rest", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", coords(me).reshape(-1))


def join(parts):
    bpy.ops.object.select_all(action="DESELECT")
    for o in parts:
        o.select_set(True)
    bpy.context.view_layer.objects.active = parts[0]
    bpy.ops.object.join()
    return parts[0]


def body():
    ob = join([_uniform(), _glove(1), _glove(-1)])
    rest_attribute(ob.data)
    return ob
