"""Paratrooper: body mesh and skeleton built here, gear from assets/paratrooper (Sculta)."""
import math

import bpy
import bmesh
import numpy as np
from mathutils import Matrix, Quaternion, Vector
from mathutils.noise import fractal, noise

from .core import ROOT, import_glb, link, material

GEAR = ROOT / "assets/paratrooper/paratrooper_gear.glb"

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


def _camo():
    """Four-colour woodland pattern in rest-pose space, so it sticks to the cloth."""
    m, n = material("camo")
    co = n.new("ShaderNodeTexCoord").outputs["Generated"]
    vec = n.new("ShaderNodeVectorMath", {0: co, 1: (.45, 1.3, 1.75)}, operation="MULTIPLY").outputs[0]
    col = (.105, .135, .060, 1)
    for i, (c, lim) in enumerate([((.052, .075, .032, 1), .52), ((.105, .066, .036, 1), .575), ((.016, .018, .014, 1), .625)]):
        v = n.new("ShaderNodeVectorMath", {0: vec, 1: (i * 3.1, i * 1.7, i * 5.3)}, operation="ADD").outputs[0]
        col = n.mix(n.remap(n.noise(v, 7.5 + i, 3.0), lim, lim + .012), col, c)
    bump = n.new("ShaderNodeBump", {"Strength": .25, "Distance": .004, "Height": n.noise(vec, 60, 3.0)})
    n.out(n.new("ShaderNodeBsdfPrincipled", {"Base Color": col, "Roughness": .88,
                                             "Normal": bump.outputs[0]}).outputs[0])
    return m


def _plain(name, color, rough):
    m, n = material(name)
    n.out(n.new("ShaderNodeBsdfPrincipled", {"Base Color": (*color, 1), "Roughness": rough}).outputs[0])
    return m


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


def _body_mesh():
    bm = bmesh.new()
    _torso(bm)
    _limb(bm, (.012, 0, 1.56), (.012, 0, 1.665), .082, .088, flat=.88)
    for k in (1, -1):
        def p(x, y, z):
            return (x, y * k, z)
        _limb(bm, p(0, .165, 1.405), p(0, .395, 1.215), .070, .056)
        _limb(bm, p(0, .395, 1.215), p(.018, .560, 1.026), .057, .043)
        _limb(bm, p(.020, .572, 1.012), p(.030, .622, .952), .036, .040, flat=.62)
        _limb(bm, p(.030, .618, .955), p(.040, .668, .893), .034, .022, flat=.7)
        _limb(bm, p(.045, .575, .990), p(.075, .605, .930), .017, .014)
        _limb(bm, p(0, .098, .900), p(.015, .130, .500), .098, .068)
        _limb(bm, p(.015, .130, .500), p(-.010, .148, .205), .072, .058)
        _limb(bm, p(-.012, .148, .250), p(-.015, .150, .080), .057, .052)
        _limb(bm, p(-.040, .148, .050), p(.120, .168, .045), .049, .046, flat=.85)
        _limb(bm, p(.100, .165, .045), p(.165, .172, .040), .046, .036, flat=.8)
    me = bpy.data.meshes.new("soldier_body")
    bm.to_mesh(me)
    bm.free()
    ob = link(bpy.data.objects.new("soldier_body", me))
    bpy.context.view_layer.objects.active = ob
    for kind, props in (("REMESH", {"mode": "VOXEL", "voxel_size": .0095}), ("SMOOTH", {"factor": .6, "iterations": 7})):
        mod = ob.modifiers.new(kind, kind)
        for a, v in props.items():
            setattr(mod, a, v)
        bpy.ops.object.modifier_apply(modifier=mod.name)
    me = ob.data
    # Cloth folds: stretched noise, strongest near the joints, none on boots, gloves and head.
    joints = [Vector(BONES[b][1]) for b in BONES if b.split("_")[0] in ("forearm", "shin", "thigh", "upperarm")]
    for v in me.vertices:
        c = v.co
        if c.z < .22 or c.z > 1.5 or abs(c.y) > .57:
            continue
        near = max(math.exp(-((c - j).length / .11) ** 2) for j in joints)
        q = Vector((c.x * 9, c.y * 9, c.z * 26))
        fold = 1 - abs(noise(q + Vector((fractal(c * 6, 1, 2, 3) * 2,) * 3)))
        v.co += v.normal * ((fold - .72) * (.007 + .016 * near))
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    me.materials.append(_camo())
    me.materials.append(_plain("boot", (.022, .020, .016), .6))
    me.materials.append(_plain("glove", (.030, .034, .022), .85))
    me.materials.append(_plain("balaclava", (.014, .015, .013), .95))
    for f in me.polygons:
        c = f.center
        f.material_index = 3 if c.z > 1.50 else 1 if c.z < .225 else 2 if abs(c.y) > .565 else 0
    # Weights fall off with distance measured in bone radii.
    co = np.empty(len(me.vertices) * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    w = {}
    for b, (_, h, t, r) in BONES.items():
        w[b] = 1 / (_segment_distance(co, np.array(h), np.array(t)) / r + .05) ** 7
        if b.endswith("_l"):
            w[b] *= co[:, 1] > -.004
        elif b.endswith("_r"):
            w[b] *= co[:, 1] < .004
    total = sum(w.values())
    for b, x in w.items():
        g = ob.vertex_groups.new(name=b)
        x = x / total
        for i in np.nonzero(x > .01)[0]:
            g.add([int(i)], float(x[i]), "REPLACE")
    return me, ob


_cache = {}  # first soldier of the scene; the others are linked copies


def _armature_data():
    arm = bpy.data.armatures.new("soldier")
    ob = link(bpy.data.objects.new("soldier", arm))
    bpy.context.view_layer.objects.active = ob
    bpy.ops.object.mode_set(mode="EDIT")
    for b, (p, h, t, _) in BONES.items():
        e = arm.edit_bones.new(b)
        e.head, e.tail = h, t
        if p:
            e.parent = arm.edit_bones[p]
    bpy.ops.object.mode_set(mode="OBJECT")
    return ob


class Soldier:
    """One paratrooper. The armature object is the handle to place and animate."""

    def __init__(self, name="soldier", hide=()):
        if not _cache:
            arm = _armature_data()
            _, body = _body_mesh()
            gear = [o for o in import_glb(GEAR) if o.type == "MESH"]
            for o in gear:
                mw = o.matrix_world.copy()
                o.parent = None
                o.data = o.data.copy()  # Sculta shares one mesh between mirrored parts
                o.data.transform(mw)
                o.matrix_world = Matrix()
            _cache.update(arm=arm, body=body, gear=gear)
            self.ob, self.body, parts = arm, body, gear
        else:
            self.ob = link(_cache["arm"].copy())
            self.ob.animation_data_clear()
            self.body = link(_cache["body"].copy())
            parts = [link(g.copy()) for g in _cache["gear"]]
            self.body.modifiers.clear()
        self.ob.name = name
        self.body.parent = self.ob
        self.body.modifiers.new("arm", "ARMATURE").object = self.ob
        self.gear = {}
        for o in parts:
            bone, part = o.name.split(".")[0].split("__")
            self.gear[part] = o
            o.hide_render = part in hide
            o.parent, o.parent_type, o.parent_bone = self.ob, "BONE", bone
            b = self.ob.data.bones[bone]
            o.matrix_parent_inverse = (b.matrix_local @ Matrix.Translation((0, b.length, 0))).inverted()
            o.matrix_basis = Matrix()
        self.ob.rotation_mode = "QUATERNION"
        for pb in self.ob.pose.bones:
            pb.rotation_mode = "QUATERNION"
        self._last = {}

    def pose(self, frame=None, lean=(0, 0, 0), bend=(0, 0, 0), head=(0, 0, 0), lift=0.0, **limbs):
        """lean/bend/head: degrees about X, Y, Z of the soldier's own axes, for pelvis, upper body and head.
        limbs: bone name -> direction the bone points, for example thigh_l=(1, 0, -0.3)."""
        def rot(e):
            return (Quaternion((0, 0, 1), math.radians(e[2])) @ Quaternion((0, 1, 0), math.radians(e[1]))
                    @ Quaternion((1, 0, 0), math.radians(e[0])))
        delta = {}
        bones = self.ob.data.bones
        for b, (p, h, t, _) in BONES.items():
            base = delta[p] if p else Quaternion()
            if b == "pelvis":
                d = rot(lean)
            elif b in ("spine", "chest"):
                half = tuple(x / 2 for x in bend)
                d = base @ rot(half)
            elif b == "head":
                d = base @ rot(head)
            elif b in limbs:
                now = base @ (Vector(t) - Vector(h)).normalized()
                d = now.rotation_difference(Vector(limbs[b]).normalized()) @ base
            else:
                d = base
            delta[b] = d
            rest = bones[b].matrix_local.to_quaternion()
            local = rest.inverted() @ base.inverted() @ d @ rest
            last = self._last.get(b)
            if last and last.dot(local) < 0:
                local.negate()
            self._last[b] = local.copy()
            pb = self.ob.pose.bones[b]
            pb.rotation_quaternion = local
            if frame is not None:
                pb.keyframe_insert("rotation_quaternion", frame=frame)
        pb = self.ob.pose.bones["pelvis"]
        pb.location = bones["pelvis"].matrix_local.to_quaternion().inverted() @ Vector((0, 0, lift))
        if frame is not None:
            pb.keyframe_insert("location", frame=frame)

    def place(self, loc, rot=(0, 0, 0), frame=None):
        """rot: degrees, same order as pose(). Location is the point between the feet in the rest pose."""
        q = (Quaternion((0, 0, 1), math.radians(rot[2])) @ Quaternion((0, 1, 0), math.radians(rot[1]))
             @ Quaternion((1, 0, 0), math.radians(rot[0])))
        last = self._last.get("_ob")
        if last and last.dot(q) < 0:
            q.negate()
        self._last["_ob"] = q.copy()
        self.ob.location, self.ob.rotation_quaternion = loc, q
        if frame is not None:
            self.ob.keyframe_insert("location", frame=frame)
            self.ob.keyframe_insert("rotation_quaternion", frame=frame)


# --- poses -----------------------------------------------------------------

def stand(phase=0.0):
    a = math.sin(phase) * .03
    return dict(bend=(0, 4 + a * 40, 0), head=(0, 4, a * 90), lift=-.012,
                upperarm_l=(.05 + a, .22, -1), forearm_l=(.42, .02, -1), hand_l=(.5, -.05, -1),
                upperarm_r=(.05 - a, -.22, -1), forearm_r=(.42, -.02, -1), hand_r=(.5, .05, -1),
                thigh_l=(.06, .09, -1), shin_l=(-.05, .05, -1), foot_l=(1, .12, -.3),
                thigh_r=(-.02, -.09, -1), shin_r=(-.06, -.05, -1), foot_r=(1, -.12, -.3))


def brace(phase=0.0):
    """Leaning toward the ramp edge, one leg forward."""
    a = math.sin(phase) * .04
    return dict(lean=(0, 20, 0), bend=(0, 12 + a * 60, 0), head=(0, -22, a * 80), lift=-.07,
                upperarm_l=(-.25 + a, .42, -1), forearm_l=(.35, .15, -1), hand_l=(.4, .05, -1),
                upperarm_r=(-.20 - a, -.42, -1), forearm_r=(.40, -.15, -1), hand_r=(.4, -.05, -1),
                thigh_l=(.62, .08, -1), shin_l=(-.18, .02, -1), foot_l=(1, .1, -.3),
                thigh_r=(-.28, -.08, -1), shin_r=(-.62, -.04, -1), foot_r=(1, -.1, -.55))


def run(phase):
    """One stride per 2*pi of phase."""
    s, c = math.sin(phase), math.cos(phase)
    def leg(s, c, y):
        fwd = .75 * s
        knee = -.15 - .95 * max(0, c) - .25 * max(0, -s)
        return (fwd + .1, y, -1), (fwd + knee - .1, y * .5, -1), (1, y, -.35 - .5 * max(0, -s))
    tl, sl, fl = leg(s, c, .07)
    tr, sr, fr = leg(-s, -c, -.07)
    return dict(lean=(0, 17, 0), bend=(0, 10, s * 9), head=(0, -18, 0), lift=-.05 + .035 * abs(c),
                thigh_l=tl, shin_l=sl, foot_l=fl, thigh_r=tr, shin_r=sr, foot_r=fr,
                upperarm_l=(-.6 * s - .1, .35, -1), forearm_l=(-.6 * s + .9, .1, -.55), hand_l=(-.6 * s + 1, 0, -.4),
                upperarm_r=(.6 * s - .1, -.35, -1), forearm_r=(.6 * s + .9, -.1, -.55), hand_r=(.6 * s + 1, 0, -.4))


def freefall(t=0.0):
    """Stable belly-down arch. Use with the body pitched 90 degrees: soldier +X then points at the ground."""
    w = math.sin(t * 5.1) * .05
    v = math.sin(t * 6.7 + 1) * .05
    return dict(bend=(0, -14, 0), head=(0, -34, v * 60),
                upperarm_l=(-.42 + w, 1, .28), forearm_l=(-.50 + w, .35, 1), hand_l=(-.45, .15, 1),
                upperarm_r=(-.42 + v, -1, .28), forearm_r=(-.50 + v, -.35, 1), hand_r=(-.45, -.15, 1),
                thigh_l=(-.34 + v, .42, -1), shin_l=(-1.0 + w, .22, -.72), foot_l=(-.75, .1, -1),
                thigh_r=(-.34 + w, -.42, -1), shin_r=(-1.0 + v, -.22, -.72), foot_r=(-.75, -.1, -1))


def hang(t=0.0):
    """Under canopy, hands up on the steering lines."""
    w = math.sin(t * 1.9) * .06
    return dict(bend=(0, 3, 0), head=(0, 10, w * 120),
                upperarm_l=(.28, .55, .75), forearm_l=(.10, -.25, 1), hand_l=(.05, -.2, 1),
                upperarm_r=(.28, -.55, .75), forearm_r=(.10, .25, 1), hand_r=(.05, .2, 1),
                thigh_l=(.42 + w, .12, -1), shin_l=(-.10 + w, .02, -1), foot_l=(1, .1, -.8),
                thigh_r=(.30 - w, -.12, -1), shin_r=(-.16 - w, -.02, -1), foot_r=(1, -.1, -.8))


def blend(a, b, t):
    """Mix two pose dictionaries."""
    out = {}
    for k in set(a) | set(b):
        x, y = a.get(k, b.get(k)), b.get(k, a.get(k))
        if k == "lift":
            out[k] = a.get(k, 0) * (1 - t) + b.get(k, 0) * t
        elif k in ("lean", "bend", "head"):
            x, y = a.get(k, (0, 0, 0)), b.get(k, (0, 0, 0))
            out[k] = tuple(p * (1 - t) + q * t for p, q in zip(x, y))
        else:
            out[k] = tuple(Vector(x).normalized().lerp(Vector(y).normalized(), t))
    return out
