"""Paratrooper: rig, gear and poses. Body mesh in soldier_body.py, gear in assets/paratrooper (Sculta)."""
import math

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

from .core import ROOT, import_glb, link
from .soldier_body import BONES, FINGERS, assign, body as body_mesh, coords
from .soldier_look import finish

GEAR = ROOT / "assets/paratrooper/paratrooper_gear.glb"

# Hand shapes: curl of the fingers, curl of the thumb, spread. 0..1 each.
FLAT, RELAXED, GRIP = (.05, .05, .7), (.34, .30, .25), (.95, .80, 0)


def _ramp(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def _hose_weights(co):
    """The mask end follows the head and the lower end the chest."""
    chest = _ramp((1.535 - co[:, 2]) / .20)
    return {"head": 1 - chest, "chest": chest}


def _boot_weights(side):
    def weights(co):
        shin = _ramp((co[:, 2] - .078) / .075)
        return {f"foot_{side}": 1 - shin, f"shin_{side}": shin}
    return weights


# Gear that bends between two bones. Everything else is rigid on the bone in its name.
SKINNED = {"hose": _hose_weights}
for _part in ("boot_upper", "boot_facing", "boot_laces", "boot_eyelets"):
    for _s in "lr":
        SKINNED[f"{_part}_{_s}"] = _boot_weights(_s)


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
    for b, (p, h, t, _, curl) in FINGERS.items():
        e = arm.edit_bones.new(b)
        e.head, e.tail, e.parent = h, t, arm.edit_bones[p]
        e.align_roll(-curl)   # a negative turn about local X closes the finger
    bpy.ops.object.mode_set(mode="OBJECT")
    return ob


class Soldier:
    """One paratrooper. The armature object is the handle to place and animate."""

    def __init__(self, name="soldier", hide=()):
        if not _cache:
            arm = _armature_data()
            body = body_mesh()
            gear = [o for o in import_glb(GEAR) if o.type == "MESH"]
            for o in gear:
                mw = o.matrix_world.copy()
                o.parent = None
                o.data = o.data.copy()  # Sculta shares one mesh between mirrored parts
                o.data.transform(mw)
                o.matrix_world = Matrix()
                finish(o)
                weights = SKINNED.get(self._part(o)[1])
                if weights:
                    assign(o, weights(coords(o.data)))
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
            bone, part = self._part(o)
            self.gear[part] = o
            o.hide_render = part in hide
            if part in SKINNED:
                o.parent = self.ob
                o.modifiers.clear()
                o.modifiers.new("arm", "ARMATURE").object = self.ob
                continue
            o.parent, o.parent_type, o.parent_bone = self.ob, "BONE", bone
            b = self.ob.data.bones[bone]
            o.matrix_parent_inverse = (b.matrix_local @ Matrix.Translation((0, b.length, 0))).inverted()
            o.matrix_basis = Matrix()
        self.ob.rotation_mode = "QUATERNION"
        for pb in self.ob.pose.bones:
            pb.rotation_mode = "QUATERNION"
        self._last = {}
        self._hands = {}

    @staticmethod
    def _part(o):
        """Bone and part name of a gear object."""
        return o.name.split(".")[0].split("__")

    def _hand(self, side, shape, frame):
        """Close or open one hand. Keyed only when the shape changes, since a hand has 15 finger bones."""
        old, at = self._hands.get(side, (None, None))
        moved = old is None or max(abs(a - b) for a, b in zip(old, shape)) > 1e-4
        if moved and frame is not None and at is not None:
            self._curl(side, old, at)
        if moved:
            self._curl(side, shape, frame)
        self._hands[side] = (tuple(shape), frame)

    def _curl(self, side, shape, frame):
        fingers, thumb, spread = shape
        for i in range(5):
            for j, full in enumerate((38, 40, 55) if i == 0 else (72, 98, 62)):
                angle = thumb * full if i == 0 else fingers * full * (1 + .07 * (i - 2) * (1 - fingers))
                q = Quaternion((1, 0, 0), -math.radians(angle))
                if i and j == 0:
                    fan = (2.4 - i) * 5 * (spread - .25) * (1 if side == "l" else -1)
                    q = Quaternion((0, 0, 1), math.radians(fan)) @ q
                pb = self.ob.pose.bones[f"finger{i}{'abc'[j]}_{side}"]
                pb.rotation_quaternion = q
                if frame is not None:
                    pb.keyframe_insert("rotation_quaternion", frame=frame)

    def pose(self, frame=None, lean=(0, 0, 0), bend=(0, 0, 0), head=(0, 0, 0), lift=0.0,
             fingers_l=RELAXED, fingers_r=RELAXED, **limbs):
        """lean/bend/head: degrees about X, Y, Z of the soldier's own axes, for pelvis, upper body and head.
        fingers_l/fingers_r: FLAT, RELAXED, GRIP or any mix of them.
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
        self._hand("l", fingers_l, frame)
        self._hand("r", fingers_r, frame)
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
                upperarm_r=(.6 * s - .1, -.35, -1), forearm_r=(.6 * s + .9, -.1, -.55), hand_r=(.6 * s + 1, 0, -.4),
                fingers_l=(.65, .55, 0), fingers_r=(.65, .55, 0))


def freefall(t=0.0):
    """Stable belly-down arch. Use with the body pitched 90 degrees: soldier +X then points at the ground."""
    w = math.sin(t * 5.1) * .05
    v = math.sin(t * 6.7 + 1) * .05
    return dict(bend=(0, -14, 0), head=(0, -34, v * 60),
                upperarm_l=(-.42 + w, 1, .28), forearm_l=(-.50 + w, .35, 1), hand_l=(-.45, .15, 1),
                upperarm_r=(-.42 + v, -1, .28), forearm_r=(-.50 + v, -.35, 1), hand_r=(-.45, -.15, 1),
                thigh_l=(-.34 + v, .42, -1), shin_l=(-1.0 + w, .22, -.72), foot_l=(-.75, .1, -1),
                thigh_r=(-.34 + w, -.42, -1), shin_r=(-1.0 + v, -.22, -.72), foot_r=(-.75, -.1, -1),
                fingers_l=FLAT, fingers_r=FLAT)


def hang(t=0.0):
    """Under canopy, hands up on the steering lines."""
    w = math.sin(t * 1.9) * .06
    return dict(bend=(0, 3, 0), head=(0, 10, w * 120),
                upperarm_l=(.28, .55, .75), forearm_l=(.10, -.25, 1), hand_l=(.05, -.2, 1),
                upperarm_r=(.28, -.55, .75), forearm_r=(.10, .25, 1), hand_r=(.05, .2, 1),
                thigh_l=(.42 + w, .12, -1), shin_l=(-.10 + w, .02, -1), foot_l=(1, .1, -.8),
                thigh_r=(.30 - w, -.12, -1), shin_r=(-.16 - w, -.02, -1), foot_r=(1, -.1, -.8),
                fingers_l=GRIP, fingers_r=GRIP)


def blend(a, b, t):
    """Mix two pose dictionaries."""
    out = {}
    for k in set(a) | set(b):
        x, y = a.get(k, b.get(k)), b.get(k, a.get(k))
        if k == "lift":
            out[k] = a.get(k, 0) * (1 - t) + b.get(k, 0) * t
        elif k.startswith("fingers"):
            x, y = a.get(k, RELAXED), b.get(k, RELAXED)
            out[k] = tuple(p * (1 - t) + q * t for p, q in zip(x, y))
        elif k in ("lean", "bend", "head"):
            x, y = a.get(k, (0, 0, 0)), b.get(k, (0, 0, 0))
            out[k] = tuple(p * (1 - t) + q * t for p, q in zip(x, y))
        else:
            out[k] = tuple(Vector(x).normalized().lerp(Vector(y).normalized(), t))
    return out
