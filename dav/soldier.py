"""Airborne commando: rig, outfits and poses. Skeleton in soldier_rig.py, body in soldier_body.py, gear in assets/paratrooper (Sculta)."""
import math

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

from .core import ROOT, import_glb, link
from .soldier_body import assign, body as body_mesh, coords
from .soldier_look import finish
from .soldier_rig import BONES, FINGERS, PALMS

GEAR = ROOT / "assets/paratrooper/paratrooper_gear.glb"

# How the hands hold the rifle of the ground outfit, in the rest pose: wrist, side the elbow points to, direction of
# the hand, direction the palm faces, fingers. Fitted to the surface of chest__rifle, so they change with _across there.
SUPPORT = dict(wrist=(0.3184, 0.1871, 1.2574), elbow=(-0.425, 0.343, -0.838), along=(0.904, -0.315, 0.288), palm=(-0.359, -0.196, 0.912),
           fingers=((-6.6, -36.2, -10, 42.9), (79.8, 0.3, 13.7, 18.1), (88.1, -1.2, 12.5, 20.2), (88.6, 0, 17.8, 0.9), (88.2, -0.2, 15.3, 5.5)))
FIRING = dict(wrist=(0.2759, -0.1096, 1.1679), elbow=(-0.105, -0.913, -0.393), along=(0.399, 0.872, 0.282), palm=(-0.822, 0.477, -0.312),
           fingers=((50.7, -13.6, 20.9, -13.9), (-8.5, -9.9, 6, -0.2), (11.6, -0.3, 61.5, 36.8), (32.7, 0.2, 51, 36.8), (20.3, 1.8, 39.4, 23.9)))
# The left hand resting on the top edge of the front pack. The right one mirrors it.
RESTING = dict(wrist=(.255, .224, 1.097), elbow=(.02, .18, -.21), along=(.615, -.763, -.199), palm=(-.518, -.2, -.832),
               fingers=((16.6, -10.2, -4.1, 0), (6.1, -3.3, 15, 13.6), (16.9, 2.6, 19, 13.4), (29, -1.4, 22.2, 12.2), (36.3, -4.3, 20.8, 10)))

# Hand shapes: curl of the fingers, curl of the thumb, spread, share of the curl at the knuckles. 0..1 each.
# Or one row per digit from the thumb on, in degrees: curl at the first joint, lean toward the thumb, curl at the other two.
FLAT, RELAXED, GRIP = (.05, .05, .7, 1), (.34, .30, .25, 1), (.95, .80, 0, 1)


def _ramp(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def _turn(e):
    """Degrees about X, then Y, then Z."""
    return (Quaternion((0, 0, 1), math.radians(e[2])) @ Quaternion((0, 1, 0), math.radians(e[1]))
            @ Quaternion((1, 0, 0), math.radians(e[0])))


def _degrees(shape):
    """Hand shape as one row per digit: curl at the first joint, lean toward the thumb, curl at the other two."""
    if len(shape) == 5:
        return shape
    fingers, thumb, spread, knuckles = shape
    rows = [(thumb * 38, 0, thumb * 40, thumb * 55)]
    for i in range(1, 5):
        curl = fingers * (1 + .07 * (i - 2) * (1 - fingers))
        rows.append((curl * 72 * knuckles, (2.4 - i) * 5 * (spread - .25), curl * 98, curl * 62))
    return rows


def _hose_weights(co):
    """The mask end follows the head and the lower end the chest."""
    chest = _ramp((1.535 - co[:, 2]) / .18)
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


# Gear worn in one outfit only. "jump" adds our parachute and oxygen gear; "ground" is the parade dress.
OUTFITS = {
    "jump": {"chest__container", "chest__flap_top", "chest__flap_low", "chest__pins", "chest__riser_l", "chest__riser_r",
             "chest__strap", "chest__buckles", "chest__ring_l", "chest__ring_r", "chest__ripcord", "chest__hose", "chest__oxygen",
             "pelvis__pack", "pelvis__pack_flap", "pelvis__pack_strap_l", "pelvis__pack_strap_r",
             "pelvis__rifle", "pelvis__optic", "pelvis__glass", "pelvis__sling",
             "head__ear_l", "head__ear_r", "head__nvg_mount", "head__nvg", "head__visor", "head__visor_frame",
             "head__mask", "head__mask_valve", "head__strap_l", "head__strap_r",
             "forearm_l__altimeter", "forearm_l__altimeter_strap"},
    "ground": {"chest__rifle", "chest__optic", "chest__glass", "chest__sling", "head__goggles", "head__goggles_lens",
               "head__goggles_strap", "head__chin_strap"},
}

_cache = {}  # first soldier of each outfit in the scene; the others are linked copies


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
    for b, (p, h, t, curl) in FINGERS.items():
        e = arm.edit_bones.new(b)
        e.head, e.tail, e.parent = h, t, arm.edit_bones[p]
        e.align_roll(-curl)   # a negative turn about local X closes the finger
    bpy.ops.object.mode_set(mode="OBJECT")
    return ob


class Soldier:
    """One paratrooper. The armature object is the handle to place and animate."""

    def __init__(self, name="soldier", hide=(), outfit="jump"):
        """outfit: "jump" with parachute, oxygen and full gloves, or "ground" with open face and bare fingertips."""
        first = _cache.get(outfit)
        if not first:
            arm = _armature_data()
            body = body_mesh(outfit == "jump")
            other = set().union(*(v for k, v in OUTFITS.items() if k != outfit))
            gear = []
            for o in import_glb(GEAR):
                if o.type == "MESH" and o.name.split(".")[0] not in other:
                    gear.append(o)
                else:
                    bpy.data.objects.remove(o)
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
            _cache[outfit] = dict(arm=arm, body=body, gear=gear)
            self.ob, self.body, parts = arm, body, gear
        else:
            self.ob = link(first["arm"].copy())
            self.ob.animation_data_clear()
            self.body = link(first["body"].copy())
            parts = [link(g.copy()) for g in first["gear"]]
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

    @staticmethod
    def _turn_palm(d, along, palm, face):
        """Roll about the hand that brings the palm as near to the wanted direction as it can."""
        along = Vector(along).normalized()
        now, want = d @ palm, Vector(face)
        now, want = now - along * now.dot(along), want - along * want.dot(along)
        return Quaternion(along, math.atan2(now.cross(want).dot(along), now.dot(want)))

    def _hand(self, side, shape, frame):
        """Close or open one hand. Keyed only when the shape changes, since a hand has 15 finger bones."""
        old, at = self._hands.get(side, (None, None))
        moved = old is None or max(abs(a - b) for p, q in zip(_degrees(old), _degrees(shape)) for a, b in zip(p, q)) > .005
        if moved and frame is not None and at is not None:
            self._curl(side, old, at)
        if moved:
            self._curl(side, shape, frame)
        self._hands[side] = (tuple(shape), frame)

    def _curl(self, side, shape, frame):
        for i, (first, lean, second, third) in enumerate(_degrees(shape)):
            for j, angle in enumerate((first, second, third)):
                q = Quaternion((1, 0, 0), -math.radians(angle))
                if j == 0:
                    q = Quaternion((0, 0, 1), math.radians(lean) * (1 if side == "l" else -1)) @ q
                pb = self.ob.pose.bones[f"finger{i}{'abc'[j]}_{side}"]
                pb.rotation_quaternion = q
                if frame is not None:
                    pb.keyframe_insert("rotation_quaternion", frame=frame)

    def pose(self, frame=None, lean=(0, 0, 0), bend=(0, 0, 0), head=(0, 0, 0), lift=0.0,
             fingers_l=RELAXED, fingers_r=RELAXED, palm_l=None, palm_r=None, **limbs):
        """lean/bend/head: degrees about X, Y, Z of the soldier's own axes, for pelvis, upper body and head.
        fingers_l/fingers_r: FLAT, RELAXED, GRIP or any mix of them, or a row of angles per digit.
        palm_l/palm_r: direction the palm faces, if it matters.
        limbs: bone name -> direction the bone points, for example thigh_l=(1, 0, -0.3)."""
        delta = {}
        bones = self.ob.data.bones
        for b, (p, h, t, _) in BONES.items():
            base = delta[p] if p else Quaternion()
            if b == "pelvis":
                d = _turn(lean)
            elif b in ("spine", "chest"):
                half = tuple(x / 2 for x in bend)
                d = base @ _turn(half)
            elif b == "head":
                d = base @ _turn(head)
            elif b in limbs:
                now = base @ (Vector(t) - Vector(h)).normalized()
                d = now.rotation_difference(Vector(limbs[b]).normalized()) @ base
                face = {"hand_l": palm_l, "hand_r": palm_r}.get(b)
                if face:
                    d = self._turn_palm(d, limbs[b], PALMS[b], face) @ d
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

def stand(phase=0.0, sway=(0, 0, 0), pack=True):
    """At ease with both hands on the front pack. sway: added to the bend of the upper body; the hands stay on the pack.
    pack=False: arms loose at the sides."""
    a = math.sin(phase) * .03
    out = dict(bend=(sway[0], 4 + a * 40 + sway[1], sway[2]), head=(0, 4, a * 90), lift=-.012,
               thigh_l=(.06, .09, -1), shin_l=(-.05, .05, -1), foot_l=(1, .12, -.3),
               thigh_r=(-.02, -.09, -1), shin_r=(-.06, -.05, -1), foot_r=(1, -.12, -.3))
    for s, k in (("l", 1), ("r", -1)):
        if pack:
            wrist, elbow, along, palm = ((x, y * k, z) for x, y, z in (RESTING[n] for n in ("wrist", "elbow", "along", "palm")))
            out[f"upperarm_{s}"], out[f"forearm_{s}"] = _reach(wrist, elbow, s, out["bend"])
            out.update({f"hand_{s}": along, f"palm_{s}": palm, f"fingers_{s}": RESTING["fingers"]})
        else:
            out.update({f"upperarm_{s}": (.05 + a * k, .56 * k, -1), f"forearm_{s}": (.36, .06 * k, -1), f"hand_{s}": (.42, 0, -1)})
    return out


def _reach(wrist, elbow, side, bend=(0, 0, 0)):
    """Arm directions that bring the wrist to a rest-pose point, with the elbow toward another direction.
    bend: the upper body's, as in pose(). The wrist stays where it is relative to the pelvis."""
    (_, s, e, _), (_, _, w, _) = BONES[f"upperarm_{side}"], BONES[f"forearm_{side}"]
    q, hip, mid = _turn([x / 2 for x in bend]), Vector(BONES["spine"][1]), Vector(BONES["chest"][1])
    at = hip + q @ (mid - hip + q @ (Vector(s) - mid)) if any(bend) else Vector(s)
    a, b = (Vector(e) - Vector(s)).length, (Vector(w) - Vector(e)).length
    to = Vector(wrist) - at
    n = min(to.length, (a + b) * .999)
    to.normalize()
    x = (a * a - b * b + n * n) / (2 * n)
    out = Vector(elbow)
    out = (out - to * out.dot(to)).normalized()
    upper = to * x + out * math.sqrt(max(a * a - x * x, 0))
    return tuple(upper), tuple(to * n - upper)


def patrol(phase=0.0):
    """Standing with the rifle slung across the chest, both hands on it. For the ground outfit."""
    out = stand(phase)
    out.update(bend=(0, 0, 0), head=(0, 0, math.sin(phase) * 3), lift=-.006)
    for s, hold in (("l", SUPPORT), ("r", FIRING)):
        out[f"upperarm_{s}"], out[f"forearm_{s}"] = _reach(hold["wrist"], hold["elbow"], s)
        out.update({f"hand_{s}": hold["along"], f"palm_{s}": hold["palm"], f"fingers_{s}": hold["fingers"]})
    return out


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
    back = -.6 * s if s < 0 else -.33 * s  # the left arm goes round the slung rifle
    return dict(lean=(0, 17, 0), bend=(0, 10, s * 9), head=(0, -18, 0), lift=-.05 + .035 * abs(c),
                thigh_l=tl, shin_l=sl, foot_l=fl, thigh_r=tr, shin_r=sr, foot_r=fr,
                upperarm_l=(back - .1, .75, -1), forearm_l=(back + .9, .2, -.55), hand_l=(back + 1, .1, -.4),
                upperarm_r=(.6 * s - .1, -.35, -1), forearm_r=(.6 * s + .9, -.1, -.55), hand_r=(.6 * s + 1, 0, -.4),
                fingers_l=(.65, .55, 0, 1), fingers_r=(.65, .55, 0, 1))


def freefall(t=0.0):
    """Stable belly-down arch. Use with the body pitched 90 degrees: soldier +X then points at the ground."""
    w = math.sin(t * 5.1) * .05
    v = math.sin(t * 6.7 + 1) * .05
    return dict(bend=(0, -14, 0), head=(0, -30, v * 60),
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
            if len(x) != len(y) or len(x) == 5:
                out[k] = tuple(tuple(p * (1 - t) + q * t for p, q in zip(*rows)) for rows in zip(_degrees(x), _degrees(y)))
            else:
                out[k] = tuple(p * (1 - t) + q * t for p, q in zip(x, y))
        elif k.startswith("palm"):
            out[k] = x if t < .5 else y
        elif k in ("lean", "bend", "head"):
            x, y = a.get(k, (0, 0, 0)), b.get(k, (0, 0, 0))
            out[k] = tuple(p * (1 - t) + q * t for p, q in zip(x, y))
        else:
            out[k] = tuple(Vector(x).normalized().lerp(Vector(y).normalized(), t))
    return out
