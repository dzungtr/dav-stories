"""Skeleton of the soldier in the rest pose: feet at z=0, facing +X, left side +Y."""
import json
import struct

from mathutils import Vector

from .core import ROOT

BODY = ROOT / "assets/commando/commando_body.glb"

# name: (parent, head, tail, skin radius)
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


def hand_axes(side):
    """Along the hand, toward the thumb, and out of the palm."""
    _, h, t, _ = BONES[f"hand_{side}"]
    along = (Vector(t) - Vector(h)).normalized()
    thumb = Vector((1, 0, 0))
    thumb = (thumb - along * thumb.dot(along)).normalized()
    return along, thumb, along.cross(thumb) * (1 if side == "l" else -1)


PALMS = {f"hand_{s}": hand_axes(s)[2] for s in "lr"}


def body_extras():
    """Joints and eyes that assets/commando/build.py stored with the parts."""
    with open(BODY, "rb") as f:
        f.seek(12)
        size, _ = struct.unpack("<II", f.read(8))
        return {n["name"]: n.get("extras", {}) for n in json.loads(f.read(size))["nodes"]}


def _finger_bones():
    """name: (parent, head, tail, direction the joint curls toward). Thumb is 0, joints are a, b, c."""
    out = {}
    extras = body_extras()
    for s in "lr":
        for name, v in sorted(extras[f"hand_{s}"]["joints"].items()):
            joint = "abc".index(name[7])
            parent = f"{name[:7]}{'abc'[joint - 1]}_{s}" if joint else f"hand_{s}"
            out[name] = (parent, Vector(v[:3]), Vector(v[3:6]), Vector(v[6:9]))
    return out


FINGERS = _finger_bones() if BODY.exists() else {}         # build.py imports this file before the .glb exists
