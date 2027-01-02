"""Commando body: a human from MPFB, set into the rest pose of dav/soldier_body.py and saved as commando_body.glb.

  blender -b --factory-startup -P assets/commando/build.py [-- <other output.glb>]

Needs the MPFB extension (see README.md). Rendering does not: it only reads the .glb.
Parts: head and hands with skin weights and paint masks, and "wearer", a plain body for the cloth to fall on.
The face is a mix of MPFB sliders and shows no real person.
"""
import importlib
import math
import sys
from pathlib import Path

import addon_utils
import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from dav.soldier_rig import BONES, hand_axes  # noqa: E402

MPFB, VERSION = "bl_ext.user_default.mpfb", (2, 0, 18)
MACRO = dict(gender=1.0, age=.57, muscle=.92, weight=.52, height=.60, proportions=.60,
             race=dict(asian=1.0, caucasian=0.0, african=0.0))
TARGETS = {  # folder/name: weight. "*" stands for both sides
    "head/head-square": .45, "head/head-age-incr": .35, "head/head-fat-decr": .25,
    "forehead/forehead-trans-backward": .15, "eyebrows/eyebrows-trans-down": .25, "eyebrows/eyebrows-trans-forward": .35,
    "nose/nose-scale-horiz-incr": .15, "nose/nose-hump-incr": .15, "nose/nose-point-width-incr": .15,
    "chin/chin-width-incr": .25, "chin/chin-prominent-incr": .20, "chin/chin-bones-incr": .45,
    "cheek/*-cheek-bones-incr": .35, "cheek/*-cheek-volume-decr": .25,
    "mouth/mouth-scale-horiz-incr": .15, "mouth/mouth-laugh-lines-in": .45, "mouth/mouth-upperlip-volume-decr": .30, "mouth/mouth-lowerlip-volume-decr": .25, "neck/neck-scale-horiz-incr": .40,
    "torso/torso-vshape-incr": .60, "torso/torso-muscle-dorsi-incr": .60, "torso/torso-muscle-pectoral-incr": .50,
    "stomach/stomach-tone-incr": .60, "arms/*-upperarm-shoulder-muscle-incr": .45, "arms/*-upperarm-muscle-incr": .70,
    "arms/*-lowerarm-muscle-incr": .60,
}
HAND = .96                                                 # size of the hand against MPFB's
EYES_Z, HEAD_X = 1.638, -.043                              # where the head sits in the helmet
DIGITS = ("thumb", "index", "middle", "ring", "pinky")
FAN = (0, 5, 1.5, -2, -6)                                  # degrees between the straight fingers and the hand
OURS = {"upperarm": "upperarm", "lowerarm": "forearm", "thigh": "thigh", "calf": "shin"}


def service(name):
    return getattr(importlib.import_module(f"{MPFB}.services.{name.lower()}"), name)


def human():
    """MPFB basemesh and rig. Returns coordinates with the sliders applied, facing +X, and joints."""
    addon_utils.enable(MPFB, default_set=True)             # in this process only, nothing is saved
    found = [m.bl_info["version"] for m in addon_utils.modules() if m.__name__ == MPFB]
    if not found:
        sys.exit("MPFB is not installed, see README.md")
    if tuple(found[0]) != VERSION:
        sys.exit(f"MPFB {found[0]} found, this script was written for {VERSION}")
    people, sliders = service("HumanService"), service("TargetService")
    ob = people.create_human(macro_detail_dict=MACRO)
    root = Path(service("LocationService").get_mpfb_data("targets"))
    for name, weight in TARGETS.items():
        for side in ("l", "r") if "*" in name else ("",):
            sliders.load_target(ob, str(root / f"{name.replace('*', side)}.target.gz"), weight=weight)
    rig = people.add_builtin_rig(ob, "game_engine")
    keys = ob.data.shape_keys.key_blocks

    def read(key):
        co = np.empty(len(key.data) * 3, dtype=np.float32)
        key.data.foreach_get("co", co)
        return co.reshape(-1, 3).astype(float)
    base = read(keys[0])
    co = base + sum(k.value * (read(k) - base) for k in keys[1:])

    def turned(p):
        p = np.asarray(p, dtype=float)
        return np.stack([-p[..., 1], p[..., 0], p[..., 2]], -1)
    joints = {b.name: (turned(b.head_local), turned(b.tail_local)) for b in rig.data.bones}
    names = {g.index: g.name for g in ob.vertex_groups}
    groups = {n: np.zeros(len(co)) for n in names.values()}
    for v in ob.data.vertices:
        for g in v.groups:
            groups[names[g.group]][v.index] = g.weight
    return ob, turned(co), joints, groups


# --- fit --------------------------------------------------------------------

def segment(a, b, c, d):
    """Moves the bone a-b onto c-d: shortest turn, stretched only along the bone."""
    a, b, c, d = map(Vector, (a, b, c, d))
    u, v = b - a, d - c
    n, k = u.normalized(), v.length / u.length
    stretch = Matrix.Identity(3) + (k - 1) * Matrix([[x * y for y in n] for x in n])
    return Matrix.Translation(c) @ (u.rotation_difference(v).to_matrix() @ stretch).to_4x4() @ Matrix.Translation(-a)


def transforms(J, eye):
    """One matrix per MPFB bone, and the joints of our fingers: name -> head, tail, curl direction."""
    hip, shoulder = J["thigh_l"][0], J["upperarm_l"][0]
    k = (BONES["upperarm_l"][1][2] - BONES["thigh_l"][1][2]) / (shoulder[2] - hip[2])
    torso = Matrix.Translation((-.012, 0, BONES["thigh_l"][1][2] - hip[2] * k)) @ Matrix.Diagonal((1, 1, k, 1))
    head = Matrix.Translation((HEAD_X, 0, EYES_Z - eye[2]))
    M = {n: torso for n in ("pelvis", "spine_01", "spine_02", "spine_03", "clavicle_l", "clavicle_r")}
    M.update(head=head, neck_01=(torso + head) * .5)
    fingers = {}
    for s in "lr":
        for theirs, ours in OURS.items():
            M[f"{theirs}_{s}"] = segment(*J[f"{theirs}_{s}"], *BONES[f"{ours}_{s}"][1:3])
        M[f"foot_{s}"] = M[f"ball_{s}"] = M[f"calf_{s}"]
        wrist = Vector(J[f"hand_{s}"][0])
        along, thumb, palm = hand_axes(s)
        a = (Vector(J[f"middle_01_{s}"][0]) - wrist).normalized()
        t = Vector(J[f"index_01_{s}"][0] - J[f"pinky_01_{s}"][0])
        t = (t - a * t.dot(a)).normalized()
        side = 1 if s == "l" else -1
        turn = Matrix((along, thumb, palm)).transposed() @ Matrix((a, t, a.cross(t) * side))
        hand = Matrix.Translation(Vector(BONES[f"hand_{s}"][1])) @ (turn * HAND).to_4x4() @ Matrix.Translation(-wrist)
        M[f"hand_{s}"] = hand
        for i, digit in enumerate(DIGITS):
            at = hand @ Vector(J[f"{digit}_01_{s}"][0])
            fan = math.radians(FAN[i])
            d = along * math.cos(fan) + thumb * math.sin(fan) if i else (along * .78 + thumb * .58 + palm * .24).normalized()
            curl = palm if i else palm * .55 - thumb * .80
            curl = (curl - d * curl.dot(d)).normalized()
            for j in range(3):
                bone = f"{digit}_0{j + 1}_{s}"
                h, e = (Vector(p) for p in J[bone])
                now = turn @ (e - h) * HAND
                q = now.rotation_difference(d)
                M[bone] = Matrix.Translation(at) @ (q.to_matrix() @ turn * HAND).to_4x4() @ Matrix.Translation(-h)
                name, end = f"finger{i}{'abc'[j]}_{s}", at + d * now.length
                fingers[name] = [round(x, 5) for x in (*at, *end, *curl)]
                at = end
    return M, fingers


def skinned(co, M, groups):
    out, total = np.zeros_like(co), np.zeros(len(co))
    for bone, m in M.items():
        w, m = groups[bone], np.array(m)
        out += w[:, None] * (co @ m[:3, :3].T + m[:3, 3])
        total += w
    return out / np.maximum(total, 1e-9)[:, None]


# --- parts ------------------------------------------------------------------

def part(name, source, co, keep, fields, levels):
    """The faces of the basemesh whose corners are all in keep, subdivided, with one float attribute per field."""
    faces = [tuple(f.vertices) for f in source.polygons if all(keep[i] for i in f.vertices)]
    used = sorted({i for f in faces for i in f})
    new = {i: k for k, i in enumerate(used)}
    me = bpy.data.meshes.new(name)
    me.from_pydata(co[used].tolist(), [], [[new[i] for i in f] for f in faces])
    for field, values in fields.items():
        me.attributes.new(f"_{field}", "FLOAT", "POINT").data.foreach_set("value", values[used].astype(np.float32))
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    bpy.context.view_layer.objects.active = ob
    if levels:
        mod = ob.modifiers.new("smooth", "SUBSURF")
        mod.levels = mod.render_levels = levels
        bpy.ops.object.modifier_apply(modifier=mod.name)
    return ob


def near(co, points, reach):
    """1 on the given points, falling to 0 at some distance."""
    d = np.array([np.sqrt(((points - c) ** 2).sum(1)).min() for c in co])
    return np.exp(-(d / reach) ** 2)


def wearer(source, co, body):
    """Body without any detail: melted, smoothed, no head, hands or feet."""
    ob = part("wearer", source, co, body, {}, 0)
    bpy.context.view_layer.objects.active = ob
    for kind, props in (("REMESH", dict(mode="VOXEL", voxel_size=.011)), ("SMOOTH", dict(factor=.5, iterations=6))):
        mod = ob.modifiers.new(kind, kind)
        for a, v in props.items():
            setattr(mod, a, v)
        bpy.ops.object.modifier_apply(modifier=mod.name)
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    cuts = [(Vector((0, 0, 1.49)), Vector((0, 0, 1))), (Vector((0, 0, .11)), Vector((0, 0, -1)))]
    for s in "lr":
        _, e, w, _ = BONES[f"forearm_{s}"]
        cuts.append((Vector(w), (Vector(w) - Vector(e)).normalized()))
    for at, no in cuts:
        faces = [f for f in bm.faces if abs(no.z) > .95 or (f.calc_center_median() - at).length < .30]
        geom = list(dict.fromkeys([*faces, *(e for f in faces for e in f.edges), *(v for f in faces for v in f.verts)]))   # keeps the order
        bmesh.ops.bisect_plane(bm, geom=geom, dist=1e-4, plane_co=at, plane_no=no, clear_outer=True)
        bmesh.ops.holes_fill(bm, edges=[e for e in bm.edges if e.is_boundary])
    seen, shells = set(), []                               # the mouth and eye sockets leave loose bits inside
    for v in bm.verts:
        if v not in seen:
            shell, todo = {v}, [v]
            while todo:
                for e in todo.pop().link_edges:
                    for o in e.verts:
                        if o not in shell:
                            shell.add(o)
                            todo.append(o)
            seen |= shell
            shells.append(shell)
    largest = max(shells, key=len)
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if v not in largest], context="VERTS")
    bm.to_mesh(ob.data)
    bm.free()
    return ob


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    source, raw, J, groups = human()
    balls = {}
    for s in "lr":
        p = raw[groups[f"helper-{s}-eye"] > 0]
        balls[s] = ((p.min(0) + p.max(0)) / 2, float((p.max(0) - p.min(0)).mean() / 2))
    M, fingers = transforms(J, balls["l"][0])
    co = skinned(raw, M, groups)
    body = groups["body"] > 0
    eyes = {s: [*(round(float(x), 5) for x in M["head"] @ Vector(c)), round(r, 5)] for s, (c, r) in balls.items()}

    # Head and neck. What the helmet hides is left out.
    inside = (groups["head"] + groups["neck_01"] + groups["spine_03"] + groups["clavicle_l"] + groups["clavicle_r"]) > .5
    x, y, z = co.T
    keep = body & inside & (z > 1.435) & (z < 1.715) & (np.abs(y) < .12) & ((z > 1.50) | (np.hypot(x + .008, y) < .078))
    lash_line = {k: np.concatenate([co[groups[f"helper-{s}-eyelashes-{k}"] > 0] for s in "lr"]) for k in "12"}
    skull = groups["head"] + .5 * groups["neck_01"]
    rest = np.maximum(1 - skull, 0)
    head = part("head", source.data, co, keep, dict(
        head=skull, chest=rest, lips=groups["lips"], ears=groups["ears"], scalp=groups["scalp"],
        lash=np.maximum(near(co, lash_line["1"], .0022), near(co, lash_line["2"], .0022)) * keep), 1)
    head["eyes"] = [*eyes["l"], *eyes["r"]]

    for s in "lr":
        weights = {f"forearm_{s}": groups[f"lowerarm_{s}"], f"hand_{s}": groups[f"hand_{s}"]}
        for i, digit in enumerate(DIGITS):
            for j in range(3):
                weights[f"finger{i}{'abc'[j]}_{s}"] = groups[f"{digit}_0{j + 1}_{s}"]
        _, e, w, _ = BONES[f"forearm_{s}"]
        d = np.array((Vector(w) - Vector(e)).normalized())
        keep = body & (sum(weights.values()) > .9) & ((co - np.array(w)) @ d > -.060)
        hand = part(f"hand_{s}", source.data, co, keep, dict(weights, nail=groups["fingernails"]), 1)
        hand["joints"] = {n: v for n, v in fingers.items() if n.endswith(s)}

    wearer(source.data, co, body)
    for ob in list(bpy.data.objects):
        if ob.name not in ("head", "hand_l", "hand_r", "wearer"):
            bpy.data.objects.remove(ob)
    for ob in bpy.data.objects:
        ob.data.materials.clear()
    args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out = Path(args[0]) if args else HERE / "commando_body.glb"
    bpy.ops.export_scene.gltf(filepath=str(out), export_normals=False, export_texcoords=False, export_attributes=True,
                              export_extras=True, export_animations=False, export_skins=False, export_morph=False,
                              export_materials="NONE")
    for ob in bpy.data.objects:
        print("PART", ob.name, len(ob.data.vertices), "vertices", [tuple(round(x, 3) for x in ob.bound_box[i]) for i in (0, 6)])
    print("EYES", eyes)
    print("SAVED", out, out.stat().st_size)


main()
