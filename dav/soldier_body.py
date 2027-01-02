"""Body of the soldier: head and hands of an MPFB human (assets/commando), joined with the uniform."""
import math

import bpy
import bmesh
import numpy as np
from mathutils import Vector

from .core import import_glb, link
from .soldier_look import SKIN, camo, cloth, eye, paint, skin
from .soldier_rig import BODY, BONES, FINGERS, body_extras, hand_axes


def limb(bm, a, b, ra, rb, flat=1.0, steps=10, ring=16):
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


def rings(bm, prof, ring=32):
    """Closed body of elliptic slices: z, middle on X, radius along X, radius along Y."""
    rows = [[bm.verts.new((x + rx * math.cos(k * math.tau / ring), ry * math.sin(k * math.tau / ring), z))
             for k in range(ring)] for z, x, rx, ry in prof]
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


def fused(name, bm, voxel, factor, iterations):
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


def camo_cloth():
    return bpy.data.materials.get("camo") or camo()


def _step(x, lo, hi):
    x = np.clip((x - lo) / (hi - lo), 0, 1)
    return x * x * (3 - 2 * x)


# --- the human from MPFB ----------------------------------------------------

def human_parts():
    """Head, hands and "wearer" from the .glb, each with its stored fields: name -> value per vertex."""
    out = {}
    for ob in import_glb(BODY):
        fields = {}
        for a in [a for a in ob.data.attributes if a.name.startswith("_")]:
            fields[a.name[1:].lower()] = x = np.empty(len(a.data), dtype=np.float32)
            a.data.foreach_get("value", x)
        for name in fields:
            ob.data.attributes.remove(ob.data.attributes[f"_{name.upper()}"])
        ob.data.polygons.foreach_set("use_smooth", [True] * len(ob.data.polygons))
        ob.data.materials.clear()
        out[ob.name.split(".")[0]] = ob, fields
    return out


def _puffed(ob, thick, smoothing):
    """Cloth over skin: small detail melted, then raised by its thickness."""
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    for _ in range(smoothing):
        bmesh.ops.smooth_vert(bm, verts=[v for v in bm.verts if not v.is_boundary], factor=.5,
                              use_axis_x=True, use_axis_y=True, use_axis_z=True)
    bm.normal_update()
    for v, n in [(v, v.normal.copy()) for v in bm.verts]:
        v.co += n * thick
    bm.to_mesh(ob.data)
    bm.free()


def _keep_faces(ob, keep):
    """Drop the faces with a corner outside keep."""
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    bmesh.ops.delete(bm, geom=[f for f in bm.faces if not all(keep[v.index] for v in f.verts)], context="FACES")
    bm.to_mesh(ob.data)
    bm.free()


def _hem(ob, depth, side):
    """Turn the cut ends of the fingers inward, so that the glove has an edge."""
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    bm.normal_update()
    wrist, along = Vector(BONES[f"hand_{side}"][1]), hand_axes(side)[0]
    edges = [e for e in bm.edges if e.is_boundary and (e.verts[0].co - wrist).dot(along) > .03]
    normal = {v.co.copy().freeze(): v.normal.copy() for e in edges for v in e.verts}
    for v in [x for x in bmesh.ops.extrude_edge_only(bm, edges=edges)["geom"] if isinstance(x, bmesh.types.BMVert)]:
        v.co -= normal[v.co.copy().freeze()] * depth
    bm.to_mesh(ob.data)
    bm.free()


def _hand(part, side, bare):
    """Glove over the whole hand, or cut off at the middle joints with the fingers showing."""
    ob, fields = part
    nail = fields.pop("nail")
    assign(ob, fields)
    glove = bpy.data.materials.get("glove") or cloth("glove", (.013, .013, .014), .80)
    if not bare:
        _puffed(ob, .0016, 3)
        ob.data.materials.append(glove)
        return [ob]
    co = coords(ob.data)
    fingers = np.stack([sum(fields[f"finger{i}{j}_{side}"] for j in "abc") for i in range(5)])
    own = np.where(fingers.max(0) > .5, fingers.argmax(0), -1)
    past = np.full(len(co), -1.0)                          # metres beyond the edge of the glove
    for i in range(5):
        _, h, t, _ = FINGERS[f"finger{i}{'c' if i == 0 else 'b'}_{side}"]
        start = h if i == 0 else h + (t - h) * .35
        past[own == i] = ((co - np.array(start)) @ np.array((t - h).normalized()))[own == i]
    cover = link(bpy.data.objects.new("glove", ob.data.copy()))
    for g in ob.vertex_groups:
        cover.vertex_groups.new(name=g.name)
    _puffed(cover, .0016, 3)
    _keep_faces(cover, past < .0006)
    _hem(cover, .0020, side)
    cover.data.materials.append(glove)
    paint(ob.data, np.array(SKIN) * (1 + nail[:, None] * np.array([.10, .22, .25])), nail * 0)
    _keep_faces(ob, past > -.006)
    ob.data.materials.append(skin())
    return [cover, ob]


def _balaclava(part):
    ob, fields = part
    assign(ob, {"head": fields["head"], "chest": fields["chest"]})
    _puffed(ob, .0020, 12)
    co = coords(ob.data)
    x, y = co[:, 0] - .012, co[:, 1]                       # nose, brow and cheeks pressed down by mask and visor
    far = np.sqrt((x / .076) ** 2 + (y / .068) ** 2)
    press = _step(co[:, 2], 1.505, 1.545) * _step(x, -.005, .020) * np.clip(1 - 1 / np.maximum(far, 1e-3), 0, None)
    co[:, 0] -= x * press
    co[:, 1] -= y * press
    ob.data.vertices.foreach_set("co", co.reshape(-1))
    ob.data.materials.append(cloth("balaclava", (.014, .015, .013), .95))
    return [ob]


def _face(part, extras):
    """Skin, lips, brows and cropped hair on the MPFB head, and the eyes."""
    ob, f = part
    assign(ob, {"head": f["head"], "chest": f["chest"]})
    x, y, z = coords(ob.data).T
    a, front = np.abs(y), _step(x, .030, .060)
    (ex, ey, ez, _), eyes = extras[:4], (extras[:4], extras[4:])

    def spot(y0, z0, sy, sz):
        return front * np.exp(-((a - y0) / sy) ** 2 - ((z - z0) / sz) ** 2)
    along = np.clip((a - ey + .019) / .046, 0, 1)          # of the brow, from the nose outward
    arch = ez + .0150 + .0045 * np.sin(along * 2.2) - .0030 * along
    brow = front * np.exp(-((z - arch) / (.0050 - .0020 * along)) ** 2) * _step(a, ey - .022, ey - .014) * _step(a, ey + .030, ey + .018)
    mouth = f["lips"] > .5                                 # MPFB's lip area is wider than the red of the lips
    low, high, wide = z[mouth].min(), z[mouth].max(), a[mouth].max() * .97
    line, bow = low + .47 * (high - low), np.sqrt(np.clip(1 - (a / wide) ** 2, 0, 1))
    top = line + .0004 + (high - line) * bow * (.62 - .10 * np.exp(-(a / .0035) ** 2))
    bottom = line - .0004 - (line - low) * bow * .74
    lips = np.clip(f["lips"], 0, 1) * _step(top - z, -.0006, .0010) * _step(z - bottom, -.0006, .0012)
    jaw = _step(z, ez - .062, ez - .085) * _step(x, .010, .045) * _step(z, ez - .135, ez - .118)
    lip_top = spot(0, ez - .064, .026, .0055)
    col = np.tile(np.array(SKIN), (len(x), 1))
    flush = .55 * spot(.036, ez - .034, .020, .016) + .50 * spot(0, ez - .042, .016, .012) + .45 * f["ears"]
    col *= 1 - np.clip(flush, 0, 1)[:, None] * np.array([.06, .24, .26])
    shade = .30 * spot(ey, ez, .020, .010) + .34 * jaw * (1 - lips) + .14 * lip_top * (1 - lips)
    col *= 1 - np.clip(shade, 0, 1)[:, None] * np.array([.55, .72, .76])
    red = lips[:, None] * .75
    col = col * (1 - red) + np.array([.33, .135, .110]) * red
    lash = np.clip(f["lash"], 0, 1)[:, None] * .80
    col = col * (1 - lash) + np.array([.020, .014, .011]) * lash
    paint(ob.data, col, np.clip(np.maximum(brow * .95, f["scalp"] * .80), 0, 1))
    ob.data.materials.append(skin())
    return [ob, *(_eye(*e) for e in eyes)]


def _eye(x, y, z, r):
    """Ball with white, iris and pupil painted around the forward axis."""
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=40, v_segments=64, radius=r * .985)
    me = bpy.data.meshes.new("eye")
    bm.to_mesh(me)
    bm.free()
    co = coords(me)[:, [2, 0, 1]]                          # pole forward
    far = np.hypot(co[:, 1], co[:, 2])
    far[co[:, 0] < 0] = r
    co[:, 0] += .0006 * _step(far, .0064, .0040)           # cornea
    col = np.tile(np.array([.50, .45, .41]), (len(co), 1))
    for edge, c in ((.0060, (.010, .007, .005)), (.0052, (.055, .026, .012)), (.0024, (.002, .002, .002))):
        k = _step(far, edge + .0003, edge - .0003)[:, None]
        col = col * (1 - k) + np.array(c) * k
    col *= (1 - .55 * _step(co[:, 2], .0005, .0050))[:, None]       # shadow of the upper lid
    me.vertices.foreach_set("co", (co + np.array([x, y, z])).astype(np.float32).reshape(-1))
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    me.flip_normals()
    paint(me, col, far * 0)
    me.materials.append(eye())
    ob = link(bpy.data.objects.new("eye", me))
    ob.vertex_groups.new(name="head").add(range(len(co)), 1, "REPLACE")
    return ob


def _bone_weights(ob):
    """Weights fall off with distance measured in bone radii."""
    co = coords(ob.data)
    sleeve = _step(np.abs(co[:, 1]) - 1.2 * np.maximum(1.30 - co[:, 2], 0), .115, .200)   # the side under the armpit stays with the chest
    w = {}
    for b, (_, h, t, r) in BONES.items():
        if b.startswith(("upperarm", "forearm")):
            r *= 1.25                              # loose sleeve
        w[b] = 1 / (_segment_distance(co, np.array(h), np.array(t)) / r + .05) ** 7
        if b.startswith("upperarm"):
            w[b] *= sleeve + 1e-4
        elif b in ("pelvis", "spine", "chest"):    # otherwise a raised arm pulls a wing out of the jacket
            w[b] *= 1 - _step(np.abs(co[:, 1]), .195, .240) * (co[:, 2] > 1.08) * .995
        if b.endswith("_l"):
            w[b] *= co[:, 1] > -.004
        elif b.endswith("_r"):
            w[b] *= co[:, 1] < .004
    assign(ob, w)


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


def body(jump):
    """jump: full gloves and balaclava. Otherwise bare fingertips and an open face."""
    from .soldier_uniform import uniform
    parts = human_parts()
    dressed = join(uniform(jump, parts.pop("wearer")[0]))
    _bone_weights(dressed)
    skins = _balaclava(parts["head"]) if jump else _face(parts["head"], body_extras()["head"]["eyes"])
    for s in "lr":
        skins += _hand(parts[f"hand_{s}"], s, not jump)
    ob = join([dressed, *skins])
    ob.name = "soldier_body"
    rest_attribute(ob.data)
    return ob
