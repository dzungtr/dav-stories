"""Body of the paratrooper: skeleton, head and hands. Uniform in soldier_uniform.py, boots and gear from Sculta."""
import math

import bpy
import bmesh
import numpy as np
from mathutils import Vector
from mathutils.noise import noise

from .core import link, principled
from .soldier_look import camo, cloth, skin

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
PALMS = {"hand_l": _hand_axes(1)[2], "hand_r": _hand_axes(-1)[2]}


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
    """Closed body of elliptic slices: z, radius along X, radius along Y."""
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


def _glove(k, bare):
    """Palm and five separate fingers. Each finger only follows its own bones, so neighbours never stick.
    bare: cut off at the middle joint, skin beyond."""
    s = "l" if k > 0 else "r"
    along, thumb, palm = _hand_axes(k)
    wrist = Vector(BONES[f"hand_{s}"][1])

    def at(a, b, c=0.0):
        return wrist + along * a + thumb * b + palm * c
    bm = bmesh.new()
    limb(bm, at(-.045, 0), at(.012, 0), .034, .030, flat=.86)
    for i in range(1, 5):
        (a, b), _, _, r = _DIGITS[i]
        limb(bm, at(.006, b * .55), at(a, b), .0165, r * 1.16)
        limb(bm, at(a - .008, b * .98, -.0065), at(a + .010, b * 1.02, -.0065), .0072, .0060)   # knuckle pad
    limb(bm, at(.014, .010, .007), at(.052, .027, .010), .0170, .0125)     # ball of the thumb
    limb(bm, at(.014, -.014, .007), at(.060, -.022, .007), .0140, .0110)   # heel of the hand
    for b, (_, h, t, r, _) in FINGERS.items():
        if b.endswith(s):
            limb(bm, h, t, r, r * .93, steps=4, ring=14)
    ob = fused(f"glove_{s}", bm, .0023, .5, 3)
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
    ob.data.materials.append(bpy.data.materials.get("glove") or cloth("glove", (.013, .013, .014), .80))
    if bare:
        past = np.full(len(co), -1.0)
        for i in range(5):
            _, h, t, _, _ = FINGERS[f"finger{i}{'c' if i == 0 else 'b'}_{s}"]
            d = (t - h).normalized()
            start = h if i == 0 else h + (t - h) * .35
            own = (nearest == i) & (chains[i] < .016)
            past[own] = ((co - np.array(start)) @ np.array(d))[own]
        ob.data.materials.append(skin())
        normals = [v.normal.copy() for v in ob.data.vertices]
        for v, n in zip(ob.data.vertices, normals):
            if past[v.index] > 0:
                v.co -= n * .0013
        for f in ob.data.polygons:
            f.material_index = int(min(past[i] for i in f.vertices) > 0)
    return ob


def camo_cloth():
    return bpy.data.materials.get("camo") or camo()


def _balaclava():
    bm = bmesh.new()
    limb(bm, (.012, 0, 1.56), (.012, 0, 1.665), .080, .086, flat=.88)
    limb(bm, (-.006, 0, 1.43), (.002, 0, 1.56), .060, .058)
    ob = fused("balaclava", bm, .0080, .6, 5)
    ob.data.materials.append(cloth("balaclava", (.014, .015, .013), .95))
    return ob


def _bump(y, z, y0, z0, sy, sz):
    return np.exp(-((y - y0) / sy) ** 2 - ((z - z0) / sz) ** 2)


def _step(x, lo, hi):
    x = np.clip((x - lo) / (hi - lo), 0, 1)
    return x * x * (3 - 2 * x)


def _face():
    """An invented face: an egg shape with measured bumps for brow, nose, lips and chin. No real person."""
    nu, nv = 168, 150
    u = np.linspace(0, math.tau, nu, endpoint=False)
    u = u - .55 * np.sin(u)                        # more columns in front
    v = np.linspace(-1, 1, nv)
    lat = (v * .80 + .20 * v ** 3) * math.pi / 2 * .995
    U, V = np.meshgrid(u, lat)
    x, y, z = np.cos(V) * np.cos(U), np.cos(V) * np.sin(U), np.sin(V)
    front = _step(x, .05, .55)
    Z = 1.640 + .107 * z
    jaw = _step(Z, 1.622, 1.540)
    Y = .0790 * np.sign(y) * np.abs(y) ** .94 * (1 - .21 * jaw ** 1.7)
    X = .002 + np.where(x > 0, .089 * np.abs(x) ** (.80 + .22 * _step(Z, 1.640, 1.670)), -.098 * np.abs(x)) - .004 * jaw * front
    X = np.where((x > 0) & (Z < 1.60), X + .014 * _step(Z, 1.60, 1.545) * front * (1 - np.abs(y)), X)
    a = np.abs(Y)
    dx = .0035 * _bump(a, Z, .026, 1.6490, .022, .0065) - .0085 * _bump(a, Z, .030, 1.6350, .016, .0100)   # brow, socket
    dx += .0045 * _bump(a, Z, .047, 1.6120, .016, .0130) - .0030 * _bump(a, Z, .043, 1.5750, .014, .0150)    # cheekbone, cheek
    k = _step(Z, 1.648, 1.604)
    ridge = (.0035 + .0165 * k ** 1.2) * np.exp(-(a / (.0080 + .0055 * k)) ** 2) * _step(Z, 1.5935, 1.6000)    # nose
    ridge += .0105 * _bump(a, Z, .0128, 1.6010, .0060, .0062)
    dx += ridge + .0060 * _bump(a, Z, 0, 1.5735, .030, .0120)                                            # mouth barrel
    w = np.clip(1 - (a / .0235) ** 2, 0, 1)
    line = 1.5712 + .0022 * (a / .0235) ** 2         # corners of the mouth slightly up
    dx += w ** .6 * (.0052 * np.exp(-((Z - 1.5762 + .0012 * np.exp(-(a / .004) ** 2)) / .0036) ** 2)
                     + .0072 * np.exp(-((Z - 1.5663) / .0042) ** 2))
    dx -= .0045 * np.exp(-((Z - line) / .0015) ** 2) * np.clip(1 - (a / .0285) ** 2, 0, 1) ** .5
    dx += .0060 * _bump(a, Z, 0, 1.5450, .017, .0090) - .0035 * _bump(a, Z, 0, 1.5570, .018, .0045)
    lid = 1.6352 + .05 * (a - .030)                 # almond opening, slightly raised at the outer corner
    almond = np.clip(1 - ((a - .0305) / .0158) ** 2, 0, 1)
    top, low = lid + .0029 * almond ** .6, lid - .0027 * almond ** .7
    hole = np.minimum(_step(top - Z, -.0002, .0012), _step(Z - low, -.0002, .0012)) * (almond > 0)
    dx += .0030 * np.exp(-((Z - top - .0016) / .0024) ** 2) * almond ** .5 + .0016 * np.exp(-((Z - low + .0016) / .0022) ** 2) * almond ** .5
    fold = a - (.0175 + .30 * np.clip(1.602 - Z, 0, .03))      # from the nostril to the corner of the mouth
    dx -= .0016 * np.exp(-(fold / .0030) ** 2) * _step(Z, 1.574, 1.582) * _step(Z, 1.606, 1.598)
    dx -= .0012 * np.exp(-((Z - top - .0052) / .0011) ** 2) * almond ** .5                             # crease of the lid
    dx -= .0014 * np.exp(-((Z - low + .0062) / .0026) ** 2) * almond ** .5 + .0030 * _bump(a, Z, .062, 1.6480, .012, .0150)
    uneven = np.array([[noise(Vector((float(y_) * 34, float(z_) * 34, 2.0))) for y_, z_ in zip(r0, r1)] for r0, r1 in zip(Y, Z)])
    X = X + front * (dx + .0009 * uneven - .0110 * hole)
    co = np.stack([X, Y, Z], 2).reshape(-1, 3)
    faces = [(j * nu + i, j * nu + (i + 1) % nu, (j + 1) * nu + (i + 1) % nu, (j + 1) * nu + i) for j in range(nv - 1) for i in range(nu)]
    me = bpy.data.meshes.new("face")
    me.from_pydata(co.tolist(), [], faces)
    me.polygons.foreach_set("use_smooth", [True] * len(faces))
    # Painted per vertex: skin, lips, brows, cropped hair.
    base, lip, hair = np.array([.47, .270, .168]), np.array([.36, .130, .105]), np.array([.012, .010, .009])
    lips = front * w ** .5 * np.exp(-((Z - 1.5716) / .0066) ** 4)
    arch = 1.6505 + .0025 * np.sin(np.clip((a - .012) / .036, 0, 1) * math.pi)
    brow = .95 * front * np.exp(-((Z - arch) / .0031) ** 2) * _step(a, .010, .015) * _step(a, .050, .042)
    crop = _step(Z + .30 * np.minimum(0, .010 - X) + .004 * uneven, 1.598, 1.622) * _step(X + .006 * uneven, .014, -.008) * .9
    warm = front * (.25 * _bump(a, Z, .040, 1.604, .020, .016) + .20 * np.exp(-((Z - 1.601) / .008) ** 2 - (a / .014) ** 2))
    col = base * (1 - .9 * warm[..., None] * np.array([.10, .32, .36])) * (1 + .10 * uneven[..., None])
    shade = front * (.30 * _bump(a, Z, .030, 1.6350, .019, .0100) + .22 * _step(Z, 1.580, 1.545) * _step(a, .050, .020))
    col = col * (1 - shade[..., None] * np.array([.75, .95, 1.0]))      # tired eyes, shaved chin
    lash = front * almond ** .5 * np.exp(-((Z - top) / .0009) ** 2) * .8
    for mask, c in ((lips * .9, lip), (np.maximum(brow, lash), hair), (crop, hair)):
        col = col * (1 - mask[..., None]) + c * mask[..., None]
    paint = np.concatenate([col, np.ones_like(col[..., :1])], 2).reshape(-1, 4).astype(np.float32)
    me.color_attributes.new("paint", "FLOAT_COLOR", "POINT").data.foreach_set("color", paint.reshape(-1))
    me.materials.append(skin())
    parts = [link(bpy.data.objects.new("face", me))]
    white, iris = principled("eye", (.62, .58, .54), .18), principled("iris", (.018, .010, .007), .10)
    bm = bmesh.new()
    limb(bm, (-.014, 0, 1.42), (-.004, 0, 1.565), .058, .056, ring=32)
    for k in (1, -1):
        limb(bm, (-.014, .078 * k, 1.612), (-.020, .083 * k, 1.640), .0085, .0125, flat=.55, ring=20)
        limb(bm, (-.008, .0795 * k, 1.606), (-.010, .080 * k, 1.612), .0065, .0070, flat=.6, ring=16)
    parts.append(fused("neck", bm, .0040, .5, 3))
    parts[-1].data.materials.append(skin())
    n = len(parts[-1].data.vertices)
    parts[-1].data.color_attributes.new("paint", "FLOAT_COLOR", "POINT").data.foreach_set(
        "color", np.tile(np.array([*base, 1], dtype=np.float32), n))
    for k in (1, -1):
        for r, dx, mat in ((.0118, 0, white), (.0068, .0057, iris)):
            bm = bmesh.new()
            bmesh.ops.create_uvsphere(bm, u_segments=28, v_segments=18, radius=r)
            for vert in bm.verts:
                vert.co += Vector((.0665 + dx, .0300 * k, 1.6350))
            e = bpy.data.meshes.new("eye")
            bm.to_mesh(e)
            bm.free()
            e.polygons.foreach_set("use_smooth", [True] * len(e.polygons))
            e.materials.append(mat)
            parts.append(link(bpy.data.objects.new("eye", e)))
    return parts


def _bone_weights(ob):
    """Weights fall off with distance measured in bone radii."""
    co = coords(ob.data)
    sleeve = _step(np.abs(co[:, 1]), .115, .200)
    w = {}
    for b, (_, h, t, r) in BONES.items():
        if b.startswith(("upperarm", "forearm")):
            r *= 1.35                              # loose sleeve
        w[b] = 1 / (_segment_distance(co, np.array(h), np.array(t)) / r + .05) ** 7
        if b.startswith("upperarm"):
            w[b] *= sleeve + 1e-4
        elif b in ("pelvis", "spine", "chest"):    # otherwise a raised arm pulls a wing out of the jacket
            w[b] *= 1 - _step(np.abs(co[:, 1]), .195, .235) * (co[:, 2] > 1.08) * .995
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


def _head_weights(ob):
    z = coords(ob.data)[:, 2]
    head = _step(z, 1.475, 1.545)
    assign(ob, {"head": head, "chest": 1 - head})


def body(jump):
    """jump: full gloves and balaclava. Otherwise bare fingertips and an open face."""
    from .soldier_uniform import uniform
    cloth_parts, head = uniform(jump), [_balaclava()] if jump else _face()
    dressed = join(cloth_parts)
    _bone_weights(dressed)
    skull = join(head)
    _head_weights(skull)
    ob = join([dressed, skull, _glove(1, not jump), _glove(-1, not jump)])
    ob.name = "soldier_body"
    rest_attribute(ob.data)
    return ob
