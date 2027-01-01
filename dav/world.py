"""Night environment: sky, cloud deck, city lights, airfield, fires, smoke, tracers."""
import math

import bpy
import numpy as np
from mathutils import Vector

from .core import Nodes, emission, light, link, material, mesh_object, principled, quads_object

HAZE = (.010, .019, .042)
MOON_DIR = Vector((.45, -.55, -.70)).normalized()  # direction the moonlight travels


def sky(stars=1.0, moon=2.2, ambient=1.0):
    """Dark gradient with stars, plus the moon as a sun lamp."""
    w = bpy.data.worlds.new("night")
    bpy.context.scene.world = w
    w.use_nodes = True
    w.node_tree.nodes.clear()
    n = Nodes(w.node_tree)
    d = n.new("ShaderNodeTexCoord").outputs["Generated"]
    z = n.new("ShaderNodeSeparateXYZ", {0: d}).outputs[2]
    grad = n.mix(n.remap(z, -.02, .55), (*[c * 1.5 for c in HAZE], 1), (.0016, .0032, .0095, 1))
    v = n.new("ShaderNodeTexVoronoi", {"Vector": d, "Scale": 150.0})
    dist, cell = v.outputs["Distance"], v.outputs["Color"]
    bright = n.math("POWER", n.new("ShaderNodeSeparateColor", {0: cell}).outputs[0], 7.0)
    star = n.math("MULTIPLY", n.remap(dist, .10, .02), n.math("MULTIPLY", bright, 2.6 * stars))
    star = n.math("MULTIPLY", star, n.remap(z, .02, .25))
    # Stars are for the camera only, so they add no noise to the lighting.
    cam = n.new("ShaderNodeLightPath").outputs["Is Camera Ray"]
    star = n.math("MULTIPLY", star, cam)
    a = n.new("ShaderNodeBackground", {"Color": grad, "Strength": ambient})
    b = n.new("ShaderNodeBackground", {"Color": (.80, .88, 1, 1), "Strength": star})
    add = n.new("ShaderNodeAddShader", {0: a.outputs[0], 1: b.outputs[0]})
    o = n.new("ShaderNodeOutputWorld")
    w.node_tree.links.new(add.outputs[0], o.inputs[0])
    if moon:
        return light("SUN", (0, 0, 100), (.62, .76, 1), moon, size=.02, target=Vector((0, 0, 100)) + MOON_DIR)


def _haze(n, shader, start, full, color=HAZE, strength=1.0):
    """Fade a shader to the horizon colour with distance from the camera."""
    d = n.new("ShaderNodeCameraData").outputs["View Distance"]
    fac = n.math("MULTIPLY", n.remap(d, start, full), strength)
    fog = n.new("ShaderNodeEmission", {"Color": (*color, 1), "Strength": 1.35})
    return n.new("ShaderNodeMixShader", {0: fac, 1: shader, 2: fog.outputs[0]}).outputs[0]


def _fbm(u, octaves, seed, billow=True, base=6, gain=.52):
    """Value noise at every pair of the coordinates u (0..1), scaled to 0..1."""
    n = len(u)
    rng = np.random.default_rng(seed)
    out, amp, total = np.zeros((n, n)), 1.0, 0.0
    for o in range(octaves):
        cells = base * 2 ** o
        g = rng.random((cells + 3, cells + 3))
        x = u * cells
        i = np.minimum(x.astype(int), cells - 1)
        f = x - i
        f = f * f * (3 - 2 * f)
        rows = g[i][:, i] * (1 - f)[None, :] + g[i][:, i + 1] * f[None, :]
        rows1 = g[i + 1][:, i] * (1 - f)[None, :] + g[i + 1][:, i + 1] * f[None, :]
        v = rows * (1 - f)[:, None] + rows1 * f[:, None]
        if billow and o:
            v = np.abs(2 * v - 1)  # round tops, creased valleys
        out += v * amp
        total += amp
        amp *= gain
    out /= total
    return (out - out.min()) / (out.max() - out.min())


def cloud_deck(z, size=64000, n=1300, height=620, seed=3, cover=.40, glows=(), haze=(5000, 26000)):
    """A displaced sheet of cumulus. glows: (x, y, radius) spots lit orange from below."""
    lin = np.linspace(-1, 1, n)
    lin = np.sign(lin) * np.abs(lin) ** 1.9 * size / 2  # denser near the middle
    u = lin / size + .5
    h = _fbm(u, 6, seed, base=34, gain=.46)
    big = _fbm(u, 2, seed + 1, billow=False, base=17)
    h = np.clip((h * .7 + big * .55) - cover, 0, None)
    h = (h / h.max()) ** .75
    X, Y = np.meshgrid(lin, lin, indexing="ij")
    verts = np.stack([X, Y, z + h * height], -1).reshape(-1, 3)
    idx = np.arange(n * n).reshape(n, n)
    quads = np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], -1).reshape(-1, 4)
    me = bpy.data.meshes.new("clouds")
    me.vertices.add(n * n)
    me.vertices.foreach_set("co", verts.astype(np.float32).reshape(-1))
    me.loops.add(len(quads) * 4)
    me.loops.foreach_set("vertex_index", quads.astype(np.int32).reshape(-1))
    me.polygons.add(len(quads))
    me.polygons.foreach_set("loop_start", np.arange(0, len(quads) * 4, 4, dtype=np.int32))
    me.polygons.foreach_set("use_smooth", np.ones(len(quads), dtype=bool))
    at = me.attributes.new("thick", "FLOAT", "POINT")
    at.data.foreach_set("value", h.astype(np.float32).reshape(-1))
    gl = np.zeros((n, n))
    for gx, gy, r in glows:
        gl += np.exp(-((X - gx) ** 2 + (Y - gy) ** 2) / r ** 2)
    ag = me.attributes.new("glow", "FLOAT", "POINT")
    ag.data.foreach_set("value", gl.astype(np.float32).reshape(-1))
    me.update(calc_edges=True)
    m, nd = material("cloud")
    geo = nd.new("ShaderNodeNewGeometry")
    th = nd.new("ShaderNodeAttribute", attribute_name="thick").outputs["Fac"]
    g = nd.new("ShaderNodeAttribute", attribute_name="glow").outputs["Fac"]
    fine = nd.noise(geo.outputs["Position"], .006, 5.0, .55)
    bump = nd.new("ShaderNodeBump", {"Strength": .30, "Distance": 40.0, "Height": fine})
    diff = nd.new("ShaderNodeBsdfDiffuse", {"Color": (.17, .20, .26, 1), "Normal": bump.outputs[0]})
    lit = nd.math("MULTIPLY", g, nd.remap(th, .75, .0, .15, 1.0))
    em = nd.new("ShaderNodeEmission", {"Color": (1, .33, .07, 1), "Strength": nd.math("MULTIPLY", lit, 1.1)})
    sh = nd.new("ShaderNodeAddShader", {0: diff.outputs[0], 1: em.outputs[0]}).outputs[0]
    sh = _haze(nd, sh, *haze)
    alpha = nd.remap(nd.math("ADD", th, nd.math("MULTIPLY", fine, .10)), .05, .30)
    tr = nd.new("ShaderNodeBsdfTransparent")
    nd.out(nd.new("ShaderNodeMixShader", {0: alpha, 1: tr.outputs[0], 2: sh}).outputs[0])
    m.surface_render_method = "BLENDED"
    me.materials.append(m)
    return link(bpy.data.objects.new("clouds", me))


def _card_material(name, kind):
    """Camera-facing cards. The 'light' colour attribute is (heat, seed, alpha)."""
    m, n = material(name)
    uv = n.new("ShaderNodeTexCoord").outputs["UV"]
    at = n.new("ShaderNodeAttribute", attribute_name="light").outputs["Color"]
    sep = n.new("ShaderNodeSeparateColor", {0: at})
    heat, seed, alpha = sep.outputs[0], sep.outputs[1], sep.outputs[2]
    xy = n.new("ShaderNodeSeparateXYZ", {0: uv})
    x = n.math("SUBTRACT", xy.outputs[0], .5)
    y = xy.outputs[1]
    tr = n.new("ShaderNodeBsdfTransparent").outputs[0]
    w = n.math("ADD", n.math("MULTIPLY", seed, 37.0), n.time(.9 if kind == "fire" else .10))
    if kind == "glow":
        r = n.math("SQRT", n.math("ADD", n.math("MULTIPLY", x, x),
                                  n.math("POWER", n.math("SUBTRACT", y, .5), 2.0)))
        f = n.math("POWER", n.remap(r, .5, 0.0), 6.0)
        flick = n.remap(n.noise(None, 1.0, 2.0, w=n.math("MULTIPLY", w, 5.0)), .3, .7, .65, 1.15)
        st = n.math("MULTIPLY", n.math("MULTIPLY", f, heat), flick)
        em = n.new("ShaderNodeEmission", {"Color": (1, .34, .07, 1), "Strength": st}).outputs[0]
        n.out(n.new("ShaderNodeAddShader", {0: em, 1: tr}).outputs[0])
    else:
        rise = n.time(-.9 if kind == "fire" else -.035)
        p = n.new("ShaderNodeCombineXYZ", {0: xy.outputs[0], 1: n.math("ADD", y, rise), 2: 0.0}).outputs[0]
        no = n.noise(p, 3.2 if kind == "fire" else 3.6, 6.0, .6, w=w)
        if kind == "fire":
            width = n.remap(y, 1.0, .05, .02, .46)
            body = n.math("SUBTRACT", 1.0, n.math("DIVIDE", n.math("ABSOLUTE", x), width))
            f = n.math("ADD", body, n.math("MULTIPLY", n.math("SUBTRACT", no, .58), 3.0))
            f = n.math("MULTIPLY", n.remap(f, .0, .9), n.remap(y, .0, .08))
            col = n.mix(n.remap(f, .1, 1.0), (1, .10, .01, 1), (1, .55, .16, 1))
            em = n.new("ShaderNodeEmission", {"Color": col, "Strength": n.math("MULTIPLY", heat, f)}).outputs[0]
            n.out(n.new("ShaderNodeMixShader", {0: n.remap(f, 0, .5), 1: tr, 2: em}).outputs[0])
        else:
            lean = n.math("MULTIPLY", n.math("POWER", y, 1.6), .22)
            width = n.remap(y, .0, 1.0, .06, .30)
            body = n.math("SUBTRACT", 1.0, n.math("DIVIDE", n.math("ABSOLUTE", n.math("SUBTRACT", n.math("ADD", x, .11), lean)), width))
            f = n.math("ADD", body, n.math("MULTIPLY", n.math("SUBTRACT", no, .5), 2.4))
            a = n.math("MULTIPLY", n.math("MULTIPLY", n.remap(f, .0, .8), alpha), n.remap(y, 1.0, .45))
            col = n.mix(n.math("POWER", n.remap(y, .45, .0), 2.0), (.030, .033, .042, 1), (.80, .19, .035, 1))
            shade = n.mix(n.remap(no, .35, .65), (.35, .35, .35, 1), (1, 1, 1, 1))
            col = n.new("ShaderNodeMix", {0: 1.0, 6: col, 7: shade}, data_type="RGBA", blend_type="MULTIPLY").outputs[2]
            em = n.new("ShaderNodeEmission", {"Color": col, "Strength": 1.0}).outputs[0]
            n.out(n.new("ShaderNodeMixShader", {0: a, 1: tr, 2: em}).outputs[0])
    m.surface_render_method = "BLENDED"
    return m


def _mat(name, make):
    return bpy.data.materials.get(name) or make()


def cards(kind, items, eye):
    """items: (x, y, z, width, height, heat, alpha). Upright cards turned toward eye; glows lie flat if seen from above."""
    if not items:
        return None
    rng = np.random.default_rng(len(items))
    eye = Vector(eye)
    quads, cols = [], []
    for x, y, z, w, h, heat, alpha in sorted(items, key=lambda i: -(Vector(i[:3]) - eye).length):
        p = Vector((x, y, z))
        view = (eye - p).normalized()
        up = Vector((0, 0, 1)) if abs(view.z) < .93 else Vector((1, 0, 0))
        right = up.cross(view).normalized()
        up2 = view.cross(right)
        if kind == "glow":
            p = p + view * w * .55  # in front of the ground, so the card is not cut by it
            o = p - right * w / 2 - up2 * h / 2
        else:
            o = p - right * w / 2
        quads.append([o, o + right * w, o + right * w + up2 * h, o + up2 * h])
        cols.append((heat, rng.random(), alpha))
    ob = quads_object(kind, quads, cols, _mat("card_" + kind, lambda: _card_material("card_" + kind, kind)))
    ob.visible_shadow = False
    return ob


def fire(x, y, size, eye, z=0.0, smoke=True, heat=14.0, lamp=True):
    """A burning target: flames, a glow on the ground and a smoke column."""
    rng = np.random.default_rng(int(abs(x * 13 + y * 7)) + 1)
    flames = [(x + rng.normal(0, size * .30), y + rng.normal(0, size * .30), z,
               size * rng.uniform(.5, .9), size * rng.uniform(.7, 1.25), heat, 1) for _ in range(4)]
    cards("fire", flames, eye)
    cards("glow", [(x, y, z + size * .5, size * 15, size * 12, heat * .030, 1)], eye)
    if smoke:
        cards("smoke", [(x, y, z + size * .3, size * 7, size * 11, 1, .93)], eye)
    if lamp:
        light("POINT", (x, y, z + size * .6), (1, .38, .10), size ** 2 * 900, size=size * .4, shadow=False)


def _ground_material(haze):
    m, n = material("ground")
    pos = n.new("ShaderNodeNewGeometry").outputs["Position"]
    field = n.noise(pos, .0022, 5.0, .6)
    col = n.mix(n.remap(field, .40, .62), (.014, .018, .016, 1), (.027, .030, .026, 1))
    sh = n.new("ShaderNodeBsdfDiffuse", {"Color": col}).outputs[0]
    n.out(_haze(n, sh, *haze))
    return m


def _river_y(x):
    return 1500 + 520 * np.sin(x / 2600.0) + 180 * np.sin(x / 900.0 + 1)


def city(seed=5, lamps=26000, size=15000, lamp_size=7.0, strength=5.0, runway=True, haze=(6000, 16000), fires=()):
    """Ground at z=0 seen from above: street lights, a river, and a darkened airfield at the origin (runway along X)."""
    s = size
    mesh_object("ground", [(-s, -s, -1), (s, -s, -1), (s, s, -1), (-s, s, -1)], [(0, 1, 2, 3)], _ground_material(haze), smooth=False)
    rng = np.random.default_rng(seed)
    # Streets: a grid whose lights thin out away from a few town centres.
    centres = np.array([(3800, 2600, 2300), (-1200, -2600, 1500), (1500, -1500, 1200), (-4200, 1800, 1300), (5200, -2400, 1500)])
    pts = []
    while sum(len(p) for p in pts) < lamps:
        k = 60000
        c = centres[rng.integers(0, len(centres), k)]
        p = c[:, :2] + rng.normal(0, 1, (k, 2)) * c[:, 2:3]
        major = rng.random(k) < .35
        grid = np.where(major, 420.0, 105.0)
        axis = rng.integers(0, 2, k)
        for a in (0, 1):
            on = axis == a
            p[on, a] = np.round(p[on, a] / grid[on]) * grid[on]
        p[:, 0] += .10 * p[:, 1]  # streets slightly off the runway axis
        d = np.abs(p[:, 1] - _river_y(p[:, 0]))
        field = (np.abs(p[:, 0]) < 2100) & (np.abs(p[:, 1]) < 620)
        keep = (d > 210) & ~field
        # Blackouts: whole districts without power.
        block = np.sin(p[:, 0] / 610 + 2) * np.sin(p[:, 1] / 540) + .35 * np.sin(p[:, 0] / 210) > -.25
        pts.append(p[keep & block])
    p = np.concatenate(pts)[:lamps]
    warm = np.array([(1, .50, .16), (1, .62, .30), (.85, .92, 1), (1, .42, .10)])[rng.choice(4, lamps, p=[.5, .25, .1, .15])]
    power = strength * rng.lognormal(-.6, .8, lamps)[:, None]
    r = lamp_size * rng.uniform(.6, 1.2, lamps)
    o = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)])
    quads = np.zeros((lamps, 4, 3))
    quads[:, :, :2] = p[:, None, :] + o[None] * r[:, None, None]
    quads[:, :, 2] = 9
    m, n = material("lamps")
    at = n.new("ShaderNodeAttribute", attribute_name="light").outputs["Color"]
    em = n.new("ShaderNodeEmission", {"Color": at, "Strength": 1.0}).outputs[0]
    n.out(_haze(n, em, haze[0] * .8, haze[1]))
    quads_object("lamps", quads, warm * power, m).visible_shadow = False
    if runway:
        airfield()


def airfield():
    """Generic single-runway field: runway, taxiway, apron, terminal, hangars, fuel tanks. Not a real layout."""
    tar = principled("tarmac", (.030, .031, .034), .85)
    paint = principled("paint", (.42, .42, .40), .8)
    wall = principled("building", (.075, .078, .085), .8)

    def slab(x, y, w, d, z, mat):
        mesh_object("slab", [(x - w / 2, y - d / 2, z), (x + w / 2, y - d / 2, z), (x + w / 2, y + d / 2, z), (x - w / 2, y + d / 2, z)],
                    [(0, 1, 2, 3)], mat, smooth=False)

    def block(x, y, w, d, h):
        v = [(x + sx * w / 2, y + sy * d / 2, z) for z in (0, h) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        mesh_object("block", v, [(4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)], wall, smooth=False)

    slab(0, 0, 3000, 45, .3, tar)
    slab(0, -190, 2800, 24, .3, tar)
    slab(250, -330, 900, 210, .3, tar)
    for x in (-1400, -700, 0, 700, 1400):
        slab(x, -95, 24, 190, .25, tar)
    for x in range(-1400, 1401, 60):
        slab(x, 0, 30, 1.2, .5, paint)
    for e in (-1, 1):
        for k in range(-3, 4):
            slab(e * 1440, k * 5.5, 32, 2.2, .5, paint)
    block(250, -470, 420, 60, 18)
    block(250, -510, 120, 50, 26)
    block(560, -470, 26, 26, 46)
    for x in (-420, -330, -240):
        block(x, -400, 70, 60, 20)
    for x in range(700, 1000, 60):
        block(x, -430, 36, 36, 16)


def tracers(origin, toward, count, seed, frames, speed=620.0, color=(1, .42, .10), spread=.05, size=1.6, length=46.0, strength=18):
    """Bursts of tracer fire that travel along a direction and loop through the shot."""
    rng = np.random.default_rng(seed)
    mat = _mat("tracer_%d" % seed, lambda: emission("tracer_%d" % seed, color, strength))
    o, d0 = Vector(origin), Vector(toward).normalized()
    for i in range(count):
        d = (d0 + Vector(rng.normal(0, spread, 3))).normalized()
        q = d.to_track_quat("X", "Z")
        side, up = q @ Vector((0, 1, 0)) * size, q @ Vector((0, 0, 1)) * size
        half = d * length / 2
        ob = mesh_object("tracer", [-half - side, half - side, half + side, -half + side, -half - up, half - up, half + up, -half + up],
                         [(0, 1, 2, 3), (4, 5, 6, 7)], mat, smooth=False)
        ob.visible_shadow = False
        f0 = int(i // 5 * 26 + (i % 5) * 3 + rng.integers(0, 3)) % max(frames, 1) + 1
        life = 52
        for f, k in ((f0, 0.0), (f0 + life, 1.0)):
            ob.location = o + d * speed * life / 24 * k
            ob.keyframe_insert("location", frame=f)
        from .core import fcurves
        for fc in fcurves(ob):
            for kp in fc.keyframe_points:
                kp.interpolation = "LINEAR"
        for f, hid in ((1, True), (f0, False), (f0 + life, True)):
            if f == 1 and f0 == 1:
                continue
            ob.hide_render = hid
            ob.keyframe_insert("hide_render", frame=f)


def explosion(x, y, size, frame, eye, z=0.0):
    """Flash and fireball that fade in about a second and a half."""
    for kind, scale, peak, life in (("glow", 22, 3.2, 22), ("fire", 2.2, 30, 34)):
        ob = cards(kind, [(0, 0, 0, size * scale, size * scale, peak, 1)], Vector(eye) - Vector((x, y, z)))
        ob.location = (x, y, z)
        for f, s in ((frame - 1, .001), (frame + 1, .7), (frame + 5, 1.0), (frame + life, .001)):
            ob.scale = (s, s, s)
            ob.keyframe_insert("scale", frame=f)
    lamp = light("POINT", (x, y, z + size), (1, .45, .15), 0, size=size, shadow=False)
    for f, e in ((frame - 1, 0), (frame + 1, size ** 2 * 9000), (frame + 24, 0)):
        lamp.data.energy = e
        lamp.data.keyframe_insert("energy", frame=f)


def streaks(volume, direction, count, seed, frames, speed, length, size=.004, strength=.5, color=(.6, .75, 1), parent=None):
    """Wind-blown mist lines that cross a box ((x0,y0,z0),(x1,y1,z1)) along direction and wrap around."""
    rng = np.random.default_rng(seed)
    lo, hi = np.array(volume[0]), np.array(volume[1])
    d = Vector(direction).normalized()
    span = float(abs(np.array(d) @ (hi - lo)))
    m, n = material("streak_%d" % seed)
    uv = n.new("ShaderNodeSeparateXYZ", {0: n.new("ShaderNodeTexCoord").outputs["UV"]})
    f = n.math("MULTIPLY", n.remap(n.math("ABSOLUTE", n.math("SUBTRACT", uv.outputs[0], .5)), .5, .1),
               n.remap(n.math("ABSOLUTE", n.math("SUBTRACT", uv.outputs[1], .5)), .5, .0))
    em = n.new("ShaderNodeEmission", {"Color": (*color, 1), "Strength": n.math("MULTIPLY", f, strength)}).outputs[0]
    n.out(n.new("ShaderNodeAddShader", {0: em, 1: n.new("ShaderNodeBsdfTransparent").outputs[0]}).outputs[0])
    m.surface_render_method = "BLENDED"
    side = d.cross(Vector((.3, .5, .8))).normalized()
    quads = []
    for p in rng.uniform(lo, hi, (count, 3)):
        p = Vector(p)
        for k in (-1, 0, 1):
            c = p + d * span * k
            l, w = d * length / 2, side * size
            quads.append([c - l - w, c + l - w, c + l + w, c - l + w])
    ob = quads_object("streaks", quads, np.ones((len(quads), 3)), m, parent)
    ob.visible_shadow = False
    period = max(2, int(span / speed * 24))
    fc = [ob.driver_add("location", i) for i in range(3)]
    for i, c in enumerate(fc):
        c.driver.expression = f"(frame%{period})/{period}*{d[i] * span:.5f}"
    return ob
