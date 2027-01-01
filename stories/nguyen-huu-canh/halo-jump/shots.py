"""The 50-second night jump. Run by render.py:
blender -b --factory-startup -P shots.py -- <shot> <preset> <output folder> [first last [step]]
"""
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(Path(__file__).parent)]

import bpy  # noqa: E402
import numpy as np  # noqa: E402
from mathutils import Matrix, Quaternion, Vector  # noqa: E402

from timeline import ALTIMETER, CANOPY_FRAME, EXPLOSIONS, GREEN_FRAME, SHOTS  # noqa: E402
from dav import render, soldier as S, world as W  # noqa: E402
from dav.c130j import Hercules  # noqa: E402
from dav.canopy import canopy  # noqa: E402
from dav.core import (FPS, animate_camera, camera, emission, empty, key, lerp, light, link,  # noqa: E402
                      look_at, mesh_object, principled, reset, shake, smoothstep)

# Burning targets around the airfield: x, y, size in metres.
FIRES = [(-520, -395, 26), (820, -430, 38), (1250, 260, 22), (-1500, 420, 24), (-760, 1050, 30), (380, 700, 20),
         (1900, -1100, 34), (-2300, -500, 26), (2600, 900, 28), (150, -1700, 30), (-300, 1250, 20)]

# More of them for the high shot, where the whole city is in view.
FAR_FIRES = [(-700, -1500, 30), (300, -900, 36), (1500, -300, 30), (900, 1500, 40), (2600, -300, 44), (3600, 1200, 46), (2300, 2700, 50),
             (4600, -900, 50), (-900, 1900, 40), (5200, 2900, 60), (200, 3300, 48), (3300, -2300, 46)]


def text(body, size, loc=(0, 0, 0), color=(1, 1, 1), strength=1.0, parent=None, align="CENTER"):
    cu = bpy.data.curves.new("text", "FONT")
    cu.body, cu.size, cu.align_x, cu.align_y = body, size, align, "CENTER"
    cu.materials.append(emission("text", color, strength))
    ob = link(bpy.data.objects.new("text", cu), parent)
    ob.location = loc
    return ob


def put(sol, centre, rot, frame=None, pivot=(0, 0, 1.15)):
    """Place a soldier so that the pivot point of the rest pose lands on centre."""
    sol.place((0, 0, 0), rot)
    sol.place(Vector(centre) - sol.ob.rotation_quaternion @ Vector(pivot), rot, frame)


def on_bone(sol, bone, point):
    """Where a rest-pose point carried by a bone is now, in world space."""
    bpy.context.view_layer.update()
    pb = sol.ob.pose.bones[bone]
    return sol.ob.matrix_world @ pb.matrix @ sol.ob.data.bones[bone].matrix_local.inverted() @ Vector(point)


def battlefield(eye, smoke=True, scale=1.5, extra=(), **city):
    W.city(**city)
    for x, y, s in [*FIRES, *extra]:
        W.fire(x, y, s * scale, eye, smoke=smoke)


def sh010(frames):
    """Title and fiction notice."""
    w = bpy.data.worlds.new("black")
    bpy.context.scene.world = w
    w.use_nodes = True
    w.node_tree.nodes["Background"].inputs[0].default_value = (0, 0, 0, 1)
    cam = camera(50)
    cam.location, cam.rotation_quaternion = (0, 0, 10), Quaternion()
    text("CHIẾN DỊCH NGUYỄN HỮU CẢNH", .40, (0, .55, 0), (.95, .90, .80))
    text("Trích đoạn: Nhảy dù đêm", .22, (0, .02, 0), (.55, .60, .66))
    text("TÁC PHẨM HƯ CẤU. Mọi sự kiện trong phim đều không có thật.", .17, (0, -.75, 0), (.85, .25, .12))
    return 0.0


CLOUD_TOP = -1700          # relative to the aircraft
GLOWS = [(-9000, -3000, 900), (-11000, -5200, 1300), (-7000, -6200, 700), (-12500, 500, 1100), (-8200, -900, 650), (-9500, 3600, 800)]


def drifting_clouds(frames, speed=105, **kw):
    """Cloud deck that slides aft, as seen from the aircraft."""
    deck = W.cloud_deck(CLOUD_TOP, glows=GLOWS, **kw)
    for f in (1, frames):
        key(deck, "location", f, (-speed * (f - 1) / FPS, 0, 0), "LINEAR")
    return deck


def sh020(frames):
    """The C-130J alone above the clouds, glow of distant strikes behind it."""
    W.sky(stars=1.3, moon=3.4)
    drifting_clouds(frames)
    plane = Hercules(frames, lamps=None)
    plane.nav_lights(frames)
    for f in range(1, frames + 1, 8):
        t = (f - 1) / FPS
        plane.root.rotation_euler = (math.radians(1.3 * math.sin(t * .7)), math.radians(.6 * math.sin(t * .9 + 1)), 0)
        plane.root.keyframe_insert("rotation_euler", frame=f)
    cam = camera(34)
    def path(t, u):
        eye = lerp((27, 19, 4.6), (45, 30, 7.5), smoothstep(u)) + shake(t, .05)
        return eye, lerp((1, 0, 1.6), (-3, -1, 1.2), u)
    animate_camera(cam, frames, path)
    light("SUN", (0, 0, 50), (1, .45, .18), .10, .3, target=(1.0, .8, 50.5), shadow=False)
    return 0.5


def facing_aft(sol, x, y, floor, f=None, turn=0.0):
    sol.place((x, y, floor), (0, 0, 180 + turn), f)


def sh030(frames):
    """Inside the bay: two files of jumpers wait while the ramp opens on the night."""
    W.sky(stars=1.2, moon=2.4)
    drifting_clouds(frames)
    plane = Hercules(frames)
    plane.jump_light(green=False)
    plane.open_ramp(49, 130)
    n = 0
    for row in range(4):
        for side in (1, -1):
            s = S.Soldier("j%d" % n)
            for f in range(1, frames + 1, 6):
                t = f / FPS
                pose = S.stand(t * 1.1 + n * 1.3)
                pose["bend"] = (1.2 * math.sin(t * 1.7 + n), pose["bend"][1] + 2 * math.sin(t * 1.3 + n * 2), 0)
                s.pose(f, **pose)
            facing_aft(s, -1.35 - row * .95 + .12 * ((n * 7) % 3 - 1), side * .62, plane.floor, turn=4 * ((n * 5) % 3 - 1))
            n += 1
    boss = S.Soldier("commander", hide=("rifle", "pack", "pack_strap_l", "pack_strap_r"))
    for f in range(1, frames + 1, 4):
        up = smoothstep((f - 96) / 16)
        wave = math.sin(f / FPS * 5) * .05
        point = dict(S.stand(f / FPS), upperarm_l=(.25, .55, .75), forearm_l=(.1 + wave, -.1, 1), hand_l=(.1 + wave, 0, 1))
        boss.pose(f, **S.blend(S.stand(f / FPS), point, up))
    boss.place((-4.85, 0, plane.floor), (0, 0, 0))
    cam = camera(23)
    def path(t, u):
        rough = .006 + .020 * smoothstep((t - 2.2) / 2)
        eye = lerp((1.3, .10, plane.floor + 1.80), (.0, 0, plane.floor + 1.74), smoothstep(u)) + shake(t, rough)
        return eye, Vector((-8, 0, plane.floor + 1.42)), .012 * math.sin(t * 1.3)
    animate_camera(cam, frames, path)
    light("AREA", (.9, 0, plane.floor + 2.2), (1, .34, .22), 30, 1.2, target=(-2.5, 0, plane.floor + 1.1))
    W.streaks(((-15, -1.6, plane.floor), (-7, 1.6, plane.floor + 2.6)), (-1, .05, .1), 50, 5, frames, 30, 1.0, size=.004, strength=.22)
    return 0.7


def leap(sol, f0, x0, y, edge, floor, frames, speed=3.3):
    """Run down the ramp, go off the edge and drop away aft."""
    run_time = (x0 - edge) / speed
    for f in range(1, frames + 1, 2):
        t = (f - f0) / FPS
        if t < 0:
            sol.pose(f, **S.brace(f / FPS * 2 + y * 3))
            facing_aft(sol, x0, y, floor, f)
        elif t < run_time:
            k = smoothstep(t / .25)
            sol.pose(f, **S.blend(S.brace(y * 3), S.run(t * 11), k))
            facing_aft(sol, x0 - speed * t * (.5 + .5 * k), y, floor, f)
        else:
            a = t - run_time
            k = smoothstep(a / .55)
            sol.pose(f, **S.blend(S.run(run_time * 11 + a * 4), S.freefall(f / FPS), k))
            sol.place((edge - speed * a - 6.5 * a * a, y * (1 + .6 * a), floor + .9 * a - 4.9 * a * a), (6 * a * (1 if y > 0 else -1), 62 * k, 180), f)


def sh040(frames):
    """On the ramp edge: red, green, go."""
    W.sky(stars=1.0, moon=2.6)
    drifting_clouds(frames)
    plane = Hercules(frames)
    plane.open_ramp()
    plane.jump_light(GREEN_FRAME)
    edge = plane.ramp_edge()
    fl = plane.floor
    for i, (dx, y, delay) in enumerate([(.55, .70, 12), (1.0, -.55, 24), (2.0, .55, 42), (2.6, -.60, 56), (3.6, .60, 72), (4.3, -.55, 86)]):
        leap(S.Soldier("j%d" % i), GREEN_FRAME + delay, edge + dx, y, edge + .15, fl, frames)
    cam = camera(30)
    def path(t, u):
        k = smoothstep((t - 3.2) / 3.5)
        eye = lerp((edge - 2.7, 2.0, fl + 1.15), (edge - 4.0, 2.5, fl + .60), k) + shake(t, .022)
        return eye, lerp((edge + 1.1, .0, fl + 1.12), (edge + .6, -.1, fl + .85), k)
    animate_camera(cam, frames, path)
    light("AREA", (edge - 4, 3.5, fl + 3.5), (.45, .62, 1), 210, 1.5, target=(edge + .8, 0, fl + 1))
    for y in (-1.0, 1.0):
        light("POINT", (edge + 2.6, y, fl + 2.1), (1, .08, .04), 70, .15)
    W.streaks(((edge - 6, -3, fl - 1), (edge + 1, 3, fl + 3)), (-1, .03, .08), 46, 6, frames, 34, 1.1, size=.004, strength=.20)
    return 0.6


def sh050(frames):
    """Falling away: the aircraft shrinks into the stars."""
    W.sky(stars=1.5, moon=3.2)
    plane = Hercules(frames)
    plane.nav_lights(frames)
    plane.open_ramp()
    plane.jump_light(green=True)
    edge, fl = plane.ramp_edge(), plane.floor
    for f in range(1, frames + 1, 4):
        t = (f - 1) / FPS
        key(plane.root, "location", f, (4.5 * t + 1.3 * t * t, 0, 1.2 * t + .9 * t * t), "LINEAR")
    for i, (age, y) in enumerate([(1.25, .5), (.85, -.5), (.45, .55), (.05, -.45), (-.55, .5), (-1.1, -.5)]):
        s = S.Soldier("j%d" % i)
        for f in range(1, frames + 1, 3):
            t = (f - 1) / FPS
            a = t + age
            base = Vector((4.5 * min(t, -age) + 1.3 * min(t, -age) ** 2, 0, 0)) if age < 0 else Vector()
            if a < 0:
                s.pose(f, **S.brace(i))
                s.place(Vector((edge + .4 - a * 2.2, y, fl + 1.2 * t + .9 * t * t)) + Vector((4.5 * t + 1.3 * t * t, 0, 0)), (0, 0, 180), f)
            else:
                s.pose(f, **S.freefall(t + i))
                s.place(base + Vector((edge - 2.2 * a - 1.3 * a * a, y * (1 + 1.5 * a), fl - 2.3 * a * a - .6 * a)),
                        (math.sin(t * 2 + i) * 10, 70 + 15 * min(a, 1), 180 + 14 * math.sin(t + i * 2)), f)
    cam = camera(24)
    def path(t, u):
        eye = Vector((edge - 9.5 - 1.6 * t, 3.4 + .5 * t, fl - 6.5 - 3.6 * t)) + shake(t, .06)
        return eye, lerp((edge + 1.0, 0, fl - .9), (edge + 4.5, 0, fl - 1.0), smoothstep(u)), .10 * u
    animate_camera(cam, frames, path)
    light("AREA", (edge - 12, 6, fl - 12), (1, .45, .18), 170, 6, target=(edge, 0, fl))
    return 1.0


def sh060(frames):
    """Freefall: the camera swings around the jumper above the burning city."""
    W.sky(stars=.8, moon=2.6)
    z0, fall = 3300, 55
    battlefield((-1500, -2300, z0 - 250), smoke=True, scale=2.6, extra=FAR_FIRES, lamps=26000, strength=3.5, haze=(7000, 17000))
    start = Vector((-1500, -2300, z0))
    hero = S.Soldier("hero")
    others = [(S.Soldier("j%d" % i), Vector(o)) for i, o in enumerate([(-9, 7, 7), (-17, -5, 13), (11, 15, 16)])]
    def centre(t):
        return start + Vector((6 * t, 0, -fall * t))
    for f in range(1, frames + 1, 2):
        t = (f - 1) / FPS
        for k, (s, off) in enumerate([(hero, Vector())] + others):
            tt = t + k * 1.7
            s.pose(f, **S.freefall(tt))
            put(s, centre(t) + off + Vector((0, math.sin(tt * 1.3) * .10, math.sin(tt * 2.1) * .06)),
                (math.sin(tt * 1.6) * 5, 90 + math.sin(tt * 1.1) * 4, 195 + math.sin(tt * .7) * 6), f)
    cam = camera(26)
    def path(t, u):
        a = math.radians(40 + 180 * smoothstep(u))
        up = 2.5 * (1 - smoothstep(u * 1.1)) + .30
        r = 2.1 + .7 * smoothstep(u)
        c = centre(t)
        eye = c + Vector((r * math.cos(a), r * math.sin(a), up)) + shake(t, .035)
        return eye, c + Vector((.1, 0, -.10 - .15 * u)), math.radians(6 * math.sin(t * .8))
    animate_camera(cam, frames, path)
    rig = empty("rig")
    for f in (1, frames):
        key(rig, "location", f, centre((f - 1) / FPS), "LINEAR")
    light("AREA", (1.5, 2.5, -3.5), (1, .42, .14), 110, 3, parent=rig, target=(0, 0, 0))
    light("AREA", (-3, -2, 3), (.50, .68, 1), 240, 2.5, parent=rig, target=(0, 0, 0))
    light("AREA", (-3.4, -3.0, .6), (.62, .74, 1), 60, 1.6, parent=rig, target=(0, 0, 0))
    light("AREA", (.5, -3.2, 2.2), (.60, .74, 1), 150, 1.0, parent=rig, target=(0, 0, 0))   # rim from behind
    W.streaks(((-6, -6, -7), (6, 6, 7)), (0, 0, 1), 70, 4, frames, 38, .7, size=.004, strength=.10, parent=rig)
    return 0.4


def sh070(frames):
    """Wrist altimeter counts down to 900."""
    W.sky(stars=.5, moon=1.5)
    battlefield((0, 0, 1100), smoke=False, lamps=16000, lamp_size=5)
    hero = S.Soldier("hero", hide=("rifle",))
    c = Vector((-600, -1300, 1100))
    check = S.blend(S.freefall(0), dict(upperarm_l=(.55, .75, .25), forearm_l=(.55, -.75, .55), hand_l=(.45, -.8, .5)), 1.0)
    check["upperarm_l"], check["forearm_l"], check["hand_l"] = (.60, .70, .15), (.50, -.72, .50), (.45, -.80, .45)
    hero.pose(**check)
    put(hero, c, (0, 78, 0))
    n_rest = Vector((0, .751, .660))
    dial = Vector((.014, .564, 1.101)) + n_rest * .0104
    p = on_bone(hero, "forearm_l", dial)
    nrm = (on_bone(hero, "forearm_l", dial + n_rest) - p).normalized()
    along = (on_bone(hero, "forearm_l", dial + Vector((0, .660, -.751)).normalized()) - p).normalized()
    up = (nrm.cross(along)).normalized()
    if up.z < 0:
        up, along = -up, -along
    basis = Matrix((along, up, nrm)).transposed().to_4x4()
    face = empty("dial")
    face.matrix_world = Matrix.Translation(p) @ basis
    hero.ob.parent = None
    ring = bpy.data.materials.new("dial")
    mesh_object("glassface", [(.0295 * math.cos(a), .0295 * math.sin(a), .0003) for a in np.linspace(0, math.tau, 48, endpoint=False)],
                [tuple(range(48))], principled("dial_face", (.006, .006, .008), .25, emit=(.10, .012, .008), strength=.25), face)
    bpy.data.materials.remove(ring)
    for k in range(40):
        a = math.tau * k / 40
        r0, w = (.0235 if k % 5 == 0 else .0258), .00035
        d, s = Vector((math.cos(a), math.sin(a), 0)), Vector((-math.sin(a), math.cos(a), 0)) * w
        o = Vector((0, 0, .0006))
        mesh_object("tick", [d * r0 - s + o, d * .028 - s + o, d * .028 + s + o, d * r0 + s + o], [(0, 1, 2, 3)],
                    bpy.data.materials.get("tick") or emission("tick", (1, .25, .12), .9), face, smooth=False)
    text("ĐỘ CAO", .0052, (0, .0130, .0007), (1, .28, .14), 1.2, face)
    text("MÉT", .0052, (0, -.0125, .0007), (1, .28, .14), 1.2, face)
    hi, lo, last = ALTIMETER
    shown = {}
    for f in range(1, frames + 1):
        value = hi + (lo - hi) * min(1, (f - 1) / (last - 1))
        shown.setdefault(int(round(value / 10) * 10), []).append(f)
    for value, fs in shown.items():
        ob = text(str(value), .0185, (0, 0, .0007), (1, .10, .04), 3.2, face)
        for f, hid in ((0, True), (fs[0], False), (fs[-1] + 1, True)):
            ob.hide_render = hid
            ob.keyframe_insert("hide_render", frame=f)
    cam = camera(70, fstop=2.8, focus=face, near=.05)
    def path(t, u):
        d = .42 - .17 * smoothstep(u)
        eye = p + nrm * d + along * .05 * (1 - u) - up * .10 + shake(t, .0022)
        return eye, p + shake(t, .0012, 9), .06 * math.sin(t * 2.2)
    animate_camera(cam, frames, path)
    light("AREA", p + nrm * .5 + up * .7 + along * .4, (.55, .70, 1), 5, .5, target=p)
    light("AREA", p - up * .8 + nrm * .15, (1, .40, .12), 7, .6, target=p)
    W.streaks((p - Vector((.5, .5, .5)), p + Vector((.5, .5, .5))), (0, 0, 1), 26, 8, frames, 9, .25, size=.0008, strength=.35)
    return 0.3


def sh080(frames):
    """Ripcord, then the canopy snaps open."""
    W.sky(stars=1.0, moon=3.2)
    c0 = Vector((-500, -1500, 900))
    battlefield(c0, smoke=True, lamps=24000, lamp_size=4, strength=4)
    hero = S.Soldier("hero")
    can = canopy()
    pull, full = CANOPY_FRAME - 20, CANOPY_FRAME + 16
    def centre(f):
        """Height relative to the camera: falls in at first, then is snatched upward."""
        k = smoothstep((f - pull) / (full - pull))
        return c0 + Vector((1.5 * f / FPS, 0, 2.6 * k - 1.1 * max(0, f - full) / FPS))
    grab = dict(S.freefall(0), upperarm_r=(.15, -1, -.35), forearm_r=(.95, .45, -.05), hand_r=(.9, .5, 0),
                fingers_r=S.GRIP)
    for f in range(1, frames + 1, 1):
        t = (f - 1) / FPS
        k = smoothstep((f - pull - 2) / 24)
        body = S.blend(S.freefall(t), grab, smoothstep((f - 3) / 9)) if f < pull else S.blend(grab, S.hang(t), k)
        kick = math.exp(-max(0, f - 32) / 13) * math.sin(max(0, f - 32) * .42)
        hero.pose(f, **body)
        put(hero, centre(f), (0, 90 * (1 - k) - 26 * kick * (f > 32), 0), f, pivot=(-.05, 0, 1.45))
        o = smoothstep((f - pull) / 10)            # line stretch
        s = smoothstep((f - pull - 9) / 18)        # inflation
        over = 1 + .10 * math.exp(-max(0, f - full + 8) / 7) * math.sin(max(0, f - full + 8) * .6)
        can.location = centre(f) + Vector((-.08, 0, .08))
        can.scale = (max(.04, .10 * o + .90 * s), max(.02, .05 * o + .95 * s * over), max(.03, o * (.86 + .14 * s)))
        can.rotation_euler = (0, math.radians(-18 * (1 - s) + 9 * kick), 0)
        for path in ("location", "scale", "rotation_euler"):
            can.keyframe_insert(path, frame=f)
        hid = f <= pull
        for ob in (can, *can.children):
            if f in (1, pull + 1):
                ob.hide_render = hid
                ob.keyframe_insert("hide_render", frame=f)
    for i, off in enumerate([(38, 30, -14), (64, -12, 10), (90, 42, 22), (52, 62, 4)]):
        o = S.Soldier("j%d" % i)
        o.pose(**S.hang(i))
        put(o, c0 + Vector(off), (0, 0, i * 9), pivot=(-.05, 0, 1.45))
        oc = canopy()
        oc.location, oc.rotation_euler = c0 + Vector(off) + Vector((-.08, 0, .08)), (0, 0, math.radians(i * 9))
    cam = camera(20)
    def path(t, u):
        k = smoothstep((u - .15) / .55)
        eye = c0 + lerp((-1.9, -2.3, .75), (-6.6, -9.2, 6.3), k) + shake(t, .03 + .10 * math.exp(-abs(u - .36) * 14))
        return eye, c0 + lerp((0, 0, .1), (1.4, 0, 4.0), k)
    animate_camera(cam, frames, path)
    light("AREA", c0 + Vector((2, -6, -8)), (1, .42, .14), 450, 6, target=c0 + Vector((0, 0, 3)))
    light("AREA", c0 + Vector((-9, -4, 12)), (.50, .68, 1), 1700, 6, target=c0 + Vector((0, 0, 4)))
    light("AREA", c0 + Vector((2.5, 3.2, 3.6)), (.60, .74, 1), 900, 1.2, target=c0 + Vector((0, 0, 1)))   # rim from behind
    return 0.5


def sh090(frames):
    """Gliding in over the burning airfield."""
    W.sky(stars=.8, moon=2.8)
    start, v = Vector((-1750, -560, 620)), Vector((11, 2.0, -4.5))
    eye0 = start + Vector((-9, 3, 4))
    battlefield(eye0, smoke=True, lamps=24000, lamp_size=2.6, strength=5, haze=(4500, 13000))
    flyers = [(0, 0, 0), (30, 17, -9), (52, -13, -17), (80, 24, -25), (108, -3, -33), (64, 46, -12)]
    for i, off in enumerate(flyers):
        s, c = S.Soldier("j%d" % i), canopy()
        for f in range(1, frames + 1, 6):
            t = (f - 1) / FPS
            p = start + Vector(off) + v * t + Vector((0, 0, math.sin(t * .9 + i) * .25))
            bank = 7 * math.sin(t * .55 + i * 1.3)
            yaw = 10 + 4 * math.sin(t * .4 + i)
            s.pose(f, **S.hang(t + i * 1.3))
            put(s, p, (bank, 0, yaw), f, pivot=(-.05, 0, 1.45))
            c.location = p + Vector((-.08, 0, .08))
            c.rotation_euler = (math.radians(bank), 0, math.radians(yaw))
            c.keyframe_insert("location", frame=f)
            c.keyframe_insert("rotation_euler", frame=f)
    cam = camera(21)
    def path(t, u):
        p = start + v * t
        eye = p + lerp((-11.5, 4.5, 6.8), (-14.0, 5.5, 5.6), smoothstep(u)) + shake(t, .05)
        return eye, p + lerp((7, -.5, -.6), (11, -2.2, -1.2), smoothstep(u))
    animate_camera(cam, frames, path)
    rig = empty("rig")
    for f in (1, frames):
        key(rig, "location", f, start + v * (f - 1) / FPS, "LINEAR")
    light("AREA", (6, 5, -9), (1, .42, .14), 380, 6, parent=rig, target=(0, 0, 2))
    light("AREA", (-9, 4, 13), (.50, .68, 1), 1500, 6, parent=rig, target=(0, 0, 3))
    W.tracers((-300, 500, 5), (.5, .25, .75), 30, 11, frames)
    W.tracers((1150, -650, 5), (-.35, .30, .80), 25, 12, frames)
    for x, y, s, f in EXPLOSIONS:
        W.explosion(x, y, s, f, eye0)
    return 0.5


def main():
    name, preset, out, *rng = sys.argv[sys.argv.index("--") + 1:]
    frames, build = dict(SHOTS)[name], globals()[name]
    scene = reset(frames)
    exposure = build(frames) or 0.0
    render.setup(preset, exposure)
    render.glare()
    first, last, step = (list(map(int, rng)) + [1, frames, 1][len(rng):])[:3]
    scene.frame_start, scene.frame_end, scene.frame_step = first, last, step
    scene.render.use_overwrite = False   # finished frames are kept, so a stopped render resumes
    scene.render.use_placeholder = False
    scene.render.filepath = str(Path(out).resolve() / name) + "/"
    bpy.ops.render.render(animation=True)


main()
