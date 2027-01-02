"""Uniform of the commando: jacket and trousers from a short cloth simulation, then the sewn details on top."""
import math

import bpy
import bmesh
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from .core import link, principled
from .soldier_body import camo_cloth, fused, limb, rings
from .soldier_look import cloth
from .soldier_rig import BONES

_SHOULDER, _ELBOW, _WRIST = (Vector(BONES[b][i]) for b, i in (("upperarm_l", 1), ("forearm_l", 1), ("forearm_l", 2)))
_UPPER, _LOWER = _ELBOW - _SHOULDER, _WRIST - _ELBOW
WAIST = 1.040                                              # middle of the belt, which the jacket is tucked into


def _mirrored(c):
    return Vector((c.x, abs(c.y), c.z)), (1 if c.y > 0 else -1)


def _along_forearm(c):
    """0 at the elbow, 1 at the wrist, and the distance from the arm."""
    q = _mirrored(c)[0] - _ELBOW
    t = q.dot(_LOWER) / _LOWER.length_squared
    return t, (q - _LOWER * t).length


def _on_sleeve(c):
    q = _mirrored(c)[0]
    return q.y > .19 and (q - _SHOULDER).dot(Vector((0, .69, .72))) > -.10


# --- patterns ---------------------------------------------------------------

def _collider(wearer):
    """The body from MPFB plus boots, for the cloth to fall on."""
    bm = bmesh.new()
    bm.from_mesh(wearer.data)
    for k in (1, -1):
        limb(bm, (-.014, .150 * k, .262), (-.014, .150 * k, .100), .066, .060)
    ob = fused("wearer", bm, .012, .5, 2)
    ob.modifiers.new("collision", "COLLISION")
    ob.collision.thickness_outer = .003
    return ob


def _jacket(wearer):
    """Cut to the wearer: the body itself, smoothed and let out, with straight sleeves and a filled-in waist."""
    bm = bmesh.new()
    bm.from_mesh(wearer.data)
    for _ in range(10):
        bmesh.ops.smooth_vert(bm, verts=bm.verts, factor=.5, use_axis_x=True, use_axis_y=True, use_axis_z=True)
    bm.normal_update()
    for v, n in [(v, v.normal.copy()) for v in bm.verts]:
        v.co += n * .006
    rings(bm, [(.960, .010, .112, .160), (WAIST, .016, .108, .152), (1.12, .012, .108, .146), (1.20, .006, .116, .162),
               (1.28, .004, .124, .176), (1.36, .002, .122, .170), (1.42, -.006, .108, .150)])
    for k in (1, -1):
        def p(v):
            return (v.x, v.y * k, v.z)
        limb(bm, p(_SHOULDER + _UPPER * .15), p(_SHOULDER + _UPPER * .60), .066, .063)
        limb(bm, p(_SHOULDER + _UPPER * .60), p(_ELBOW), .063, .055)
        limb(bm, p(_ELBOW), p(_ELBOW + _LOWER * .30), .056, .056)
        limb(bm, p(_ELBOW + _LOWER * .30), p(_ELBOW + _LOWER * .80), .056, .043)
        limb(bm, p(_ELBOW + _LOWER * .80), p(_WRIST + _LOWER * .1), .043, .034)
    ob = fused("jacket", bm, .0092, .5, 4)
    _open(ob, [((0, 0, WAIST - .030), (0, 0, -1)), ((0, 0, 1.488), (0, 0, 1)),
               (_WRIST, _LOWER), ((_WRIST.x, -_WRIST.y, _WRIST.z), (_LOWER.x, -_LOWER.y, _LOWER.z))])
    return ob


def _trousers():
    bm = bmesh.new()
    rings(bm, [(.850, 0, .112, .150), (.930, .002, .124, .170), (1.00, .010, .116, .162), (WAIST, .016, .112, .156),
               (1.10, .016, .112, .156)])
    for k in (1, -1):
        def p(x, y, z):
            return (x, y * k, z)
        limb(bm, p(0, .096, .890), p(.015, .130, .500), .104, .087)
        limb(bm, p(.015, .130, .500), p(-.006, .147, .375), .087, .084)
        limb(bm, p(-.006, .147, .375), p(-.013, .150, .292), .084, .060)   # bloused into the boot
    ob = fused("trousers", bm, .0092, .5, 3)
    _open(ob, [((0, 0, WAIST + .020), (0, 0, 1)), ((0, 0, .270), (0, 0, -1))])
    return ob


def _open(ob, planes):
    """Cut the closed pattern with straight edges. Each plane removes the side its normal points to."""
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    for co, no in planes:
        co, no = Vector(co), Vector(no).normalized()
        level = abs(no.z) > .95                            # hands hang lower than the waist, so the arms are left alone
        near = [f for f in bm.faces if (abs(f.calc_center_median().y) < .32 if level else (f.calc_center_median() - co).length < .30)]
        geom = list({*near, *(e for f in near for e in f.edges), *(v for f in near for v in f.verts)})
        bmesh.ops.bisect_plane(bm, geom=geom, dist=.0015, plane_co=co, plane_no=no, clear_outer=True)
    bm.to_mesh(ob.data)
    bm.free()


# --- simulation -------------------------------------------------------------

def _longer(ob, c):
    """Where a point of the cloth would lie if the garment were cut longer. The spare length becomes folds."""
    c = c.copy()
    if ob.name.startswith("trousers"):
        c.z -= max(0, .93 - c.z) * .24
    elif _on_sleeve(c):
        q, side = _mirrored(c)
        a = min(max((q - _SHOULDER).dot(_UPPER) / _UPPER.length_squared, 0), 1)
        b = min(max((q - _ELBOW).dot(_LOWER) / _LOWER.length_squared, 0), 1)
        o = _UPPER * a * .10 + _LOWER * b * .08
        c += Vector((o.x, o.y * side, o.z))
    elif c.z < 1.30:
        c.z -= (1.30 - c.z) * .07
    return c


def _held(ob, c):
    if ob.name.startswith("trousers"):
        return c.z > 1.00 or c.z < .292
    return c.z > 1.465 or (c.z < WAIST + .012 and abs(c.y) < .30) or (_on_sleeve(c) and _along_forearm(c)[0] > .80)


def _drape(garments, frames=32):
    for ob in garments:
        held = ob.vertex_groups.new(name="held")
        held.add([v.index for v in ob.data.vertices if _held(ob, v.co)], 1, "REPLACE")
        ob.shape_key_add(name="Basis")
        cut = ob.shape_key_add(name="cut")
        cut.value = 0
        for v in ob.data.vertices:
            cut.data[v.index].co = _longer(ob, v.co)
        mod = ob.modifiers.new("cloth", "CLOTH")
        s = mod.settings
        s.quality, s.mass, s.air_damping = 5, .25, 3
        s.tension_stiffness = s.compression_stiffness = 22
        s.shear_stiffness, s.bending_stiffness = 9, 2.5
        s.shrink_min = -.045
        s.effector_weights.gravity = .45
        s.vertex_group_mass, s.rest_shape_key = "held", cut
        mod.collision_settings.collision_quality = 2
        mod.collision_settings.distance_min = .003
        mod.point_cache.frame_start, mod.point_cache.frame_end = 1, frames
    scene = bpy.context.scene
    now, last = scene.frame_current, scene.frame_end
    scene.frame_end = max(last, frames)
    for f in range(1, frames + 1):
        scene.frame_set(f)
    graph = bpy.context.evaluated_depsgraph_get()
    done = []
    for ob in garments:
        me = bpy.data.meshes.new_from_object(ob.evaluated_get(graph))
        done.append(link(bpy.data.objects.new(ob.name, me)))
        bpy.data.objects.remove(ob)
        me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    scene.frame_end = last
    scene.frame_set(now)
    return done


# --- sewing -----------------------------------------------------------------

class _Tailor:
    """Puts panels, tabs and pads on a garment."""

    def __init__(self, ob):
        bm = bmesh.new()
        bm.from_mesh(ob.data)
        self.tree, self.ob, self.parts = BVHTree.FromBMesh(bm), ob, [ob]
        bm.free()

    def _add(self, name, bm, mat):
        me = bpy.data.meshes.new(name)
        bm.to_mesh(me)
        bm.free()
        me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
        me.set_sharp_from_angle(angle=.9)
        me.materials.append(mat)
        self.parts.append(link(bpy.data.objects.new(name, me)))

    def frame(self, at, out, up):
        out = Vector(out).normalized()
        up = Vector(up)
        up = (up - out * up.dot(out)).normalized()
        return Vector(at), out, up, up.cross(out)

    def panel(self, shapes, at, out, up, mat, lift=.004, puff=0.0, stiff=.5, skirt=True, res=.008, bed=None):
        """Flat shapes, in metres to the right and up, laid on the cloth. puff bulges the middle. stiff irons the
        folds underneath: 1 for a badge. Returns the ironed surface, which a later panel can take as its bed."""
        at, out, up, right = self.frame(at, out, up)
        bm = bmesh.new()
        for shape in shapes:
            bm.faces.new([bm.verts.new((x, y, 0)) for x, y in shape])
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bmesh.ops.triangulate(bm, faces=bm.faces)
        for _ in range(7):
            long = [e for e in bm.edges if e.calc_length() > res]
            if not long:
                break
            bmesh.ops.subdivide_edges(bm, edges=long, cuts=1)
            bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 3])
        bm.verts.ensure_lookup_table()
        uv = np.array([v.co[:2] for v in bm.verts])
        depth = np.array([self._depth(at + right * x + up * y, out) for x, y in uv])
        ok = ~np.isnan(depth)
        u, v = uv.T
        terms = np.stack([np.ones_like(u), u, v, u * u, v * v, u * v], 1)
        if bed is None:
            bed = np.linalg.lstsq(terms[ok], depth[ok], rcond=None)[0]
            bed[0] += np.quantile(depth[ok] - terms[ok] @ bed, .92)
        flat = terms @ bed
        depth = np.where(ok, depth, flat) * (1 - stiff) + flat * stiff
        edge = [v for v in bm.verts if v.is_boundary]
        rim = np.array([v.co[:2] for v in edge])
        far = np.sqrt(((uv[:, None] - rim[None]) ** 2).sum(2)).min(1)
        height = depth + lift + puff * (1 - np.exp(-(far / .018) ** 2))
        rim_edges = [e for e in bm.edges if e.is_boundary]
        for v, (x, y), h in zip(bm.verts, uv, height):
            v.co = at + right * x + up * y + out * h
        if skirt:
            new = [x for x in bmesh.ops.extrude_edge_only(bm, edges=rim_edges)["geom"] if isinstance(x, bmesh.types.BMVert)]
            for v in new:
                v.co -= out * (lift + .005)
        self._add("panel", bm, mat)
        return bed

    def _depth(self, p, out):
        hit = self.tree.ray_cast(p + out * .15, -out, .40)
        return float("nan") if hit[0] is None else .15 - hit[3]

    def pad(self, planes, lift, mat, iron=0):
        """Copy of the cloth between planes, raised. iron: rounds of smoothing, for stiff pads. Each plane keeps the side its normal points to."""
        bm = bmesh.new()
        bm.from_mesh(self.ob.data)
        for co, no in planes:
            bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], dist=.0008, plane_co=co, plane_no=no,
                                   clear_inner=True)
        for _ in range(iron):
            bmesh.ops.smooth_vert(bm, verts=[v for v in bm.verts if not v.is_boundary], factor=.5,
                                  use_axis_x=True, use_axis_y=True, use_axis_z=True)
        bm.normal_update()
        for v, n in [(v, v.normal.copy()) for v in bm.verts]:
            v.co += n * lift
        edges = [e for e in bm.edges if e.is_boundary]
        inner = [x for x in bmesh.ops.extrude_edge_only(bm, edges=edges)["geom"] if isinstance(x, bmesh.types.BMVert)]
        for v in inner:
            near = self.tree.find_nearest(v.co)
            v.co = near[0] - near[1] * .002
        self._add("pad", bm, mat)

    def band(self, a, b, ra, rb, mat, thick=.0035, ring=40, close=0.0):
        """Turned tube around a limb: cuff. close: how far the end reaches inward, to meet what comes out of it."""
        a, b = Vector(a), Vector(b)
        q = (b - a).to_track_quat("Z", "X")
        length = (b - a).length
        prof = [(.002, ra - .006), (0, ra), (.002, ra + thick), (length - .002, rb + thick), (length, rb), (length - .004, rb - .006 - close)]
        bm = bmesh.new()
        rows = [[bm.verts.new(a + q @ Vector((r * math.cos(k * math.tau / ring), r * math.sin(k * math.tau / ring), z)))
                 for k in range(ring)] for z, r in prof]
        for r0, r1 in zip(rows, rows[1:]):
            for k in range(ring):
                bm.faces.new((r0[k], r0[(k + 1) % ring], r1[(k + 1) % ring], r1[k]))
        self._add("band", bm, mat)


def _rect(w, h, x=0.0, y=0.0, cut=0.0):
    """Centred rectangle, lower corners cut off."""
    w, h = w / 2, h / 2
    if not cut:
        return [(x - w, y - h), (x + w, y - h), (x + w, y + h), (x - w, y + h)]
    return [(x - w, y - h + cut), (x - w + cut, y - h), (x + w - cut, y - h), (x + w, y - h + cut), (x + w, y + h), (x - w, y + h)]


def _disc(r, x=0.0, y=0.0, n=14):
    return [(x + r * math.cos(k * math.tau / n), y + r * math.sin(k * math.tau / n)) for k in range(n)]


def _turned(shape, deg, x=0.0, y=0.0):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return [(x + c * u - s * v, y + s * u + c * v) for u, v in shape]


def _shield_patch(t, paint):
    """Right upper arm: red edge, yellow line, dark green field, star, band, crossed swords and two sheaves."""
    at = _SHOULDER + _UPPER * .43
    place = dict(at=(0, -at.y, at.z), out=(.30, -.66, .69), up=(0, .724, .690), stiff=1)
    outline = [(0, .046), (.035, .035), (.032, .002), (.033, -.026), (.017, -.043), (-.017, -.043), (-.033, -.026), (-.032, .002), (-.035, .035)]

    def inset(k):
        return [(x * k, y * k) for x, y in outline]
    place["bed"] = t.panel([outline], mat=paint["red"], lift=.0016, **place)
    t.panel([inset(.90)], mat=paint["yellow"], lift=.0023, **place)
    t.panel([inset(.83)], mat=paint["field"], lift=.0030, **place)
    star = [((.0052 if k % 2 == 0 else .0021) * math.sin(k * math.pi / 5), .0265 + (.0052 if k % 2 == 0 else .0021) * math.cos(k * math.pi / 5))
            for k in range(10)]
    band = [(.0265 * s, y - .004 * s * s) for s, y in ((-1, .0155), (-.5, .0155), (0, .0155), (.5, .0155), (1, .0155),
                                                      (1, .0185), (.5, .0185), (0, .0185), (-.5, .0185), (-1, .0185))]
    shapes = [star, band, _rect(.011, .0016, -.0075, .0095), _rect(.011, .0016, .0075, .0095)]
    for side in (1, -1):
        shapes += [_turned(_rect(.0026, .036), 42 * side, 0, -.011), _turned(_rect(.0090, .0020, 0, -.0115), 42 * side, 0, -.011)]
        for k in range(6):
            a = math.radians(-82 + 23 * k)
            shapes.append(_turned([(u * .0026, v * .0056) for u, v in _disc(1, n=8)], math.degrees(a) * side + 22 * side,
                                  .0225 * math.cos(a) * side, -.012 + .0215 * math.sin(a)))
    for shape in shapes:   # each on its own, as they overlap
        t.panel([shape], mat=paint["yellow"], lift=.0036, skirt=False, **place)


def _collar(t, mat, paint):
    """Turned-down collar, open at the throat, with a red tab on each point."""
    def surface(a, v, lift=0.0):
        """a: angle from the front. v: 0 inside the neck, .4 on the fold, 1 at the outer edge."""
        front = max(0, 1 - abs(a) / 1.25) ** 1.3
        fall = .038 + .046 * front
        if v < .4:
            k = v / .4
            r, z = .004 + .004 * k, 1.478 + .040 * k
        else:
            k = (v - .4) / .6
            r, z = .008 + lift + .012 * math.sin(min(1, k * 2.5) * math.pi / 2) + (.018 + .030 * front) * k, 1.518 - fall * k * k ** .2 + .004 * math.sin(k * math.pi) + lift * .6
        z += -.010 * math.cos(a) - .006
        return Vector(((.064 + r) * math.cos(a) - .004, (.068 + r) * math.sin(a), z))

    def sheet(a0, a1, v0, v1, n, m, lift, material, skew=0.0):
        bm = bmesh.new()
        rows = [[bm.verts.new(surface(a0 + (a1 - a0) * i / n + skew * (j / m), v0 + (v1 - v0) * j / m, lift)) for j in range(m + 1)]
                for i in range(n + 1)]
        for r0, r1 in zip(rows, rows[1:]):
            for j in range(m):
                bm.faces.new((r0[j], r1[j], r1[j + 1], r0[j + 1]))
        t._add("collar", bm, material)
    sheet(.012, math.tau - .012, 0, 1, 72, 14, 0, mat)
    sheet(.012, math.tau - .012, .45, .985, 72, 8, -.003, mat)
    for s in (1, -1):
        sheet(.20 * s, .52 * s, .50, .95, 8, 8, .0026, paint["red"])
        sheet(.345 * s, .375 * s, .53, .92, 2, 8, .0042, paint["yellow"])


def uniform(jump, wearer):
    """Returns the separate parts. wearer: body under the cloth, used up here. jump: sleeve pressed down under the altimeter strap."""
    mat, black = camo_cloth(), bpy.data.materials.get("black_cloth") or cloth("black_cloth", (.013, .013, .014), .88)
    paint = {"red": principled("tab_red", (.62, .022, .016), .75), "yellow": principled("tab_yellow", (.85, .58, .045), .7),
             "field": principled("patch_green", (.010, .050, .040), .8)}
    jacket = _jacket(wearer)
    body = _collider(wearer)
    bpy.data.objects.remove(wearer)
    jacket, trousers = _drape([jacket, _trousers()])
    bpy.data.objects.remove(body)
    for v in jacket.data.vertices:
        if _on_sleeve(v.co):
            t, r = _along_forearm(v.co)
            most = .0440 + .016 * min(1, abs(t - .76) / .22) ** 2 if jump else .060
            if t > .45 and r > most:
                q, side = _mirrored(v.co)
                axis = _ELBOW + _LOWER * t
                q = axis + (q - axis) * (most / r)
                v.co = (q.x, q.y * side, q.z)
    for ob in (jacket, trousers):
        ob.data.materials.append(mat)

    j = _Tailor(jacket)
    j.panel([_rect(.036, .400)], (0, 0, 1.262), (1, 0, 0), (0, 0, 1), mat, lift=.0035, stiff=.6, res=.012)         # button placket
    for z in (1.12, 1.20, 1.28, 1.36, 1.43):
        j.panel([_disc(.0055)], (0, 0, z), (1, 0, 0), (0, 0, 1), black, lift=.0055, stiff=1)
    for k in (1, -1):
        cuff = Vector((1, k, 1))
        a, b = _ELBOW + _LOWER * .84, _WRIST + _LOWER * .02
        j.band(a * cuff, b * cuff, .0400, .0345, mat, close=.016)
        j.band((_WRIST - _LOWER * .01) * cuff, (_WRIST + _LOWER * .045) * cuff, .0275, .0275, black, thick=.002, close=.010)    # glove cuff
        e = _ELBOW * cuff
        back, along = Vector((-.80, .55 * k, .05)), _LOWER * cuff
        pad = [(-.026, -.048), (.026, -.048), (.037, -.026), (.037, .026), (.026, .048), (-.026, .048), (-.037, .026), (-.037, -.026)]
        j.panel([pad], e, back, along, black, lift=.005, puff=.007, stiff=.9)                                    # elbow pad
    _shield_patch(j, paint)
    _collar(j, mat, paint)

    t = _Tailor(trousers)
    t.pad([((0, 0, WAIST - .023), (0, 0, 1)), ((0, 0, WAIST + .023), (0, 0, -1))], .0065, black, iron=10)        # belt
    plate = dict(at=(0, 0, WAIST), out=(1, 0, 0), up=(0, 0, 1), stiff=1)
    steel = principled("buckle", (.52, .44, .26), .32, metal=1)
    plate["bed"] = t.panel([_rect(.066, .050)], mat=steel, lift=.0100, puff=.0015, **plate)
    star = [((.015 if i % 2 == 0 else .006) * math.sin(i * math.pi / 5), (.015 if i % 2 == 0 else .006) * math.cos(i * math.pi / 5)) for i in range(10)]
    t.panel([star], mat=principled("buckle_star", (.16, .11, .04), .4, metal=1), lift=.0135, **plate)
    for k in (1, -1):
        side = dict(at=(.005, .125 * k, .640), out=(.12, k, 0), up=(0, 0, 1))
        t.panel([_rect(.155, .175, cut=.014)], mat=mat, lift=.005, puff=.014, **side)           # cargo pocket
        t.panel([_rect(.163, .055, 0, .070, cut=.012)], mat=mat, lift=.018, puff=.004, **side)
        for x in (-.052, .052):
            t.panel([_disc(.0060, x, .052)], mat=black, lift=.0215, stiff=1, **side)
        t.panel([_rect(.130, .190)], (.06, .130 * k, .500), (1, .15 * k, 0), (0, 0, 1), mat, lift=.0025, stiff=.15)   # knee patch
        t.panel([_rect(.011, .145)], (-.002, .140 * k, .455), (0, k, 0), (0, 0, 1), mat, lift=.0022, stiff=0, res=.006)   # outer seam
        if jump:   # leg loop of the parachute harness
            slope = Vector((.10, .34 * k, .93)).normalized()
            top = Vector((0, .100 * k, .775))
            t.pad([(top - slope * .021, slope), (top + slope * .021, -slope), ((0, .004 * k, 0), (0, k, 0))], .0040,
                  bpy.data.materials.get("harness") or cloth("harness", (.085, .090, .075), .9))
    return j.parts + t.parts
