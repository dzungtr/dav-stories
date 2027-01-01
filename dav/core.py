"""Scene helpers shared by every shot. Runs inside Blender."""
import math
import random
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

ROOT = Path(__file__).resolve().parent.parent
FPS = 24


def reset(frames):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    s.render.fps = FPS
    s.frame_start, s.frame_end = 1, frames
    random.seed(7)
    return s


def link(ob, parent=None):
    bpy.context.scene.collection.objects.link(ob)
    if parent:
        ob.parent = parent
    return ob


def empty(name, loc=(0, 0, 0), parent=None):
    ob = link(bpy.data.objects.new(name, None), parent)
    ob.location = loc
    return ob


def mesh_object(name, verts, faces, mat=None, parent=None, smooth=True):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(v) for v in verts], [], [tuple(f) for f in faces])
    if smooth:
        me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    me.update()
    if mat:
        me.materials.append(mat)
    return link(bpy.data.objects.new(name, me), parent)


def quads_object(name, quads, colors, mat, parent=None):
    """Many independent quads as one mesh. quads: (n,4,3). colors: (n,3), linear and may exceed 1."""
    quads = np.asarray(quads, dtype=np.float32)
    n = len(quads)
    me = bpy.data.meshes.new(name)
    me.vertices.add(n * 4)
    me.vertices.foreach_set("co", quads.reshape(-1))
    me.loops.add(n * 4)
    me.loops.foreach_set("vertex_index", np.arange(n * 4, dtype=np.int32))
    me.polygons.add(n)
    me.polygons.foreach_set("loop_start", np.arange(0, n * 4, 4, dtype=np.int32))
    col = me.color_attributes.new("light", "FLOAT_COLOR", "POINT")
    rgba = np.ones((n, 4, 4), dtype=np.float32)
    rgba[:, :, :3] = np.asarray(colors, dtype=np.float32)[:, None, :]
    col.data.foreach_set("color", rgba.reshape(-1))
    uv = me.uv_layers.new(name="UVMap")
    uv.data.foreach_set("uv", np.tile(np.array([0, 0, 1, 0, 1, 1, 0, 1], dtype=np.float32), n))
    me.update(calc_edges=True)
    me.materials.append(mat)
    return link(bpy.data.objects.new(name, me), parent)


class Nodes:
    """Thin wrapper that keeps node-graph code short."""

    def __init__(self, tree):
        self.t = tree

    def new(self, kind, values=None, **props):
        n = self.t.nodes.new(kind)
        for k, v in props.items():
            setattr(n, k, v)
        for k, v in (values or {}).items():
            if isinstance(v, bpy.types.NodeSocket):
                self.t.links.new(v, n.inputs[k])
            else:
                n.inputs[k].default_value = v
        return n

    def math(self, op, a, b=0.0, c=None, clamp=False):
        values = {0: a, 1: b}
        if c is not None:
            values[2] = c
        return self.new("ShaderNodeMath", values, operation=op, use_clamp=clamp).outputs[0]

    def remap(self, x, lo, hi, out_lo=0.0, out_hi=1.0):
        return self.new("ShaderNodeMapRange", {"Value": x, "From Min": lo, "From Max": hi,
                                              "To Min": out_lo, "To Max": out_hi},
                        interpolation_type="SMOOTHSTEP").outputs[0]

    def noise(self, vec, scale, detail=4.0, rough=0.55, w=None):
        values = {"Scale": scale, "Detail": detail, "Roughness": rough}
        if vec is not None:
            values["Vector"] = vec
        n = self.new("ShaderNodeTexNoise", noise_dimensions="4D" if w is not None else "3D")
        if w is not None:
            values["W"] = w
        for k, v in values.items():
            if isinstance(v, bpy.types.NodeSocket):
                self.t.links.new(v, n.inputs[k])
            else:
                n.inputs[k].default_value = v
        return n.outputs[0]

    def mix(self, fac, a, b):
        n = self.new("ShaderNodeMix", data_type="RGBA")
        for i, v in zip((0, 6, 7), (fac, a, b)):
            if isinstance(v, bpy.types.NodeSocket):
                self.t.links.new(v, n.inputs[i])
            else:
                n.inputs[i].default_value = v
        return n.outputs[2]

    def time(self, per_second):
        """A value that advances with the frame number."""
        n = self.new("ShaderNodeValue")
        n.outputs[0].driver_add("default_value").driver.expression = f"frame*{per_second / FPS:.6f}"
        return n.outputs[0]

    def out(self, shader):
        o = self.new("ShaderNodeOutputMaterial")
        self.t.links.new(shader, o.inputs[0])


def material(name):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    m.node_tree.nodes.clear()
    return m, Nodes(m.node_tree)


def principled(name, color, rough=0.6, metal=0.0, emit=None, strength=0.0):
    m, n = material(name)
    values = {"Base Color": (*color, 1), "Roughness": rough, "Metallic": metal}
    if emit:
        values["Emission Color"] = (*emit, 1)
        values["Emission Strength"] = strength
    n.out(n.new("ShaderNodeBsdfPrincipled", values).outputs[0])
    return m


def emission(name, color, strength):
    m, n = material(name)
    n.out(n.new("ShaderNodeEmission", {"Color": (*color, 1), "Strength": strength}).outputs[0])
    return m


def key(ob, path, frame, value, interp="BEZIER"):
    """Set and keyframe a property, for example key(cam, "location", 1, (0, 0, 0))."""
    setattr(ob, path, value)
    ob.keyframe_insert(path, frame=frame)
    for fc in fcurves(ob):
        if fc.data_path == path:
            for p in fc.keyframe_points:
                if abs(p.co.x - frame) < 0.01:
                    p.interpolation = interp


def fcurves(ob):
    ad = ob.animation_data
    if not ad or not ad.action:
        return []
    out = []
    for layer in ad.action.layers:
        for strip in layer.strips:
            for bag in strip.channelbags:
                if bag.slot == ad.action_slot:
                    out.extend(bag.fcurves)
    return out


def look_at(frm, to, roll=0.0):
    q = (Vector(to) - Vector(frm)).to_track_quat("-Z", "Y")
    return q @ Quaternion((0, 0, 1), roll)


def camera(lens=35, fstop=None, focus=None, near=.5):
    """near: clip start in metres. Keep it large when the ground is kilometres away, or depth precision fails."""
    cd = bpy.data.cameras.new("cam")
    cd.lens, cd.clip_start, cd.clip_end = lens, near, 60000
    if fstop:
        cd.dof.use_dof, cd.dof.aperture_fstop = True, fstop
        cd.dof.focus_object = focus
    cam = link(bpy.data.objects.new("cam", cd))
    cam.rotation_mode = "QUATERNION"
    bpy.context.scene.camera = cam
    return cam


def smoothstep(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def lerp(a, b, t):
    return Vector(a).lerp(Vector(b), t)


def shake(t, amount, seed=0.0):
    """Smooth hand-held noise, t in seconds."""
    def s(k):
        return (math.sin(t * 7.3 + k) * 0.5 + math.sin(t * 12.7 + k * 2.1) * 0.3 + math.sin(t * 23.1 + k * 3.7) * 0.2)
    return Vector((s(seed + 1), s(seed + 2.7), s(seed + 5.1))) * amount


def animate_camera(cam, frames, fn):
    """fn(t, u) -> (eye, target[, roll]); t in seconds, u in 0..1. Keyed on every frame."""
    prev = None
    for f in range(1, frames + 1):
        r = fn((f - 1) / FPS, (f - 1) / max(frames - 1, 1))
        q = look_at(r[0], r[1], r[2] if len(r) > 2 else 0.0)
        if prev and prev.dot(q) < 0:
            q.negate()
        prev = q
        cam.location, cam.rotation_quaternion = r[0], q
        cam.keyframe_insert("location", frame=f)
        cam.keyframe_insert("rotation_quaternion", frame=f)


def light(kind, loc, color, energy, size=0.5, parent=None, target=None, spot=None, shadow=True):
    d = bpy.data.lights.new("light", kind)
    d.color, d.energy = color, energy
    d.use_shadow = shadow
    if kind == "SUN":
        d.angle = size
    elif kind == "AREA":
        d.size = size
    else:
        d.shadow_soft_size = size
    if spot:
        d.spot_size = spot
        d.spot_blend = 0.6
    ob = link(bpy.data.objects.new("light", d), parent)
    ob.location = loc
    if target is not None:
        ob.rotation_mode = "QUATERNION"
        ob.rotation_quaternion = look_at(loc, target)
    return ob


def import_glb(path):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(path))
    return [o for o in bpy.data.objects if o not in before]
