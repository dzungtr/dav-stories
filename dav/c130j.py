"""C-130J from assets/c130j, with its moving parts. Nose +X, left wing +Y, origin on the fuselage axis."""
import math

import bpy
from mathutils import Vector

from .core import FPS, ROOT, emission, empty, import_glb, light, material

GLB = ROOT / "assets/c130j/c130j.glb"
RAMP_OPEN = -25.0  # degrees about +Y, closed to level with the floor
DOOR_OPEN = 75.0


class Hercules:
    def __init__(self, frames, lamps="red", spin=True):
        self.root = empty("c130j")
        self.parts = {}
        for o in import_glb(GLB):
            self.parts[o.name.split(".")[0]] = o
            if o.parent is None:
                o.parent = self.root
        for p in self.parts.values():
            p.rotation_mode = "XYZ"
        if spin:
            for i in range(1, 5):
                p = self.parts[f"prop_{i}"]
                # Slower than the real 1,020 rpm: at 24 fps the real speed reads as standing still or backwards.
                fc = p.driver_add("rotation_euler", 0)
                fc.driver.expression = f"frame*{math.radians(39 + i * .7):.5f}+{i * .4:.2f}"
        bpy.context.view_layer.update()
        self.floor = self._floor_height()
        self._lamps(lamps)

    def _floor_height(self):
        """Top of the cargo floor under the middle of the bay."""
        dg = bpy.context.evaluated_depsgraph_get()
        hit, loc, *_ = bpy.context.scene.ray_cast(dg, Vector((0, .35, 0)), Vector((0, 0, -1)))
        if not hit:
            raise RuntimeError("no cargo floor under the origin")
        return loc.z

    def centre(self, name):
        o = self.parts[name]
        box = [o.matrix_world @ Vector(c) for c in o.bound_box]
        return sum(box, Vector()) / 8

    def _lamps(self, mode):
        red = emission("lamp_red", (1, .045, .02), 9)
        for name, o in self.parts.items():
            if name.startswith("bay_lamp"):
                o.data.materials.clear()
                o.data.materials.append(red)
        if mode:
            for x in (4.5, 1.8, -.9, -3.6):
                for y in (-1.0, 1.0):
                    light("POINT", (x, y, self.floor + 2.25), (1, .055, .025), 26, .18, self.root)

    def open_ramp(self, first=None, last=None):
        for name, deg in (("ramp", RAMP_OPEN), ("aft_door", DOOR_OPEN)):
            o = self.parts[name]
            if first is None:
                o.rotation_euler.y = math.radians(deg)
                continue
            for f, k in ((first, 0), (last, 1)):
                o.rotation_euler.y = math.radians(deg * k)
                o.keyframe_insert("rotation_euler", index=1, frame=f)
        bpy.context.view_layer.update()

    def ramp_edge(self):
        """Lowest aft point of the ramp surface, from its current bounds."""
        o = self.parts["ramp"]
        box = [o.matrix_world @ Vector(c) for c in o.bound_box]
        return min(p.x for p in box)

    def jump_light(self, green_frame=None, green=False):
        """Red until green_frame, then green."""
        for name, color, power in (("jump_light_red", (1, .05, .02), 45), ("jump_light_green", (.05, 1, .28), 190)):
            o = self.parts[name]
            m, n = material(name + "_lamp")
            em = n.new("ShaderNodeEmission", {"Color": (*color, 1), "Strength": 0})
            n.out(em.outputs[0])
            o.data.materials.clear()
            o.data.materials.append(m)
            c = self.centre(name)
            lamp = light("POINT", c + Vector((.35, 0, -.28)), color, 0, .12, self.root)
            is_green = name.endswith("green")
            keys = [(1, is_green == green)] if green_frame is None else [(green_frame - 1, not is_green), (green_frame, is_green)]
            for f, on in keys:
                em.inputs["Strength"].default_value = 14 if on else .05
                em.inputs["Strength"].keyframe_insert("default_value", frame=f)
                lamp.data.energy = power if on else 0
                lamp.data.keyframe_insert("energy", frame=f)

    def nav_lights(self, frames):
        for name, color, e in (("nav_left", (1, .03, .02), 60), ("nav_right", (.03, 1, .2), 60), ("nav_tail", (1, .95, .85), 30)):
            self.parts[name].data.materials.clear()
            self.parts[name].data.materials.append(emission(name, color, 40))
            light("POINT", self.centre(name), color, e, .1, self.root)
        m = emission("beacon", (1, .04, .02), 0)
        self.parts["beacon"].data.materials.clear()
        self.parts["beacon"].data.materials.append(m)
        em = next(n for n in m.node_tree.nodes if n.type == "EMISSION")
        lamp = light("POINT", self.centre("beacon") + Vector((0, 0, .5)), (1, .04, .02), 0, .2, self.root)
        for f in range(1, frames + 30, 28):
            for df, k in ((0, 0), (2, 1), (6, 0)):
                em.inputs["Strength"].default_value = 90 * k
                em.inputs["Strength"].keyframe_insert("default_value", frame=f + df)
                lamp.data.energy = 900 * k
                lamp.data.keyframe_insert("energy", frame=f + df)
