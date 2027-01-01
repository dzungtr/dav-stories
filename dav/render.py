"""Render settings per preset, and the glare pass. Runs inside Blender."""
import bpy

PRESETS = {
    # name: width, height, samples, motion-blur steps, volumetric tile, ray tracing
    "draft": (640, 360, 8, 0, "8", False),
    "laptop": (1280, 720, 24, 2, "4", False),
    "final": (1920, 1080, 96, 8, "2", True),
    "final4k": (3840, 2160, 96, 8, "2", True),
}


def setup(preset, exposure=0.0):
    w, h, samples, blur, tile, rays = PRESETS[preset]
    s = bpy.context.scene
    r = s.render
    r.engine = "BLENDER_EEVEE"
    r.resolution_x, r.resolution_y, r.resolution_percentage = w, h, 100
    r.image_settings.file_format = "PNG"
    r.image_settings.color_mode = "RGB"
    r.image_settings.compression = 30
    r.use_motion_blur = blur > 0
    r.motion_blur_shutter = .5
    e = s.eevee
    e.taa_render_samples = samples
    e.motion_blur_steps = max(blur, 1)
    e.use_raytracing = rays
    e.volumetric_tile_size = tile
    e.volumetric_samples = 64
    s.view_settings.view_transform = "AgX"
    s.view_settings.look = "AgX - Medium High Contrast"
    s.view_settings.exposure = exposure
    r.use_persistent_data = True


def glare(strength=.55, size=.55, threshold=1.2):
    """Bloom around fires and lamps."""
    s = bpy.context.scene
    t = bpy.data.node_groups.new("grade", "CompositorNodeTree")
    t.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    layers = t.nodes.new("CompositorNodeRLayers")
    g = t.nodes.new("CompositorNodeGlare")
    g.inputs["Type"].default_value = "Bloom"
    g.inputs["Threshold"].default_value = threshold
    g.inputs["Strength"].default_value = strength
    g.inputs["Size"].default_value = size
    out = t.nodes.new("NodeGroupOutput")
    t.links.new(layers.outputs["Image"], g.inputs["Image"])
    t.links.new(g.outputs["Image"], out.inputs[0])
    s.compositing_node_group = t
    s.render.use_compositing = True
