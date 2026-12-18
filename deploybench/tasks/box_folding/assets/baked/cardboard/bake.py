"""Bake the master images of single-wall corrugated kraft board with Blender (build-time tool, not imported).

    blender --background --factory-startup --python deploybench/tasks/box_folding/assets/baked/cardboard/bake.py -- OUT_DIR

Writes three PNG files that are committed next to this script and read by ``assets/folding_box.py``:

* ``liner_inside.png``, ``liner_outside.png``: 2048 x 2048, a 0.5 m square of board seen straight on (4096 px/m).
  Kraft liner over its fluting: fibre mottling in the colour, and the washboard of the flutes plus the paper's
  tooth as real relief, lit by one soft, slanted lamp, so the shading of that relief is in the image.
* ``edge.png``: 2048 x 32, a 0.256 m length of cut edge (8000 px/m) seen along the sheet: two liners and the sine
  of the fluting between them, modelled as geometry (flute pitch 3.2 mm, board 2.5 mm, which fills the middle 20
  rows; the rows above and below are background).

Nothing here is measured on a real board except the colour, which follows a person-free crop of a photo of a kraft
mailer blank (mean about 0.77, 0.66, 0.45 in sRGB under that photo's light; low evidence). No brand, text or print.
The package never runs Blender: ``tasks.common.assets.build_assets`` only reads the committed images. Blender 4.0, Cycles, CPU.
"""

import math
import sys

import bpy

OUT = sys.argv[sys.argv.index("--") + 1] if "--" in sys.argv else "."
SHEET = 0.5  # m, side of the liner images
PITCH = 0.0032  # m, flute pitch (E/B flute range)
BOARD = 0.0025  # m, board thickness
EDGE_LEN = 0.256  # m, 80 flutes


def reset(width: int, height: int, samples: int) -> bpy.types.Scene:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = False
    scene.cycles.seed = 7
    scene.render.resolution_x, scene.render.resolution_y = width, height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.view_settings.view_transform = "Standard"  # no film curve: the image is used as a colour map
    scene.view_settings.look = "None"
    world = bpy.data.worlds.new("w")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (1, 1, 1, 1)
    world.node_tree.nodes["Background"].inputs[1].default_value = 0.55  # even ambient light
    scene.world = world
    return scene


def camera(scene, location, rotation, ortho_scale: float) -> None:
    cam = bpy.data.cameras.new("cam")
    cam.type = "ORTHO"
    cam.ortho_scale = ortho_scale
    obj = bpy.data.objects.new("cam", cam)
    obj.location, obj.rotation_euler = location, rotation
    scene.collection.objects.link(obj)
    scene.camera = obj


def lamp(scene, rotation, strength: float, angle_deg: float = 25.0) -> None:
    sun = bpy.data.lights.new("sun", "SUN")
    sun.energy = strength
    sun.angle = math.radians(angle_deg)
    obj = bpy.data.objects.new("sun", sun)
    obj.rotation_euler = rotation
    scene.collection.objects.link(obj)


def kraft(name: str, base, seed: float, washboard: float) -> bpy.types.Material:
    """Kraft liner: two tones mixed by stretched fibre noise and a slow mottle; bump from the flutes and the tooth."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Roughness"].default_value = 0.85
    bsdf.inputs["Specular IOR Level"].default_value = 0.15
    coord = nt.nodes.new("ShaderNodeTexCoord")

    def mapping(scale, offset=(0, 0, 0)):
        node = nt.nodes.new("ShaderNodeMapping")
        node.inputs["Scale"].default_value = scale
        node.inputs["Location"].default_value = (seed + offset[0], seed * 0.7 + offset[1], offset[2])
        nt.links.new(coord.outputs["Object"], node.inputs["Vector"])
        return node

    def noise(scale, detail, vec):
        node = nt.nodes.new("ShaderNodeTexNoise")
        node.inputs["Scale"].default_value = scale
        node.inputs["Detail"].default_value = detail
        node.inputs["Roughness"].default_value = 0.6
        nt.links.new(vec.outputs["Vector"], node.inputs["Vector"])
        return node

    fibre = noise(900.0, 3.0, mapping((1.0, 0.07, 1.0)))  # long thin fibres along x
    mottle = noise(14.0, 4.0, mapping((1.0, 1.0, 1.0), (3.1, 1.7, 0)))
    speck = noise(2600.0, 1.0, mapping((1.0, 1.0, 1.0), (9.0, 4.0, 0)))

    def ramp(src, lo, hi, a, b):
        node = nt.nodes.new("ShaderNodeValToRGB")
        node.color_ramp.elements[0].position, node.color_ramp.elements[1].position = lo, hi
        node.color_ramp.elements[0].color, node.color_ramp.elements[1].color = (*a, 1), (*b, 1)
        nt.links.new(src.outputs["Fac"], node.inputs["Fac"])
        return node

    dark = tuple(c * 0.86 for c in base)
    light = tuple(min(1.0, c * 1.08) for c in base)
    tone = ramp(mottle, 0.34, 0.66, dark, light)
    fib = ramp(fibre, 0.35, 0.70, (0.93, 0.93, 0.93), (1.04, 1.04, 1.04))
    mul = nt.nodes.new("ShaderNodeMixRGB")
    mul.blend_type = "MULTIPLY"
    mul.inputs["Fac"].default_value = 1.0
    nt.links.new(tone.outputs["Color"], mul.inputs["Color1"])
    nt.links.new(fib.outputs["Color"], mul.inputs["Color2"])
    flecks = ramp(speck, 0.70, 0.78, (1, 1, 1), (0.78, 0.72, 0.66))  # a few dark fibre bundles
    mul2 = nt.nodes.new("ShaderNodeMixRGB")
    mul2.blend_type = "MULTIPLY"
    mul2.inputs["Fac"].default_value = 0.6
    nt.links.new(mul.outputs["Color"], mul2.inputs["Color1"])
    nt.links.new(flecks.outputs["Color"], mul2.inputs["Color2"])
    nt.links.new(mul2.outputs["Color"], bsdf.inputs["Base Color"])

    wave = nt.nodes.new("ShaderNodeTexWave")  # the flutes show through the liner as a washboard
    wave.wave_type = "BANDS"
    wave.bands_direction = "Y"
    wave.wave_profile = "SIN"
    wave.inputs["Scale"].default_value = 1.0 / PITCH / (2 * math.pi) * 2 * math.pi
    wave.inputs["Distortion"].default_value = 0.0
    nt.links.new(mapping((1.0, 1.0, 1.0)).outputs["Vector"], wave.inputs["Vector"])
    bump1 = nt.nodes.new("ShaderNodeBump")
    bump1.inputs["Strength"].default_value = washboard
    bump1.inputs["Distance"].default_value = 0.00012
    nt.links.new(wave.outputs["Fac"], bump1.inputs["Height"])
    bump2 = nt.nodes.new("ShaderNodeBump")  # paper tooth
    bump2.inputs["Strength"].default_value = 0.35
    bump2.inputs["Distance"].default_value = 0.00006
    nt.links.new(fibre.outputs["Fac"], bump2.inputs["Height"])
    nt.links.new(bump1.outputs["Normal"], bump2.inputs["Normal"])
    nt.links.new(bump2.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def bake_liner(path: str, base, seed: float, washboard: float) -> None:
    scene = reset(2048, 2048, 48)
    bpy.ops.mesh.primitive_plane_add(size=SHEET)
    bpy.context.object.data.materials.append(kraft("kraft", base, seed, washboard))
    camera(scene, (0, 0, 1), (0, 0, 0), SHEET)
    lamp(scene, (math.radians(52), 0, math.radians(35)), 2.6)  # slanted across the flutes: the washboard reads
    scene.render.filepath = path
    bpy.ops.render.render(write_still=True)


def bake_edge(path: str, base) -> None:
    scene = reset(2048, 32, 96)
    liner = bpy.data.materials.new("liner")
    liner.use_nodes = True
    liner.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (*base, 1)
    liner.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.9
    medium = bpy.data.materials.new("medium")
    medium.use_nodes = True
    medium.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (*[c * 0.86 for c in base], 1)
    medium.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.9
    paper = 0.00028  # m, liner and medium thickness
    depth = 0.02  # m, how far the board goes back from the cut
    for z in (BOARD / 2 - paper / 2, -BOARD / 2 + paper / 2):
        bpy.ops.mesh.primitive_cube_add(size=1, location=(0, depth / 2, z), scale=(EDGE_LEN * 1.1, depth, paper))
        bpy.context.object.data.materials.append(liner)
    amp = BOARD / 2 - paper * 1.5
    n = int(EDGE_LEN * 1.1 / PITCH * 24)
    verts, faces = [], []
    for i in range(n + 1):  # the medium: a sine ribbon, given thickness, running back from the cut
        x = -EDGE_LEN * 0.55 + EDGE_LEN * 1.1 * i / n
        z = amp * math.sin(2 * math.pi * x / PITCH)
        verts += [(x, 0.0, z), (x, depth, z)]
        if i:
            a = 2 * (i - 1)
            faces.append((a, a + 2, a + 3, a + 1))
    mesh = bpy.data.meshes.new("medium")
    mesh.from_pydata(verts, [], faces)
    obj = bpy.data.objects.new("medium", mesh)
    scene.collection.objects.link(obj)
    solid = obj.modifiers.new("t", "SOLIDIFY")
    solid.thickness = paper
    solid.offset = 0.0
    obj.data.materials.append(medium)
    back = bpy.data.materials.new("back")  # the far end of the flute tunnels: shadow
    back.use_nodes = True
    back.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.05, 0.03, 0.015, 1)
    bpy.ops.mesh.primitive_plane_add(size=1, location=(0, depth, 0), rotation=(math.radians(90), 0, 0))
    bpy.context.object.scale = (EDGE_LEN * 1.2, 0.01, 1)
    bpy.context.object.data.materials.append(back)
    camera(scene, (0, -1, 0), (math.radians(90), 0, 0), EDGE_LEN)
    scene.render.resolution_x, scene.render.resolution_y = 2048, 32
    lamp(scene, (math.radians(60), 0, math.radians(-20)), 3.0)
    scene.world.node_tree.nodes["Background"].inputs[1].default_value = 0.35  # the hollows of the flutes stay dark
    scene.render.filepath = path
    bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    bake_liner(f"{OUT}/liner_inside.png", (0.60, 0.42, 0.20), 11.0, 0.55)
    bake_liner(f"{OUT}/liner_outside.png", (0.55, 0.38, 0.185), 47.0, 0.75)
    bake_edge(f"{OUT}/edge.png", (0.56, 0.39, 0.19))
    print("baked the cardboard masters into", OUT)
