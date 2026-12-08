"""Render the delivered UVs from the two filmed runner positions. Queue this after the atlas bake."""
import argparse
import json
import math
from pathlib import Path
import sys

import bpy
from mathutils import Matrix, Vector


def material(name, uv_layer=None, path=None):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    link = mat.node_tree.links.new
    nodes.clear()
    # A neutral angle-dependent grey makes the unobserved mesh and occluders legible.
    geometry = nodes.new("ShaderNodeNewGeometry")
    facing = nodes.new("ShaderNodeVectorMath")
    facing.operation = "DOT_PRODUCT"
    link(geometry.outputs["Normal"], facing.inputs[0])
    link(geometry.outputs["Incoming"], facing.inputs[1])
    grey = nodes.new("ShaderNodeMapRange")
    grey.inputs["To Min"].default_value = .025
    grey.inputs["To Max"].default_value = .12
    link(facing.outputs["Value"], grey.inputs["Value"])
    color = grey.outputs["Result"]
    if path is not None:
        uv = nodes.new("ShaderNodeUVMap")
        uv.uv_map = uv_layer
        texture = nodes.new("ShaderNodeTexImage")
        texture.image = bpy.data.images.load(str(path.resolve()))
        texture.image.alpha_mode = "STRAIGHT"
        texture.extension = "CLIP"
        link(uv.outputs["UV"], texture.inputs["Vector"])
        mix = nodes.new("ShaderNodeMixRGB")
        link(texture.outputs["Alpha"], mix.inputs[0])
        link(color, mix.inputs[1])
        link(texture.outputs["Color"], mix.inputs[2])
        color = mix.outputs["Color"]
    emission = nodes.new("ShaderNodeEmission")
    link(color, emission.inputs["Color"])
    link(emission.outputs[0], nodes.new("ShaderNodeOutputMaterial").inputs["Surface"])
    return mat


def render(out, atlas, frames):
    manifest = json.loads((atlas / "manifest.json").read_text())
    poses = json.loads((frames / "motion.json").read_text())
    cameras = json.loads((frames / "cameras.json").read_text())
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 1
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.resolution_x = cameras["width"] // 4
    scene.render.resolution_y = cameras["height"] // 4
    scene.render.resolution_percentage = 100
    out.mkdir(exist_ok=True, parents=True)

    neutral = material("Uncovered")
    for obj in scene.objects:
        if obj.type != "MESH":
            continue
        entry = manifest["objects"].get(obj.name)
        mat = material(obj.name, manifest["uvLayer"], atlas / entry["albedo"]) if entry else neutral
        for slot in obj.material_slots:
            slot.link = "OBJECT"
            slot.material = mat

    data = bpy.data.cameras.new("Footage proof")
    data.sensor_fit = "HORIZONTAL"
    data.lens = cameras["K"][0][0] * data.sensor_width / cameras["width"]
    data.clip_start = .005
    cam = bpy.data.objects.new(data.name, data)
    scene.collection.objects.link(cam)
    scene.camera = cam
    spindle = bpy.data.objects["part:spindle-n"]
    wheels = [bpy.data.objects[f"part:runner-n-{i}"] for i in (1, 2)]
    rest = [obj.matrix_basis.copy() for obj in [spindle, *wheels]]
    offset = wheels[1].matrix_world.translation - spindle.matrix_world.translation
    rest_bearing = math.degrees(math.atan2(offset.x, offset.y))
    for pose in poses:
        if pose["frame"] not in (3, 273):
            continue
        angle = math.radians(pose["runner_n2_bearing_deg"] - rest_bearing)
        spindle.matrix_basis = rest[0] @ Matrix.Rotation(angle, 4, "Z")
        for number, obj in enumerate(wheels, 1):
            roll = math.radians(pose["rollDeg"]) if number == pose["runner"] else 0
            obj.matrix_basis = rest[number] @ Matrix.Rotation(roll, 4, "Z")
        rotation = Vector(pose["rvec"])
        cv = Matrix.Rotation(rotation.length, 3, rotation.normalized())
        basis = (Matrix.Diagonal(Vector((1., -1., -1.))) @ cv).transposed().to_4x4()
        basis.translation = -(cv.transposed() @ Vector(pose["tvec"]))
        cam.matrix_world = basis
        scene.render.filepath = str((out / f"atlas-f{pose['frame']:02}.png").resolve())
        bpy.context.view_layer.update()
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("review/projection"))
    parser.add_argument("--atlas", type=Path, default=Path("local/projection/runner-area"))
    parser.add_argument("--frames", type=Path, default=Path("local/projection/2036"))
    options = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    render(options.out, options.atlas, options.frames)
