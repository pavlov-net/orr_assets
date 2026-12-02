"""Renders and checks the Blender Cycles references of scenes, as tools/render_karma.py does
Karma's. Run it with Blender 5.4 or later, whose Cycles has an OpenPBR BSDF and which brings
pxr, OpenImageIO, PyOpenColorIO and numpy:

    blender -b --factory-startup --python-exit-code 1 --python tools/render_blender.py -- \\
        scenes/calibration/sun.usda [more scenes ...]
    blender -b --factory-startup --python-exit-code 1 --python tools/render_blender.py -- \\
        --stale scenes/calibration/*.usda

Scenes and their test data are render_karma.py's, and so are the checks, the replicas and their
seeds: each scene's `karma` settings (`spp`, `replicas`) say how much to render, and a furnace
scene has no reference. `--device` picks Cycles' device: OPTIX (the default), CUDA, HIP, METAL,
ONEAPI or CPU. Each reference goes to the scene's path under `build/blender/`, with `.ref` for
`.usda`: `0.exr`, `1.exr`, ... and `sidecar.json`, laid out and checked as Karma's, and kept in
`<name>.ref.partial/` if it fails. It has no `aovs.exr`, which orr doesn't read. The sidecar's
`render_key` hashes the scene without its test data, every file it reads, the Blender scene the
script builds from it (what it sets on materials, lights and the world), the settings below,
the seeds, the rendering space, and Blender's version and build. `--stale` lists the scenes
whose reference is missing a file, has another key, or was checked against other regions or
criteria, and renders nothing. Every scene must pass tools/lint_scenes.py's checks first.

Blender's USD importer reads the scene's meshes, transforms and camera. Where it reads a scene
otherwise than orr, the script sets what it imported from the scene itself, in a USD import
hook:
- materials: the importer reads only UsdPreviewSurface, so each material whose surface is
  MaterialX's `open_pbr_surface` becomes an OpenPBR BSDF node with the same inputs. An input is
  a value, or an `image` node (`ND_image_color3`) whose texture coordinates are a
  `geompropvalue` UV set or the default one;
- lights: the importer takes a DistantLight's `angle` as half the disc's and scales its
  intensity by 4, where UsdLux makes `angle` the disc's diameter and `intensity` its radiance.
  Each light gets UsdLux's radiance: Cycles emits `energy` as a sun's radiance and `energy / π`
  as a rect or sphere light's, or a point's intensity, each divided by its area where
  `normalize` is on. A SphereLight with `treatAsPoint` emits as the sphere it stands for, `L π
  r²` candela, as orr reads it and render_karma.py renders it;
- the camera sees domes and distant light discs, as orr's sky pixels do, and not sphere or rect
  lights, which orr's camera rays pass through;
- domes: the importer makes the world's background from a DomeLight's texture and orientation;
  the script sets its strength and, for an untextured dome, its color.

The settings make Cycles render what orr's reference mode does, with nothing that biases it: a
fixed number of samples in every pixel and no adaptive sampling, no denoising, no clamping of
bright samples, no glossy filter, caustics traced, no light threshold, path guiding off, a
1-pixel box pixel filter, and 64 bounces of each kind.

Cycles renders in linear Rec.2020, orr's working space, the file's working space. The scenes'
colors are linear Rec.709, which the script converts, and Blender converts textures from the
color space each states. Each replica is linear, scene-referred radiance in nits, in linear
Rec.2020, with Rec.2020 chromaticities and no other header attribute than render_karma.py's
`EXR_ATTRIBUTES`: Blender's own record the time and the file's path. The sidecar records
Blender's version and build hash, and the device's kind, not its name.
"""

import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from pxr import Usd, UsdLux, UsdShade

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lint_scenes import AUTHORED_SPACE, SceneError, lint
from render_karma import (
    BT2087,
    CRITERIA,
    REC2020,
    check,
    dependencies_digest,
    git,
    read_rgb,
    reference_dir,
    replace,
    rewrite_exr,
    scene_digest,
    seeds,
)

RENDERER = "blender"
WORKING_SPACE = "Linear Rec.2020"
RENDERING_SPACE = "lin_rec2020_scene"
DEPTH = 64
OPEN_PBR = "ND_open_pbr_surface_surfaceshader"
IMAGE = "ND_image_color3"
UV = "ND_geompropvalue_vector2"
DEVICES = ("OPTIX", "CUDA", "HIP", "METAL", "ONEAPI", "CPU")
# MaterialX's texture color spaces, as Blender's OCIO config names them.
TEXTURE_SPACES = {
    "srgb_texture": "sRGB",
    "srgb_displayp3": "Display P3",
    "lin_rec709": "Linear Rec.709",
    "lin_rec709_scene": "Linear Rec.709",
    "lin_rec2020": "Linear Rec.2020",
    "lin_rec2020_scene": "Linear Rec.2020",
    "acescg": "ACEScg",
    "lin_ap1_scene": "ACEScg",
    "raw": "Non-Color",
}
FILTERS = {"closest": "Closest", "linear": "Linear", "cubic": "Cubic"}
ADDRESS_MODES = {"clamp": "EXTEND", "periodic": "REPEAT", "mirror": "MIRROR", "constant": "CLIP"}
# The image node's inputs the script maps; any other authored one fails.
IMAGE_INPUTS = {"file", "filtertype", "uaddressmode", "vaddressmode", "texcoord"}

# Cycles' scene settings.
SETTINGS = {
    "use_adaptive_sampling": False,
    "use_denoising": False,
    "time_limit": 0.0,
    "use_animated_seed": False,
    "sample_clamp_direct": 0.0,
    "sample_clamp_indirect": 0.0,
    # Filter Glossy.
    "blur_glossy": 0.0,
    "caustics_reflective": True,
    "caustics_refractive": True,
    "light_sampling_threshold": 0.0,
    "use_guiding": False,
    "pixel_filter_type": "BOX",
    "filter_width": 1.0,
    "max_bounces": DEPTH,
    "diffuse_bounces": DEPTH,
    "glossy_bounces": DEPTH,
    "transmission_bounces": DEPTH,
    "volume_bounces": DEPTH,
    "transparent_max_bounces": DEPTH,
}


def fail(msg):
    raise SystemExit(f"render_blender.py: {msg}")


def working_color(attr):
    """A color attribute's value in the working space. lint_scenes.py has checked that it
    states its color space."""
    space = Usd.ColorSpaceAPI.ComputeColorSpaceName(attr, None)
    if space != AUTHORED_SPACE:
        fail(f"{attr.GetPath()}: a color in {space!r}, where the script reads {AUTHORED_SPACE}")
    return (BT2087 @ np.asarray(attr.Get(), dtype=np.float64)).tolist()


def unvarying(prim):
    for attr in prim.GetAttributes():
        if attr.GetNumTimeSamples():
            fail(f"{attr.GetPath()}: varies in time, which the script reads at one time")


def socket_name(name):
    """The OpenPBR BSDF node's socket for an `open_pbr_surface` input: `specular_ior` is
    `Specular IOR`."""
    return " ".join("IOR" if w == "ior" else w.capitalize() for w in name.split("_"))


def producer(usd_input):
    """The shader whose output an input reads, through node graphs."""
    attrs = usd_input.GetValueProducingAttributes()
    if len(attrs) != 1 or not UsdShade.Output.IsOutput(attrs[0]):
        fail(f"{usd_input.GetAttr().GetPath()}: not connected to one shader output")
    return UsdShade.Shader(attrs[0].GetPrim())


def image_node(tree, shader, images, scene_dir):
    """An Image Texture node for an `image` shader, and what it maps, for the render key."""
    unvarying(shader.GetPrim())
    inputs = {i.GetBaseName(): i for i in shader.GetInputs()}
    extra = set(inputs) - IMAGE_INPUTS
    if extra:
        fail(f"{shader.GetPath()}: inputs {sorted(extra)}, which the script doesn't map")
    file_attr = inputs["file"].GetAttr()
    asset = file_attr.Get()
    space = file_attr.GetColorSpace() or Usd.ColorSpaceAPI.ComputeColorSpaceName(file_attr, None)
    if space not in TEXTURE_SPACES:
        fail(f"{file_attr.GetPath()}: color space {space!r}, which the script doesn't map")
    path = Path(asset.resolvedPath)
    if not path.is_file():
        fail(f"{file_attr.GetPath()}: {asset.path} doesn't resolve")

    def token(name, default, table):
        value = inputs[name].Get() if name in inputs else default
        if value not in table:
            fail(f"{shader.GetPath()}: {name} {value!r}, which the script doesn't map")
        return table[value]

    filtering = token("filtertype", "linear", FILTERS)
    u, v = (token(n, "periodic", ADDRESS_MODES) for n in ("uaddressmode", "vaddressmode"))
    if u != v:
        fail(f"{shader.GetPath()}: address modes {u} and {v}; Blender's image has one")
    uv = None
    if "texcoord" in inputs:
        source = producer(inputs["texcoord"])
        if source.GetIdAttr().Get() != UV:
            fail(f"{shader.GetPath()}: texcoord from {source.GetIdAttr().Get()}, not {UV}")
        unvarying(source.GetPrim())
        names = {i.GetBaseName(): i for i in source.GetInputs()}
        if set(names) != {"geomprop"}:
            fail(f"{source.GetPath()}: inputs {sorted(names)}, not only geomprop")
        uv = names["geomprop"].Get()

    # One image per file and color space, as Blender's image has one.
    key = (str(path), TEXTURE_SPACES[space])
    if key not in images:
        image = bpy.data.images.load(str(path), check_existing=False)
        image.colorspace_settings.name = TEXTURE_SPACES[space]
        images[key] = image
    node = tree.nodes.new("ShaderNodeTexImage")
    node.image = images[key]
    node.interpolation = filtering
    node.extension = u
    if uv is not None:
        uv_node = tree.nodes.new("ShaderNodeUVMap")
        uv_node.uv_map = uv
        tree.links.new(uv_node.outputs["UV"], node.inputs["Vector"])
    try:
        name = path.relative_to(scene_dir).as_posix()
    except ValueError:
        name = path.name
    return node, {
        "file": name,
        "color_space": TEXTURE_SPACES[space],
        "interpolation": filtering,
        "extension": u,
        "uv": uv,
    }


def open_pbr_material(bl_material, shader, images, scene_dir):
    """Makes `bl_material` an OpenPBR BSDF with the shader's inputs, and returns what it set."""
    unvarying(shader.GetPrim())
    if bl_material.node_tree is None:
        bl_material.use_nodes = True
    tree = bl_material.node_tree
    tree.nodes.clear()
    bsdf = tree.nodes.new("ShaderNodeBsdfOpenPBR")
    out = tree.nodes.new("ShaderNodeOutputMaterial")
    out.target = "ALL"
    tree.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    mapped = {}
    for usd_input in shader.GetInputs():
        attr = usd_input.GetAttr()
        name = socket_name(usd_input.GetBaseName())
        socket = bsdf.inputs.get(name)
        if socket is None:
            fail(f"{attr.GetPath()}: the OpenPBR BSDF node has no socket {name!r}")
        if usd_input.HasConnectedSource():
            source = producer(usd_input)
            if source.GetIdAttr().Get() != IMAGE or socket.type != "RGBA":
                fail(f"{attr.GetPath()}: connected to {source.GetIdAttr().Get()}, not {IMAGE}")
            node, mapped[socket.name] = image_node(tree, source, images, scene_dir)
            tree.links.new(node.outputs["Color"], socket)
        elif attr.GetTypeName().role == "Color":
            socket.default_value = (*working_color(attr), 1.0)
            mapped[socket.name] = list(socket.default_value)[:3]
        elif socket.type == "BOOLEAN":
            socket.default_value = bool(attr.Get())
            mapped[socket.name] = socket.default_value
        else:
            socket.default_value = float(attr.Get())
            mapped[socket.name] = socket.default_value
    return mapped


def set_light(obj, prim):
    """Gives the light UsdLux's radiance, and returns what it set; see the module's doc."""
    unvarying(prim)
    for attr in prim.GetAttributes():
        name = attr.GetName()
        if attr.HasAuthoredValue() and name.startswith(("inputs:shaping:", "inputs:shadow:")):
            fail(f"{attr.GetPath()}: authored, which the script doesn't map")
    light = obj.data
    api = UsdLux.LightAPI(prim)
    if api.GetEnableColorTemperatureAttr().Get():
        fail(f"{prim.GetPath()}: a color temperature, which the script doesn't map")
    radiance = api.GetIntensityAttr().Get() * 2.0 ** api.GetExposureAttr().Get()
    normalize = bool(api.GetNormalizeAttr().Get())
    light.color = working_color(api.GetColorAttr())
    light.exposure = 0.0
    light.normalize = normalize
    light.diffuse_factor = api.GetDiffuseAttr().Get()
    light.specular_factor = api.GetSpecularAttr().Get()
    if prim.IsA(UsdLux.DistantLight):
        if light.type != "SUN":
            fail(f"{prim.GetPath()}: imported as a {light.type} light")
        if normalize:
            fail(f"{prim.GetPath()}: a normalized distant light, which the script can't map")
        light.angle = math.radians(UsdLux.DistantLight(prim).GetAngleAttr().Get())
        light.energy = radiance
        obj.visible_camera = True
    elif prim.IsA(UsdLux.RectLight):
        if light.type != "AREA" or light.shape != "RECTANGLE":
            fail(f"{prim.GetPath()}: imported as a {light.type} light")
        if UsdLux.RectLight(prim).GetTextureFileAttr().Get():
            fail(f"{prim.GetPath()}: a textured rect light, which the script doesn't map")
        light.energy = radiance * math.pi
        obj.visible_camera = False
    elif prim.IsA(UsdLux.SphereLight):
        if light.type != "POINT":
            fail(f"{prim.GetPath()}: imported as a {light.type} light")
        sphere = UsdLux.SphereLight(prim)
        light.use_soft_falloff = False
        if sphere.GetTreatAsPointAttr().Get():
            if normalize:
                fail(f"{prim.GetPath()}: treatAsPoint with normalize, which the script can't map")
            scale = obj.matrix_world.to_scale()
            if max(scale) - min(scale) > 1e-6 * max(scale):
                fail(f"{prim.GetPath()}: a point light under a non-uniform scale")
            radius = sphere.GetRadiusAttr().Get() * scale[0]
            if not radius > 0.0:
                fail(f"{prim.GetPath()}: a point light of radius 0, which emits nothing")
            light.shadow_soft_size = 0.0
            light.energy = radiance * math.pi * radius**2 * math.pi
        else:
            light.shadow_soft_size = sphere.GetRadiusAttr().Get()
            light.energy = radiance * math.pi
        obj.visible_camera = False
    else:
        fail(f"{prim.GetPath()}: a {prim.GetTypeName()}, which the script doesn't map")
    set_ = {
        "type": light.type,
        "energy": light.energy,
        "color": list(light.color),
        "normalize": light.normalize,
        "diffuse_factor": light.diffuse_factor,
        "specular_factor": light.specular_factor,
        "visible_camera": obj.visible_camera,
    }
    if light.type == "SUN":
        set_["angle"] = light.angle
    elif light.type == "POINT":
        set_["radius"] = light.shadow_soft_size
    return set_


def set_dome(world, prim):
    """Sets the world's background strength from the DomeLight, and its color when it has no
    texture."""
    unvarying(prim)
    api = UsdLux.LightAPI(prim)
    nodes = world.node_tree.nodes
    background = next((n for n in nodes if n.type == "BACKGROUND"), None)
    textures = [n for n in nodes if n.type == "TEX_ENVIRONMENT"]
    textured = bool(UsdLux.DomeLight(prim).GetTextureFileAttr().Get())
    if background is None or len(textures) != int(textured):
        fail(f"{prim.GetPath()}: imported as {len(textures)} environment textures")
    color = working_color(api.GetColorAttr())
    if textured and not np.allclose(color, 1.0):
        fail(f"{prim.GetPath()}: a tinted textured dome, which the script doesn't map")
    background.inputs["Strength"].default_value = (
        api.GetIntensityAttr().Get() * 2.0 ** api.GetExposureAttr().Get()
    )
    if not textured:
        background.inputs["Color"].default_value = (*color, 1.0)
    return {
        "strength": background.inputs["Strength"].default_value,
        "color": list(background.inputs["Color"].default_value)[:3],
        "texture": textures[0].image.name if textured else None,
    }


class OrrImport(bpy.types.USDHook):
    """Sets what Blender's USD importer reads otherwise than orr; see the module's doc."""

    bl_idname = "orr_import"
    bl_label = "orr reference"
    built = None

    @staticmethod
    def on_import(context):
        stage = context.get_stage()
        ids = {str(path): list(items) for path, items in context.get_prim_map().items()}
        scene_dir = Path(stage.GetRootLayer().realPath).parent

        def imported(prim, kind):
            found = [i for i in ids.get(str(prim.GetPath()), []) if isinstance(i, kind)]
            if not found:
                fail(f"{prim.GetPath()}: the importer made no {kind.__name__}")
            return found[0]

        built = {"materials": {}, "lights": {}, "world": None, "ids": ids}
        images = {}
        for prim in stage.Traverse():
            path = str(prim.GetPath())
            if prim.IsA(UsdShade.Material):
                shader, _, _ = UsdShade.Material(prim).ComputeSurfaceSource("mtlx")
                if not shader or shader.GetIdAttr().Get() != OPEN_PBR:
                    fail(f"{path}: a surface that isn't {OPEN_PBR}")
                # The importer makes only the materials something binds.
                materials = [i for i in ids.get(path, []) if isinstance(i, bpy.types.Material)]
                if materials:
                    built["materials"][path] = open_pbr_material(
                        materials[0], shader, images, scene_dir
                    )
            elif prim.IsA(UsdLux.DomeLight) or prim.IsA(UsdLux.DomeLight_1):
                if built["world"] is not None:
                    fail(f"{path}: a second dome")
                built["world"] = set_dome(bpy.context.scene.world, prim)
            elif prim.HasAPI(UsdLux.LightAPI):
                built["lights"][path] = set_light(imported(prim, bpy.types.Object), prim)
        OrrImport.built = built
        return True


def use_device(scene, device):
    if device == "CPU":
        scene.cycles.device = "CPU"
        return
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = device
    prefs.refresh_devices()
    used = False
    for d in prefs.devices:
        d.use = d.type == device
        used |= d.use
    if not used:
        fail(f"no {device} device")
    scene.cycles.device = "GPU"


def build(path, camera, extent, spp, device):
    """Blender's scene for the USD scene, and what the script set in it."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.wm.set_working_color_space(convert_colors=False, working_space=WORKING_SPACE)
    if bpy.data.colorspace.working_space != WORKING_SPACE:
        fail(f"the working space is {bpy.data.colorspace.working_space}, not {WORKING_SPACE}")
    scene = bpy.context.scene
    # The importer builds a dome into the scene's world; with none, the background is black.
    world = scene.world = bpy.data.worlds.new("World")
    if world.node_tree is None:
        world.use_nodes = True
    background = next(n for n in world.node_tree.nodes if n.type == "BACKGROUND")
    background.inputs["Color"].default_value = (0.0, 0.0, 0.0, 1.0)
    background.inputs["Strength"].default_value = 0.0

    OrrImport.built = None
    result = bpy.ops.wm.usd_import(filepath=str(path))
    built = OrrImport.built
    if result != {"FINISHED"} or built is None:
        fail(f"{path}: import {result}")
    ids = built.pop("ids")
    cameras = [i for i in ids.get(str(camera), []) if isinstance(i, bpy.types.Object)]
    if not cameras:
        fail(f"{camera}: not imported")
    scene.camera = cameras[0]
    data = scene.camera.data
    built["camera"] = {
        "lens": data.lens,
        "sensor": [data.sensor_width, data.sensor_height, data.sensor_fit],
        "shift": [data.shift_x, data.shift_y],
        "clip": [data.clip_start, data.clip_end],
        "dof": data.dof.use_dof,
        "matrix": [list(row) for row in scene.camera.matrix_world],
    }

    scene.render.engine = "CYCLES"
    use_device(scene, device)
    scene.cycles.samples = spp
    for name, value in SETTINGS.items():
        setattr(scene.cycles, name, value)
        if getattr(scene.cycles, name) != value:
            fail(f"Cycles' {name} is {getattr(scene.cycles, name)!r}, not {value!r}")
    render = scene.render
    render.resolution_x, render.resolution_y = extent
    render.resolution_percentage = 100
    render.pixel_aspect_x = render.pixel_aspect_y = 1.0
    render.film_transparent = False
    render.use_border = False
    render.use_persistent_data = True
    image = render.image_settings
    image.file_format = "OPEN_EXR"
    image.color_mode = "RGB"
    image.color_depth = "32"
    image.exr_codec = "ZIP"
    image.color_management = "OVERRIDE"
    image.linear_colorspace_settings.name = WORKING_SPACE
    return scene, built


def blender_version():
    return {"version": bpy.app.version_string, "build": bpy.app.build_hash.decode()}


def render_key(path, header, built):
    """What a reference's pixels depend on, hashed: see the module's doc."""
    key = scene_digest(path)
    inputs = {
        "built": built,
        "settings": SETTINGS,
        "spp": header["karma"]["spp"],
        "extent": header["extent"],
        "seeds": seeds(header["karma"]["replicas"]),
        "rendering_space": RENDERING_SPACE,
        "blender": blender_version(),
    }
    key.update(json.dumps(inputs, sort_keys=True).encode())
    key.update(dependencies_digest(path).encode())
    return key.hexdigest()


def prepare(scene_path, device):
    """The scene's header, Blender scene, what the script set in it and its render key, once
    tools/lint_scenes.py's checks pass. None for a furnace scene."""
    _, camera, header = lint(scene_path)
    if header["karma"] is None:
        return header, None, None, None
    scene, built = build(
        scene_path, camera.GetPath(), header["extent"], header["karma"]["spp"], device
    )
    return header, scene, built, render_key(scene_path, header, built)


def stale(scene_path, device):
    header, _, _, key = prepare(scene_path, device)
    if key is None:
        return False
    directory = reference_dir(scene_path, RENDERER)
    try:
        sidecar = json.loads((directory / "sidecar.json").read_text())
        present = all((directory / f).is_file() for f in sidecar["replicas"])
    except (OSError, ValueError, KeyError, TypeError):
        return True
    return (
        not present
        or sidecar.get("render_key") != key
        or sidecar.get("regions") != header["regions"]
        or sidecar.get("criteria") != CRITERIA
    )


def render(scene_path, device, provenance):
    header, scene, built, key = prepare(scene_path, device)
    scene_id = header["id"]
    if key is None:
        print(f"{scene_id}: a furnace scene, which has no reference")
        return True
    spp, replicas = header["karma"]["spp"], header["karma"]["replicas"]

    done = reference_dir(scene_path, RENDERER)
    out = done.with_name(done.name + ".partial")
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    seconds = []
    for k, seed in enumerate(seeds(replicas)):
        scene.cycles.seed = seed
        scene.render.filepath = str(out / f"{k}.exr")
        start = time.monotonic()
        bpy.ops.render.render(write_still=True)
        seconds.append(time.monotonic() - start)
        if not (out / f"{k}.exr").is_file():
            fail(f"{out / f'{k}.exr'}: not written")
        rewrite_exr(out / f"{k}.exr", {"C": True})
        print(f"{scene_id}: replica {k} (seed {seed}) in {seconds[-1]:.1f} s", flush=True)

    sidecar = {
        "scene": scene_id,
        "oracle": RENDERER,
        "renderer": "Cycles",
        "render_key": key,
        "regions": header["regions"],
        "criteria": CRITERIA,
        "extent": header["extent"],
        "spp": spp,
        "seeds": seeds(replicas),
        "render_seconds": seconds,
        "replicas": [f"{k}.exr" for k in range(replicas)],
        "settings": SETTINGS | {"samples": spp},
        "built": built,
        "chromaticities": REC2020,
    } | provenance
    images = [read_rgb(out / f) for f in sidecar["replicas"]]
    checks = sidecar["checks"] = check(images, header["regions"], BT2087)
    (out / "sidecar.json").write_text(json.dumps(sidecar, indent=2) + "\n")
    if not checks["passed"]:
        print(f"{scene_id}: FAILED, kept in {out}: {json.dumps(checks)}")
        return False
    replace(done, out)
    print(
        f"{scene_id}: passed, noise {checks['noise_rms']:.2%} rms, {checks['noise_max']:.2%} in "
        "the worst tile"
    )
    return True


def main():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(prog="render_blender.py", description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--stale",
        action="store_true",
        help="list the scenes whose reference needs rendering, and render none",
    )
    parser.add_argument("--device", choices=DEVICES, default="OPTIX")
    parser.add_argument("scenes", nargs="+", type=Path)
    args = parser.parse_args(argv)
    if bpy.app.version < (5, 4, 0):
        fail(f"Blender {bpy.app.version_string} has no OpenPBR BSDF; it needs 5.4 or later")
    bpy.utils.register_class(OrrImport)
    scenes = [scene.resolve() for scene in args.scenes]
    if args.stale:
        for scene in scenes:
            if stale(scene, args.device):
                print(scene)
        return
    # Every scene first, so that a bad one fails before anything renders.
    for scene in scenes:
        lint(scene)
    provenance = {
        "blender_version": bpy.app.version_string,
        "blender_build": bpy.app.build_hash.decode(),
        "device": args.device,
        "rendering_space": RENDERING_SPACE,
        "script_commit": git("rev-parse", "HEAD"),
        # Whether the scripts differ from that commit, which then doesn't name what made this.
        "script_dirty": bool(
            git(
                "status",
                "--porcelain",
                "--",
                *(str(Path(__file__).resolve().with_name(n)) for n in SCRIPTS),
            )
        ),
    }
    passed = [render(scene, args.device, provenance) for scene in scenes]
    sys.exit(0 if all(passed) else 1)


SCRIPTS = ("render_blender.py", "render_karma.py", "lint_scenes.py")

if __name__ == "__main__":
    try:
        main()
    except SceneError as e:
        fail(str(e))
