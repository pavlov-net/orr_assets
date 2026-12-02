"""Renders scenes with Blender's Cycles and checks them against their closed forms. A trial of
Cycles as a second reference renderer, for the scenes Karma can't judge, such as thin walls,
where its OpenPBR departs from the spec. Run it with Blender 5.4 or later, which brings the
OpenPBR BSDF node, pxr, OpenImageIO and numpy:

    blender -b --factory-startup --python-exit-code 1 --python tools/render_cycles.py -- \
        scenes/calibration/sun.usda [more scenes ...]

A scene's test data is read as tools/render_karma.py reads it. `--spp` sets the samples per
pixel, by default the scene's Karma `spp`, or 4096 for a furnace scene; `--replicas` (at least
2) the number of renders, each from its own seed; `--device` the Cycles device (OPTIX, CUDA,
HIP, METAL, ONEAPI or CPU).

Each replica goes to the scene's path under `build/cycles/`, with `.ref` for `.usda`, as
`<k>.exr`, beside `checks.json`: render_karma.py's checks, against the scene's regions, or for a
furnace scene against its value over the whole image. The script exits 1 if any scene fails.

Blender's USD importer reads the scene's meshes, transforms and camera. Where it doesn't read
the scene as orr does, the script sets what it imported from the scene itself:
- materials: the importer reads only UsdPreviewSurface, so each material whose surface is
  MaterialX's `open_pbr_surface` becomes an OpenPBR BSDF node with the same inputs. Inputs
  must be values, not connections;
- lights: the importer takes a DistantLight's `angle` as its half-angle and scales its
  intensity by 4, where UsdLux makes `angle` the disc's diameter and `intensity` its radiance.
  Each light gets UsdLux's radiance: Cycles emits `energy` as a sun's radiance, and `energy / π`
  as a rect or sphere light's, each divided by its area where `normalize` is on.

The settings make Cycles render what orr's reference mode does, with nothing that biases it: a
fixed number of samples per pixel, no adaptive sampling or denoising, no clamping, no glossy
filter, caustics traced, a 1-pixel box filter, 64 bounces of each kind, and no light threshold.
Cycles renders in linear Rec.2020, orr's working space, so scene colors, which are linear
Rec.709, are converted into it.
"""

import argparse
import json
import math
import shutil
import sys
from pathlib import Path

import bpy
import numpy as np
import OpenImageIO as oiio
from pxr import Usd, UsdLux, UsdShade

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

from lint_scenes import AUTHORED_SPACE, SceneError, read_header, scene_camera
from render_karma import BT2087, check, read_rgb

REPO = TOOLS.parent
WORKING_SPACE = "Linear Rec.2020"
DEPTH = 64
FURNACE_SPP = 4096
OPEN_PBR = "ND_open_pbr_surface_surfaceshader"
DEVICES = ("OPTIX", "CUDA", "HIP", "METAL", "ONEAPI", "CPU")


def fail(msg):
    raise SystemExit(f"render_cycles.py: {msg}")


def color_space(attr):
    """The color space an attribute's value is in: its own, or the nearest ancestor's
    `colorSpace:name`."""
    own = attr.GetMetadata("colorSpace")
    if own:
        return own
    prim = attr.GetPrim()
    while prim and not prim.IsPseudoRoot():
        name = prim.GetAttribute("colorSpace:name")
        if name and name.HasAuthoredValue():
            return name.Get()
        prim = prim.GetParent()
    return None


def working_color(attr):
    """A color attribute's value in the working space."""
    space = color_space(attr)
    if space != AUTHORED_SPACE:
        fail(f"{attr.GetPath()}: a color in {space!r}, where the script reads {AUTHORED_SPACE}")
    return (BT2087 @ np.asarray(attr.Get(), dtype=np.float64)).tolist()


def socket_name(name):
    """The OpenPBR BSDF node's socket for an `open_pbr_surface` input: `specular_ior` is
    `Specular IOR`."""
    return " ".join("IOR" if w == "ior" else w.capitalize() for w in name.split("_"))


def surface_shader(material):
    shader, _, _ = material.ComputeSurfaceSource("mtlx")
    return shader if shader else None


def open_pbr_material(bl_material, shader):
    """Makes `bl_material` an OpenPBR BSDF with the shader's inputs."""
    if bl_material.node_tree is None:
        bl_material.use_nodes = True
    tree = bl_material.node_tree
    tree.nodes.clear()
    bsdf = tree.nodes.new("ShaderNodeBsdfOpenPBR")
    out = tree.nodes.new("ShaderNodeOutputMaterial")
    out.target = "ALL"
    tree.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    for usd_input in shader.GetInputs():
        name = usd_input.GetBaseName()
        attr = usd_input.GetAttr()
        if usd_input.HasConnectedSource():
            fail(f"{attr.GetPath()}: a connected input, which the script can't map")
        socket = bsdf.inputs.get(socket_name(name))
        if socket is None:
            fail(f"{attr.GetPath()}: the OpenPBR BSDF node has no socket {socket_name(name)!r}")
        if attr.GetTypeName().role == "Color":
            socket.default_value = (*working_color(attr), 1.0)
        elif socket.type == "BOOLEAN":
            socket.default_value = bool(attr.Get())
        else:
            socket.default_value = float(attr.Get())


def set_light(obj, prim):
    """Gives the light UsdLux's radiance; see the module's doc."""
    light = obj.data
    api = UsdLux.LightAPI(prim)
    for attr in prim.GetAttributes():
        if attr.GetNumTimeSamples():
            fail(f"{attr.GetPath()}: varies in time, which the script reads at one time")
    if api.GetEnableColorTemperatureAttr().Get():
        fail(f"{prim.GetPath()}: a color temperature, which the script doesn't map")
    radiance = api.GetIntensityAttr().Get() * 2.0 ** api.GetExposureAttr().Get()
    normalize = bool(api.GetNormalizeAttr().Get())
    light.color = working_color(api.GetColorAttr())
    light.exposure = 0.0
    light.normalize = normalize
    if prim.IsA(UsdLux.DistantLight):
        if light.type != "SUN":
            fail(f"{prim.GetPath()}: imported as a {light.type} light")
        if normalize:
            fail(f"{prim.GetPath()}: a normalized distant light, which the script can't map")
        light.angle = math.radians(UsdLux.DistantLight(prim).GetAngleAttr().Get())
        light.energy = radiance
        # orr's sky pixels show the sun's disc.
        obj.visible_camera = True
    elif prim.IsA(UsdLux.RectLight) or prim.IsA(UsdLux.SphereLight):
        if UsdLux.RectLight(prim) and UsdLux.RectLight(prim).GetTextureFileAttr().Get():
            fail(f"{prim.GetPath()}: a textured rect light, which the script doesn't map")
        sphere = UsdLux.SphereLight(prim)
        if sphere and sphere.GetTreatAsPointAttr().Get():
            fail(f"{prim.GetPath()}: treatAsPoint, which the script doesn't map")
        if sphere:
            light.use_soft_falloff = False
        light.energy = radiance * math.pi
        # orr's camera rays pass through them.
        obj.visible_camera = False
    else:
        fail(f"{prim.GetPath()}: a {prim.GetTypeName()}, which the script doesn't map")


class OrrImport(bpy.types.USDHook):
    """Fixes what Blender's USD importer reads otherwise than orr; see the module's doc."""

    bl_idname = "orr_cycles_import"
    bl_label = "orr Cycles trial"
    imported = None

    @staticmethod
    def on_import(context):
        stage = context.get_stage()
        ids = {str(path): list(items) for path, items in context.get_prim_map().items()}

        def imported(prim, kind):
            found = [i for i in ids.get(str(prim.GetPath()), []) if isinstance(i, kind)]
            if not found:
                fail(f"{prim.GetPath()}: the importer made no {kind.__name__}")
            return found[0]

        for prim in stage.Traverse():
            if prim.IsA(UsdShade.Material):
                shader = surface_shader(UsdShade.Material(prim))
                if shader is None or shader.GetIdAttr().Get() != OPEN_PBR:
                    fail(f"{prim.GetPath()}: a surface that isn't {OPEN_PBR}")
                open_pbr_material(imported(prim, bpy.types.Material), shader)
            elif prim.HasAPI(UsdLux.LightAPI):
                set_light(imported(prim, bpy.types.Object), prim)
        OrrImport.imported = ids
        return True


def use_device(scene, device):
    if device == "CPU":
        scene.cycles.device = "CPU"
        return "CPU"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = device
    prefs.refresh_devices()
    names = []
    for d in prefs.devices:
        d.use = d.type == device
        if d.use:
            names.append(d.name)
    if not names:
        fail(f"no {device} device")
    scene.cycles.device = "GPU"
    return ", ".join(names)


def settings(scene, extent, spp):
    cycles = scene.cycles
    cycles.samples = spp
    cycles.use_adaptive_sampling = False
    cycles.use_denoising = False
    cycles.time_limit = 0.0
    cycles.use_animated_seed = False
    cycles.sample_clamp_direct = 0.0
    cycles.sample_clamp_indirect = 0.0
    cycles.blur_glossy = 0.0
    cycles.caustics_reflective = True
    cycles.caustics_refractive = True
    cycles.light_sampling_threshold = 0.0
    cycles.use_guiding = False
    cycles.pixel_filter_type = "BOX"
    cycles.filter_width = 1.0
    for kind in ("max", "diffuse", "glossy", "transmission", "volume"):
        setattr(cycles, f"{kind}_bounces", DEPTH)
    cycles.transparent_max_bounces = DEPTH
    render = scene.render
    render.resolution_x, render.resolution_y = extent
    render.resolution_percentage = 100
    render.pixel_aspect_x = render.pixel_aspect_y = 1.0
    render.film_transparent = False
    render.use_border = False
    # The EXR's header would record the time, the host and the file's path.
    for name in dir(render):
        if name.startswith("use_stamp"):
            setattr(render, name, False)
    image = render.image_settings
    image.file_format = "OPEN_EXR"
    image.color_mode = "RGB"
    image.color_depth = "32"
    image.exr_codec = "ZIP"
    image.color_management = "OVERRIDE"
    image.linear_colorspace_settings.name = WORKING_SPACE
    view = scene.view_settings
    view.view_transform = "Standard"
    view.look = "None"
    view.exposure = 0.0
    view.gamma = 1.0
    # With no dome light the importer makes no world, and Cycles' background is black.


def reference_dir(scene):
    try:
        relative = scene.relative_to((REPO / "scenes").resolve())
    except ValueError:
        fail(f"{scene}: not under {REPO / 'scenes'}")
    return REPO / "build" / "cycles" / relative.with_suffix(".ref")


def render(path, args, device):
    stage = Usd.Stage.Open(str(path))
    header = read_header(path)
    camera = scene_camera(stage, header["extent"]).GetPath()
    furnace = stage.GetRootLayer().customLayerData["orr"].get("furnace")
    if furnace is not None:
        width, height = header["extent"]
        regions = [{"name": "furnace", "rect": [0, 0, width, height], "expect": [furnace]}]
        spp = args.spp or FURNACE_SPP
    else:
        regions = header["regions"]
        spp = args.spp or header["karma"]["spp"]

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.wm.set_working_color_space(convert_colors=False, working_space=WORKING_SPACE)
    if bpy.data.colorspace.working_space != WORKING_SPACE:
        fail(f"working space is {bpy.data.colorspace.working_space}, not {WORKING_SPACE}")
    OrrImport.imported = None
    result = bpy.ops.wm.usd_import(filepath=str(path))
    if result != {"FINISHED"} or OrrImport.imported is None:
        fail(f"{path}: import {result}")
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    cameras = [
        i for i in OrrImport.imported.get(str(camera), []) if isinstance(i, bpy.types.Object)
    ]
    if not cameras:
        fail(f"{camera}: not imported")
    scene.camera = cameras[0]
    device_name = use_device(scene, device)
    settings(scene, header["extent"], spp)

    out = reference_dir(path)
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    replicas = []
    for k in range(args.replicas):
        scene.cycles.seed = k
        scene.render.filepath = str(out / f"{k}.exr")
        bpy.ops.render.render(write_still=True)
        if not (out / f"{k}.exr").is_file():
            fail(f"{out / f'{k}.exr'}: not written")
        replicas.append(f"{k}.exr")
        print(f"{header['id']}: replica {k} (seed {k})", flush=True)

    spec = oiio.ImageInput.open(str(out / replicas[0]))
    # Blender tags the EXR's color space by its OCIO interop id, with no chromaticities.
    interop = spec.spec().getattribute("colorInteropID") if spec else None
    if spec:
        spec.close()
    images = [read_rgb(out / f) for f in replicas]
    checks = check(images, regions, BT2087)
    report = {
        "scene": header["id"],
        "oracle": "cycles",
        "blender_version": bpy.app.version_string,
        "blender_build": bpy.app.build_hash.decode(),
        "device": device_name,
        "spp": spp,
        "seeds": list(range(args.replicas)),
        "replicas": replicas,
        "color_interop_id": interop,
        "regions": regions,
        "checks": checks,
    }
    (out / "checks.json").write_text(json.dumps(report, indent=2) + "\n")
    for r in checks["regions"]:
        mean = np.asarray(r["mean"])
        expect = np.asarray(r["expect_rec2020"])
        # Shares of the expect, or absolute where it is 0.
        scale = np.where(expect == 0.0, 1.0, expect)
        print(
            f"{header['id']} {r['name']}: mean {np.round(mean, 5).tolist()}, expect "
            f"{np.round(expect, 5).tolist()}, error {np.round((mean - expect) / scale, 5).tolist()}, "
            f"noise {np.round(np.asarray(r['noise']) / scale, 5).tolist()}, "
            f"{'passed' if r['passed'] else 'FAILED'}"
        )
    print(
        f"{header['id']}: {'passed' if checks['passed'] else 'FAILED'}, noise "
        f"{checks['noise_rms']} rms, {checks['noise_max']} worst tile",
        flush=True,
    )
    return checks["passed"]


def main():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(prog="render_cycles.py", description=__doc__.split("\n\n")[0])
    parser.add_argument("--spp", type=int)
    parser.add_argument("--replicas", type=int, default=2)
    parser.add_argument("--device", choices=DEVICES, default="OPTIX")
    parser.add_argument("scenes", nargs="+", type=Path)
    args = parser.parse_args(argv)
    if args.replicas < 2:
        fail("--replicas must be at least 2")
    if bpy.app.version < (5, 4, 0):
        fail(f"Blender {bpy.app.version_string} has no OpenPBR BSDF; it needs 5.4 or later")
    bpy.utils.register_class(OrrImport)
    passed = []
    for scene in args.scenes:
        try:
            passed.append(render(scene.resolve(), args, args.device))
        except SceneError as e:
            fail(str(e))
    sys.exit(0 if all(passed) else 1)


if __name__ == "__main__":
    main()
