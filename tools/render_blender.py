"""Renders and checks the Blender Cycles references of scenes, as tools/render_karma.py does
Karma's. Run it with Blender 5.4 or later, whose Cycles has an OpenPBR BSDF and which brings
pxr, OpenImageIO, PyOpenColorIO and numpy:

    blender -b --factory-startup --python-exit-code 1 --python tools/render_blender.py -- \\
        scenes/tests/calibration/sun.usda [more scenes ...]
    blender -b --factory-startup --python-exit-code 1 --python tools/render_blender.py -- \\
        --stale scenes/tests/calibration/*.usda

Scenes and their test data are render_karma.py's, and so are the checks, the replicas and their
seeds: each scene's `render` settings (`spp`, `replicas`) say how much to render, and a furnace
scene has no reference. `--device` picks Cycles' device: OPTIX (the default), CUDA, HIP, METAL,
ONEAPI or CPU. Each reference goes to the scene's path under `build/blender/`, with `.ref` for
`.usda`: `0.exr`, `1.exr`, ... and `sidecar.json`, laid out and checked as Karma's, and kept in
`<name>.ref.partial/` if it fails. It has no `aovs.exr`, which orr doesn't read. The sidecar's
`render_key` hashes the scene without its test data, every file it reads, the Blender scene the
script builds from it (what it sets on materials, meshes, lights and the world), the settings
below, the seeds, the rendering space, and Blender's version and build. `--stale` lists the
scenes whose reference is missing a file, has another key, or was checked against other regions
or criteria, and renders nothing. Every scene must pass tools/lint_scenes.py's checks first.

A temporal shot renders as render_karma.py renders it: a state per frame its `references`
lists, at that frame, from the camera the shot's events have cut or traveled to by then, or from
the view's place between two cameras, with each light an event has scaled by then at that scale of
its energy; a moving frame at `render`'s `moving_spp`, without the convergence check. Its replicas
are packed into one `frames.exr`, a part per state and replica named `f<frame>.<k>`, beside the
sidecar, which lists the states. Blender's importer rereads a PointInstancer's time-sampled
positions at the frame it renders; the script checks the instances it renders at each state
against pxr's at that time code.

Blender's USD importer reads the scene's meshes, transforms and camera. Where it reads a scene
otherwise than orr, the script sets what it imported from the scene itself, in a USD import
hook:
- materials: the importer reads only UsdPreviewSurface, so each material whose surface is
  MaterialX's `open_pbr_surface` becomes an OpenPBR BSDF node with the same inputs. An input is
  a value, an `image` node (`ND_image_color3`) whose texture coordinates are a `geompropvalue`
  UV set or the default one, or a `geompropvalue_color3` of a color primvar in the scene's
  linear Rec.709, which the importer converts to the working space. A geometry normal is a
  `normalmap` of an `image_vector3`, in the MikkTSpace frame of the uv set its `tangent` and
  `bitangent` nodes name, or in object space for a MaterialX 1.38 `space` of `object`; a
  geometry tangent is a world `tangent` node or a `rotate3d` of one about the world `normal` by
  a multiple of 90 degrees, and without one, a layer with anisotropy takes the uv tangent of
  `st`. The header's `uv1` names the primvar of uv set 1. An input the shader doesn't give a
  value takes the nodedef's default, unconverted, as orr's working-space default is (only
  `subsurface_radius_scale`'s isn't gray). `transmission_depth` and `subsurface_radius` are in
  OpenPBR's centimeters, as a USD input states no unit. An `image_float` (`ND_image_float`)
  reads its file's first channel into a scalar input. An `ifgreater` of two values, which compares
  a `facingratio` that doesn't face forward with 0, gives an input its `in1` on the front of a
  surface and its `in2` on the back. A `UsdPreviewSurface` becomes the OpenPBR BSDF that orr's
  cook maps it to, for the inputs the script knows: `diffuseColor`, `roughness`, `metallic` and
  `ior`, and `opacity` alpha-tested at an `opacityThreshold` above 0, from a value or a
  `UsdUVTexture` channel's `scale * t + bias`, whose `st` may pass through a `UsdTransform2d`. Cycles emits from both sides of a surface, where an OpenPBR surface that
  isn't thin-walled bounds an interior and emits nothing from that side, as orr and the spec
  have it, so the script gives such a material's emission to front faces only, on a
  `doubleSided` mesh too, where orr emits from both sides. A MaterialX `surface` of a
  `chiang_hair_bsdf` becomes a Principled Hair BSDF of Chiang et al.'s model, which has no
  tints: its lobes' roughness from one `chiang_hair_roughness` and its absorption from the color,
  a value or a color primvar, of a `chiang_hair_absorption_from_color` with the same azimuthal
  roughness;
- meshes: the importer shades a mesh without authored normals smooth, where Hydra Storm and
  orr shade a polygonal one (`subdivisionScheme` none or bilinear) by its face normals, so the
  script shades those flat. A cube of 8 shared points would otherwise refract like a lens. A
  `catmullClark` mesh is a subdivision surface: the importer reads it into a Subdivision Surface
  modifier, which Cycles evaluates on its limit surface with limit normals, as UsdGeom has it.
  The importer stores a crease's sharpness s as the crease sqrt(s / 10), which Cycles reads back
  as 10 times that, not s, so only infinitely sharp (10) creases and corners come through;
- skinned meshes: Blender's armature bends a mesh and then derives its smooth normals from the
  bent surface, where UsdSkel and orr turn each normal by its joints. So the importer makes no
  armature, and the script gives a skinned mesh the points and normals pxr's UsdSkel does, in the
  pose the scene gives its skeleton, which is its rest pose where nothing animates it;
- curves: Cycles joins a curve's control points as they stand, whatever its type and basis, so
  the script draws a scene's curves with straight round segments, as orr traces strands, and
  fails on BasisCurves that aren't linear, whose control points aren't on the curve. The
  importer reads no material bindings of curves, and takes widths of one per curve as one per
  point, so the script sets the material each prim binds and fails on such widths;
- displacement: the importer reads no MaterialX, so the script gives a material Cycles' true
  displacement from its `ND_displacement_float` or `ND_displacement_vector3` (`displacement` a
  value, or an `image_float` or `image_vector3` read as data, times `scale`), or from its
  `UsdPreviewSurface`'s `displacement`, a value or a `UsdUVTexture` channel's `scale * t +
  bias`. Each is a length in the mesh's space, as Cycles and Karma read it; USD states no space.
  A height moves a point along the normal orr moves it along. Cycles drops a diced mesh's
  authored normals, so the script hands a polygonal mesh's normals, as orr reads them, to the
  shader in NORMAL_ATTRIBUTE; a subdivision surface moves along its limit normal. A vector is in
  Cycles' tangent frame of the mesh's default uv set, which is the texture's: (dPdu, dPdv, N).
  Cycles dices each displaced mesh and subdivision surface into quads of DICING_PIXELS pixels
  on a side, or of DICING_LENGTH in its own space for a PointInstancer's prototype, which it
  dices once for every instance, so a reference holds the surface and not a dice rate. It shades
  a face of a displaced polygonal mesh that doesn't displace by its vertices' normals, so the
  script shades such faces flat. The script checks none of what else Cycles would render
  otherwise than orr: scenes follow the authoring rules in .claude/skills/test-scene/SKILL.md;
- lights: the importer takes a DistantLight's `angle` as half the disc's and scales its
  intensity by 4, where UsdLux makes `angle` the disc's diameter and `intensity` its radiance.
  Each light gets UsdLux's radiance: Cycles emits `energy` as a sun's radiance and `energy / π`
  as a rect or sphere light's, or a point's intensity, each divided by its area where
  `normalize` is on. A SphereLight with `treatAsPoint` emits as the sphere it stands for, `L π
  r²` candela, as orr reads it and render_karma.py renders it. ShadowAPI's `shadow:enable`
  turns a light's shadow off, which the importer doesn't read. ShapingAPI's cone and focus
  become an emission shader that scales the light as hdEmbree shapes one, since the importer
  makes a shaped sphere light a spot of another falloff and narrows a rect light's spread;
- the camera sees domes and distant light discs, as orr's sky pixels do, and not sphere or rect
  lights, which orr's camera rays pass through;
- domes: the importer makes the world's background from a DomeLight's texture and orientation;
  the script sets its strength and, for an untextured dome, its color.

The settings make Cycles render what orr's reference mode does, with nothing that biases it: a
fixed number of samples in every pixel and no adaptive sampling, no denoising, no clamping of
bright samples, no glossy filter, caustics traced, no light threshold, path guiding off, a
1-pixel box pixel filter, 64 bounces of each kind, and dicing (above) at its finest off
screen too.

Cycles renders in linear Rec.2020, orr's working space, the file's working space. The scenes'
colors are linear Rec.709, which the script converts, and it converts each texture but a raw
one from the color space it states to a 32-bit float image in the working space, with Blender's
color configuration, as Cycles would convert it at the file's precision or in half floats. Each
replica is linear, scene-referred radiance in nits, in linear Rec.2020, with Rec.2020
chromaticities and no other header attribute than render_karma.py's `EXR_ATTRIBUTES`: Blender's
own record the time and the file's path. The sidecar records Blender's version and build hash,
and the device's kind, not its name.
"""

import argparse
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

import bpy
import mathutils
import numpy as np
import OpenImageIO as oiio
import PyOpenColorIO as ocio
from pxr import Gf, Sdf, Sdr, Usd, UsdGeom, UsdLux, UsdShade, UsdSkel

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lint_scenes import (
    AUTHORED_SPACE,
    SceneError,
    corner_normals,
    displaces,
    face_normals,
    lint,
    moving,
    shot_state,
    travel,
)
from render_karma import (
    BT2087,
    CRITERIA,
    REC2020,
    check,
    dependencies_digest,
    git,
    pack_exr,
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
IMAGE_FLOAT = "ND_image_float"
IMAGE_VECTOR = "ND_image_vector3"
TRANSFORM2D = "UsdTransform2d"
NORMALIZE = "ND_normalize_vector3"
# MaterialX 1.39's normal maps, and 1.38's, whose `space` may be `object`.
NORMAL_MAPS = {"ND_normalmap_float", "ND_normalmap_vector2", "ND_normalmap"}
NORMAL = "ND_normal_vector3"
TANGENT = "ND_tangent_vector3"
BITANGENT = "ND_bitangent_vector3"
ROTATE3D = "ND_rotate3d_vector3"
# What picks a value by the face a ray meets.
IF_COLOR = "ND_ifgreater_color3"
IF_FLOAT = "ND_ifgreater_float"
FACING_RATIO = "ND_facingratio_float"
PRIMVAR_COLOR = "ND_geompropvalue_color3"
SURFACE = "ND_surface"
HAIR = "ND_chiang_hair_bsdf"
HAIR_ROUGHNESS = "ND_chiang_hair_roughness"
HAIR_COLOR = "ND_chiang_hair_absorption_from_color"
PREVIEW = "UsdPreviewSurface"
UV_TEXTURE = "UsdUVTexture"
PRIMVAR_UV = "UsdPrimvarReader_float2"
UV = "ND_geompropvalue_vector2"
DISPLACE_FLOAT = "ND_displacement_float"
DISPLACE_VECTOR = "ND_displacement_vector3"
# The mesh attribute that holds a polygonal mesh's normals, as orr reads them, at its corners.
NORMAL_ATTRIBUTE = "orr_displacement_normal"
# How finely Cycles dices a displaced mesh or a subdivision surface: quads this many pixels on a
# side, or for a PointInstancer's prototype, which Cycles dices once in its own space for every
# instance, this long in the mesh's space, which is under a pixel wherever a scene puts one.
DICING_PIXELS = 0.25
DICING_LENGTH = 0.002
# Cycles' shape for a scene's curves: round tubes, straight between the control points.
CURVE_SHAPE = "THICK_LINEAR"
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
# UsdUVTexture's wrap modes, as Blender names them.
WRAP_MODES = {"clamp": "EXTEND", "repeat": "REPEAT", "mirror": "MIRROR", "black": "CLIP"}
# Only raw: orr reads a channel of an sRGB file with its curve and without its primaries, where
# converting the file to the working space would mix them.
SOURCE_SPACES = {"raw": "Non-Color"}
# UsdUVTexture's inputs and outputs the script maps; any other authored input fails.
UV_TEXTURE_INPUTS = {"bias", "file", "scale", "sourceColorSpace", "st", "wrapS", "wrapT"}
UV_TEXTURE_OUTPUTS = {"r": "Red", "g": "Green", "b": "Blue"}
# UsdPreviewSurface's inputs the script maps, and the `open_pbr_surface` input each sets, as
# orr's cook maps them (orr_cook's shading.rs); any other authored input fails.
PREVIEW_INPUTS = {
    "diffuseColor": "base_color",
    "roughness": "specular_roughness",
    "metallic": "base_metalness",
    "ior": "specular_ior",
}
# UsdPreviewSurface's defaults for those inputs (its spec, usdPreviewSurface.html).
PREVIEW_DEFAULTS = {
    "diffuseColor": (0.18, 0.18, 0.18),
    "roughness": 0.5,
    "metallic": 0.0,
    "ior": 1.5,
}
# `open_pbr_surface` lengths, which OpenPBR states in centimeters when the input gives no unit,
# as USD inputs don't; Blender takes them in meters.
LENGTHS = {"transmission_depth", "subsurface_radius"}
CENTIMETER = 0.01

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
    # Dicing (DICING_PIXELS), at the pixel size a mesh's modifier sets, as deep as it needs, and
    # as fine off screen as on it.
    "dicing_rate": 1.0,
    "max_subdivisions": 16,
    "offscreen_dicing_scale": 1.0,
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


def assign(owner, name, value):
    """Sets a Blender property and fails where Blender keeps another value, as it clamps one
    outside the property's range."""
    setattr(owner, name, value)
    got = getattr(owner, name)
    if isinstance(value, (bool, str)) or value is None:
        same = got == value
    else:
        same = np.allclose(np.asarray(got, dtype=np.float64), value, rtol=1e-6, atol=0.0)
    if not same:
        fail(f"{owner!r}.{name} is {got!r} where the scene gives {value!r}")
    return got


def world_scale(prim):
    """The uniform scale of the prim's world transform; fails on a non-uniform or sheared one."""
    world = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    linear = np.array([[world[i][j] for j in range(3)] for i in range(3)])
    gram = linear @ linear.T
    square = np.trace(gram) / 3.0
    if not np.allclose(gram, square * np.eye(3), rtol=0.0, atol=1e-6 * square):
        fail(f"{prim.GetPath()}: under a non-uniform scale or a shear")
    return float(np.sqrt(square))


def open_pbr_defaults():
    """`open_pbr_surface`'s inputs and their defaults, from its MaterialX nodedef, which orr
    and Karma take an input the scene doesn't author from."""
    node = Sdr.Registry().GetShaderNodeByIdentifier(OPEN_PBR)
    if node is None:
        fail(f"pxr's shader registry has no {OPEN_PBR}")
    defaults = {}
    for name in node.GetShaderInputNames():
        value = node.GetShaderInput(name).GetDefaultValue()
        if value is not None:
            defaults[name] = value
    return defaults


def socket_name(name):
    """The OpenPBR BSDF node's socket for an `open_pbr_surface` input: `specular_ior` is
    `Specular IOR`."""
    return " ".join("IOR" if w == "ior" else w.capitalize() for w in name.split("_"))


def valued(usd_input):
    """Whether a shader input has a value or a connection, which orr reads it by."""
    return usd_input.HasConnectedSource() or usd_input.GetAttr().HasValue()


def producer(usd_input):
    """The shader whose output an input reads, through node graphs."""
    attrs = usd_input.GetValueProducingAttributes()
    if len(attrs) != 1 or not UsdShade.Output.IsOutput(attrs[0]):
        fail(f"{usd_input.GetAttr().GetPath()}: not connected to one shader output")
    return UsdShade.Shader(attrs[0].GetPrim())


def producer_of(usd_input, kind):
    """The shader whose output an input reads, which must be a `kind`."""
    source = producer(usd_input)
    if source.GetIdAttr().Get() != kind:
        fail(f"{usd_input.GetAttr().GetPath()}: from {source.GetIdAttr().Get()}, not {kind}")
    return source


def ocio_config():
    """The color configuration Blender ships, which references are made in. Blender's color
    management follows $OCIO, so another config there fails: hython, for one, sets it to
    Houdini's."""
    if ocio_config.config is None:
        # system_resource finds directories, not files.
        directory = bpy.utils.system_resource("DATAFILES", path="colormanagement")
        path = Path(directory) / "config.ocio" if directory else None
        if path is None or not path.is_file():
            fail(f"no OCIO config at {path!r}")
        if (other := os.environ.get("OCIO")) and not (
            Path(other).is_file() and Path(other).samefile(path)
        ):
            fail(f"OCIO is {other!r}, not Blender's own config; unset it")
        ocio_config.config = ocio.Config.CreateFromFile(str(path))
    return ocio_config.config


ocio_config.config = None


def read_image(path, what):
    """`path` read by OIIO with its channels as stored, or a failure naming `what`."""
    config = oiio.ImageSpec()
    config.attribute("oiio:UnassociatedAlpha", 1)  # OIIO would premultiply by straight alpha
    buf = oiio.ImageBuf(str(path), 0, 0, config)
    spec = buf.spec()  # opens the file
    if buf.has_error:
        fail(f"{what}: {buf.geterror()}")
    return buf, spec


def float_texture(path, space, what):
    """The texture as a 32-bit float image in the working space. Cycles keeps a texture it
    has to convert at the file's precision, or as half floats for 8-bit files, which moves
    albedos by up to 1e-3, so the script converts it in float with Blender's color
    configuration, and alpha becomes 1, as an `image` node of type color3 drops it. A raw
    texture is loaded as stored, channels and alpha both."""
    buf, spec = read_image(path, what)
    if space == "Non-Color":
        image = bpy.data.images.load(str(path), check_existing=False)  # data: no conversion
        image.colorspace_settings.name = space  # Blender takes an 8-bit file as sRGB
        image.alpha_mode = "CHANNEL_PACKED"  # Cycles would premultiply the channels by alpha
        return image
    pixels = buf.get_pixels(oiio.FLOAT)
    if buf.has_error or pixels is None:
        fail(f"{what}: {buf.geterror()}")
    pixels = np.asarray(pixels, dtype=np.float32).reshape(spec.height, spec.width, -1)
    if pixels.shape[2] < 3:
        pixels = np.repeat(pixels[..., :1], 3, axis=2)  # gray, with or without alpha
    # Blender's rows run bottom up.
    rgb = np.ascontiguousarray(pixels[::-1, :, :3].reshape(-1, 3))
    if space != WORKING_SPACE:
        ocio_config().getProcessor(space, WORKING_SPACE).getDefaultCPUProcessor().applyRGB(rgb)
    rgba = np.ones((rgb.shape[0], 4), dtype=np.float32)
    rgba[:, :3] = rgb
    image = bpy.data.images.new(
        f"{path.name} {WORKING_SPACE}", spec.width, spec.height, alpha=True, float_buffer=True
    )
    image.colorspace_settings.name = WORKING_SPACE
    image.pixels.foreach_set(rgba.ravel())
    return image


def stored_as(image):
    """How Cycles holds `image`, for the render key: its color space, and whether its
    channels are kept apart from alpha."""
    if image.alpha_mode == "CHANNEL_PACKED":
        return f"{image.colorspace_settings.name}, channel packed"
    return image.colorspace_settings.name


def image_node(tree, shader, images, scene_dir, data=False):
    """An Image Texture node for an `image` shader, and what it maps, for the render key. A
    `data` image is read unconverted whatever color space it has, as MaterialX manages color
    only for color types."""
    inputs = {i.GetBaseName(): i for i in shader.GetInputs() if valued(i)}
    extra = set(inputs) - IMAGE_INPUTS
    if extra:
        fail(f"{shader.GetPath()}: inputs {sorted(extra)}, which the script doesn't map")
    if "file" not in inputs:
        fail(f"{shader.GetPath()}: no file")
    file_attr = inputs["file"].GetAttr()
    asset = file_attr.Get()
    space = file_attr.GetColorSpace() or Usd.ColorSpaceAPI.ComputeColorSpaceName(file_attr, None)
    if data:
        space = "raw"
    if space not in TEXTURE_SPACES:
        fail(f"{file_attr.GetPath()}: color space {space!r}, which the script doesn't map")
    path = Path(asset.resolvedPath)
    if not path.is_file():
        fail(f"{file_attr.GetPath()}: {asset.path} doesn't resolve")
    # MaterialX reads a file's channels as they are and zero past them, so a color3 image of a
    # gray file is red, where Blender repeats the gray.
    if not data and read_image(path, file_attr.GetPath())[1].nchannels < 3:
        fail(f"{file_attr.GetPath()}: a color3 image of a file with fewer than 3 channels")

    def token(name, default, table):
        value = inputs[name].Get() if name in inputs else default
        if value not in table:
            fail(f"{shader.GetPath()}: {name} {value!r}, which the script doesn't map")
        return table[value]

    filtering = token("filtertype", "linear", FILTERS)
    u, v = (token(n, "periodic", ADDRESS_MODES) for n in ("uaddressmode", "vaddressmode"))
    if u != v:
        fail(f"{shader.GetPath()}: address modes {u} and {v}; Blender's image has one")
    coordinates, uv = None, None
    if "texcoord" in inputs:
        coordinates, uv = texcoord(tree, inputs["texcoord"])

    # One image per file and color space, as Blender's image has one.
    key = (str(path), TEXTURE_SPACES[space])
    if key not in images:
        images[key] = float_texture(path, TEXTURE_SPACES[space], file_attr.GetPath())
    node = tree.nodes.new("ShaderNodeTexImage")
    node.image = images[key]
    node.interpolation = filtering
    node.extension = u
    if coordinates is not None:
        tree.links.new(coordinates, node.inputs["Vector"])
    try:
        name = path.relative_to(scene_dir).as_posix()
    except ValueError:
        name = path.name
    return node, {
        "file": name,
        "color_space": TEXTURE_SPACES[space],
        "stored_as": stored_as(images[key]),
        "interpolation": filtering,
        "extension": u,
        "uv": uv,
    }


def authored_inputs(shader, allowed):
    """The shader's inputs with a value or a connection, by name; fails on one not in
    `allowed`, which the script doesn't map."""
    inputs = {i.GetBaseName(): i for i in shader.GetInputs() if valued(i)}
    extra = set(inputs) - set(allowed)
    if extra:
        fail(f"{shader.GetPath()}: inputs {sorted(extra)}, which the script doesn't map")
    return inputs


def value_of(shader, name, default):
    """Input `name` of `shader` as a value, or `default`, its nodedef's, where it has none;
    fails where it's connected."""
    usd_input = shader.GetInput(name)
    if usd_input and usd_input.HasConnectedSource():
        fail(f"{usd_input.GetAttr().GetPath()}: connected, which the script doesn't map")
    if usd_input and usd_input.GetAttr().HasValue():
        return usd_input.Get()
    return default


def uv_set(index, what):
    """The primvar of MaterialX's uv set `index`: `st`, or the scene header's `uv1`."""
    names = ["st", *([OrrImport.uv1] if OrrImport.uv1 else [])]
    if index not in range(len(names)):
        fail(f"{what}: uv set {index}, which the scene's header doesn't name")
    return names[int(index)]


def rotated_uv(tree, uv, degrees):
    """`uv` turned counterclockwise about the origin by `degrees`."""
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    combine = tree.nodes.new("ShaderNodeCombineXYZ")
    tree.links.new(math_node(tree, "DOT_PRODUCT", uv, (c, -s, 0.0)), combine.inputs["X"])
    tree.links.new(math_node(tree, "DOT_PRODUCT", uv, (s, c, 0.0)), combine.inputs["Y"])
    return combine.outputs["Vector"]


def texcoord(tree, usd_input):
    """The UV Map node a MaterialX image reads its coordinates from, for its `texcoord` input,
    a `geompropvalue` of a uv set, and the set."""
    source = producer_of(usd_input, UV)
    names = authored_inputs(source, {"geomprop"})
    if "geomprop" not in names:
        fail(f"{source.GetPath()}: no geomprop")
    node = tree.nodes.new("ShaderNodeUVMap")
    node.uv_map = names["geomprop"].Get()
    return node.outputs["UV"], node.uv_map


def past_normalize(usd_input):
    """The shader an input reads, past `normalize` nodes, which keep a vector's direction."""
    source = producer(usd_input)
    while source.GetIdAttr().Get() == NORMALIZE:
        inner = source.GetInput("in")
        if not inner or not inner.HasConnectedSource():
            fail(f"{source.GetPath()}: normalizes no connection")
        source = producer(inner)
    return source


def frame_set(normalmap, name, kind):
    """The uv set of the `kind` node (tangent or bitangent) on `normalmap`'s input `name`; set
    0, the default geometric property's, where it has none."""
    usd_input = normalmap.GetInput(name)
    if not usd_input or not valued(usd_input):
        return 0
    node = past_normalize(usd_input)
    if node.GetIdAttr().Get() != kind:
        fail(f"{usd_input.GetAttr().GetPath()}: not a {kind}")
    authored_inputs(node, {"space", "index"})
    return value_of(node, "index", 0)


def normal_map(tree, shader, images, scene_dir):
    """A Normal Map node for a `normalmap` shader, whose `in` is an image read as data, and what
    it maps. Cycles decodes `2 in - 1` as MaterialX does, in the mesh's MikkTSpace frame of the
    uv set the tangent and bitangent nodes name, or with a 1.38 `space` of `object`, in the
    object's space."""
    kind = shader.GetIdAttr().Get()
    allowed = {"in", "scale", "tangent", "bitangent"} | (
        {"space"} if kind == "ND_normalmap" else set()
    )
    inputs = authored_inputs(shader, allowed)
    space = value_of(shader, "space", "tangent")
    # Cycles' strength blends toward the surface's normal, where MaterialX's scale stretches the
    # map's tangent components: they agree at 1 alone.
    if not np.allclose(value_of(shader, "scale", 1.0), 1.0):
        fail(f"{shader.GetPath()}: a scale other than 1, which Cycles' strength isn't")
    if "in" not in inputs:
        fail(f"{shader.GetPath()}: no in")
    image = producer_of(inputs["in"], IMAGE_VECTOR)
    node, texture = image_node(tree, image, images, scene_dir, data=True)
    mapped = tree.nodes.new("ShaderNodeNormalMap")
    record = {"space": space, "texture": texture}
    if space == "object":
        if {"tangent", "bitangent"} & set(inputs):
            fail(f"{shader.GetPath()}: an object space map with a tangent frame")
        mapped.space = "OBJECT"
    elif space == "tangent":
        sets = {frame_set(shader, "tangent", TANGENT), frame_set(shader, "bitangent", BITANGENT)}
        if len(sets) != 1:
            fail(f"{shader.GetPath()}: its tangent and bitangent follow uv sets {sorted(sets)}")
        mapped.space = "TANGENT"
        mapped.uv_map = record["uv"] = uv_set(sets.pop(), shader.GetPath())
    else:
        fail(f"{shader.GetPath()}: space {space!r}, not tangent or object")
    tree.links.new(node.outputs["Color"], mapped.inputs["Color"])
    return mapped.outputs["Normal"], record


def uv_tangent(tree, uv):
    """The mesh's MikkTSpace tangent of uv set `uv`, as MaterialX's `tangent` node and
    OpenPBR's default `Tworld` read it."""
    node = tree.nodes.new("ShaderNodeTangent")
    node.direction_type = "UV_MAP"
    node.uv_map = uv
    return node.outputs["Tangent"]


def tangent(tree, usd_input):
    """The socket of a `geometry_tangent` or `geometry_coat_tangent` input, and what it maps:
    a world space `tangent` node, or a `rotate3d` of one about the world space `normal`, by a
    multiple of 90 degrees. Rotating `in` by `amount`, MaterialX's `rotate3d` turns it
    clockwise seen from the axis's tip, so its angle about the axis is `-amount`."""
    source = past_normalize(usd_input)
    kind = source.GetIdAttr().Get()
    if kind == TANGENT:
        authored_inputs(source, {"space", "index"})
        if value_of(source, "space", "object") != "world":
            fail(f"{source.GetPath()}: not in world space, which OpenPBR's tangent is")
        uv = uv_set(value_of(source, "index", 0), source.GetPath())
        return uv_tangent(tree, uv), {"uv": uv}
    if kind != ROTATE3D:
        fail(f"{source.GetPath()}: a tangent from {kind}, not {TANGENT} or {ROTATE3D}")
    inputs = authored_inputs(source, {"in", "amount", "axis"})
    amount = value_of(source, "amount", 0.0)
    if amount % 90.0:
        fail(f"{source.GetPath()}: turns by {amount}, not a multiple of 90 degrees")
    if "axis" not in inputs or "in" not in inputs:
        fail(f"{source.GetPath()}: no axis or no in")
    axis = past_normalize(inputs["axis"])
    if axis.GetIdAttr().Get() != NORMAL or value_of(axis, "space", "object") != "world":
        fail(f"{source.GetPath()}: turns about an axis other than the world space normal")
    authored_inputs(axis, {"space"})
    turned, record = tangent(tree, inputs["in"])
    if "rotate3d" in record:
        fail(f"{source.GetPath()}: turns a turned tangent")
    rotate = tree.nodes.new("ShaderNodeVectorRotate")
    rotate.rotation_type = "AXIS_ANGLE"
    tree.links.new(turned, rotate.inputs["Vector"])
    tree.links.new(tree.nodes.new("ShaderNodeNewGeometry").outputs["Normal"], rotate.inputs["Axis"])
    rotate.inputs["Angle"].default_value = -math.radians(amount)
    return rotate.outputs["Vector"], {**record, "rotate3d": amount}


def primvar_color(tree, shader):
    """An Attribute node for a `geompropvalue` of a color3 primvar, and its record. The importer
    converts the primvar to the working space ([`check_colors`])."""
    inputs = authored_inputs(shader, {"geomprop"})
    if "geomprop" not in inputs:
        fail(f"{shader.GetPath()}: no geomprop")
    node = tree.nodes.new("ShaderNodeAttribute")
    node.attribute_type = "GEOMETRY"
    node.attribute_name = inputs["geomprop"].Get()
    OrrImport.colors.add(node.attribute_name)
    return node.outputs["Color"], {"primvar": node.attribute_name}


def surface_node(bl_material, kind):
    """Empties `bl_material`'s node tree and gives it a BSDF node of type `kind` as its surface."""
    if bl_material.node_tree is None:
        bl_material.use_nodes = True
    tree = bl_material.node_tree
    tree.nodes.clear()
    bsdf = tree.nodes.new(kind)
    out = tree.nodes.new("ShaderNodeOutputMaterial")
    out.target = "ALL"
    tree.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return tree, bsdf


def set_color(socket, rgb):
    """Gives a color socket the value `rgb`, and returns what it set."""
    return list(assign(socket, "default_value", (*rgb, 1.0)))[:3]


def channel(tree, color, name):
    """A Separate Color node's `name` channel of the `color` output."""
    split = tree.nodes.new("ShaderNodeSeparateColor")
    tree.links.new(color, split.inputs["Color"])
    return split.outputs[name]


def by_face(tree, source):
    """The output that is `source`'s, an `ifgreater` that compares a `facingratio` with 0: its
    `in1` on a surface's front and its `in2` on the back. Also returns what it set."""
    what = source.GetPath()
    ratio = producer_of(source.GetInput("value1"), FACING_RATIO)
    authored_inputs(ratio, {"faceforward"})
    if value_of(ratio, "faceforward", True):
        fail(f"{ratio.GetPath()}: faces forward, which tells no face from the other")
    authored_inputs(source, {"value1", "value2", "in1", "in2"})
    if value_of(source, "value2", 0.0) != 0.0:
        fail(f"{what}: compares a facingratio with other than 0, which picks by view")
    node = tree.nodes.new("ShaderNodeMix")
    kind = "Color" if source.GetIdAttr().Get() == IF_COLOR else "Float"
    node.data_type = "RGBA" if kind == "Color" else "FLOAT"
    sockets = {s.identifier: s for s in [*node.inputs, *node.outputs]}
    tree.links.new(
        tree.nodes.new("ShaderNodeNewGeometry").outputs["Backfacing"], sockets["Factor_Float"]
    )
    mapped = {}
    for name, side, socket in (("in1", "front", "A"), ("in2", "back", "B")):
        value, socket = value_of(source, name, None), sockets[f"{socket}_{kind}"]
        if value is None:
            fail(f"{what}: no {name}")
        if kind == "Color":
            mapped[side] = set_color(socket, working_color(source.GetInput(name).GetAttr()))
        else:
            mapped[side] = assign(socket, "default_value", float(value))
    return sockets[f"Result_{kind}"], mapped


def open_pbr_material(bl_material, shader, defaults, images, scene_dir):
    """Makes `bl_material` an OpenPBR BSDF with the shader's inputs, and the nodedef's
    `defaults` for those it doesn't author, and returns what it set."""
    tree, bsdf = surface_node(bl_material, "ShaderNodeBsdfOpenPBR")
    authored = {i.GetBaseName(): i for i in shader.GetInputs()}
    mapped = {}

    def anisotropic(layer):
        usd_input = authored.get(f"{layer}_roughness_anisotropy")
        return (
            usd_input is not None
            and valued(usd_input)
            and (usd_input.HasConnectedSource() or usd_input.Get() != 0.0)
        )

    # The geometric inputs' defaults are geometric properties, which the nodedef gives no value.
    geometric = {
        "geometry_normal",
        "geometry_coat_normal",
        "geometry_tangent",
        "geometry_coat_tangent",
    }
    for name in sorted(set(defaults) | set(authored) | geometric):
        what = authored[name].GetAttr().GetPath() if name in authored else f"{OPEN_PBR}.{name}"
        socket = bsdf.inputs.get(socket_name(name))
        if socket is None:
            fail(f"{what}: the OpenPBR BSDF node has no socket {socket_name(name)!r}")
        usd_input = authored.get(name)
        if usd_input is not None and not valued(usd_input):
            usd_input = None  # declared without a value: the default, as orr reads it
        if socket.type == "VECTOR":
            if name in ("geometry_normal", "geometry_coat_normal"):
                if usd_input is None:
                    continue  # the node's default reads the shading normal, as Nworld is
                source = past_normalize(usd_input)
                if source.GetIdAttr().Get() not in NORMAL_MAPS:
                    fail(f"{what}: from {source.GetIdAttr().Get()}, not a normalmap")
                out, mapped[socket.name] = normal_map(tree, source, images, scene_dir)
            elif name in ("geometry_tangent", "geometry_coat_tangent"):
                if usd_input is None:
                    # Tworld, the nodedef's default, where the layer reads a tangent: Cycles'
                    # own default is radial about the object's axis.
                    if not anisotropic("specular" if name == "geometry_tangent" else "coat"):
                        continue
                    out, mapped[socket.name] = uv_tangent(tree, "st"), {"uv": "st"}
                else:
                    out, mapped[socket.name] = tangent(tree, usd_input)
            else:
                fail(f"{what}: a vector input the script doesn't map")
            tree.links.new(out, socket)
            continue
        if usd_input is not None and usd_input.HasConnectedSource():
            source = producer(usd_input)
            if source.GetIdAttr().Get() == PRIMVAR_COLOR and socket.type == "RGBA":
                out, mapped[socket.name] = primvar_color(tree, source)
                tree.links.new(out, socket)
                continue
            if source.GetIdAttr().Get() == {"RGBA": IF_COLOR, "VALUE": IF_FLOAT}.get(socket.type):
                if name in LENGTHS or name.startswith("emission"):
                    fail(f"{what}: a length or emission by face, which the script doesn't map")
                out, mapped[socket.name] = by_face(tree, source)
                tree.links.new(out, socket)
                continue
            # A float image reads the file's first channel, as MaterialX's image does.
            image = {"RGBA": IMAGE, "VALUE": IMAGE_FLOAT}.get(socket.type)
            if image is None:
                fail(f"{what}: connected, where the {socket.type} socket takes no texture")
            if source.GetIdAttr().Get() != image:
                fail(f"{what}: connected to {source.GetIdAttr().Get()}, not {image}")
            if image == IMAGE_FLOAT and name in LENGTHS:
                fail(f"{what}: a textured length, which the script doesn't scale")
            data = image == IMAGE_FLOAT
            node, mapped[socket.name] = image_node(tree, source, images, scene_dir, data)
            color = node.outputs["Color"]
            tree.links.new(color if image == IMAGE else channel(tree, color, "Red"), socket)
            continue
        if usd_input is None and name not in defaults:
            fail(f"{what}: no value, and the nodedef gives no default")
        if usd_input is not None:
            value = usd_input.GetAttr().Get()
            color = usd_input.GetAttr().GetTypeName().role == "Color"
        else:
            value, color = defaults[name], socket.type == "RGBA"
        if socket.type == "RGBA":
            if not color:
                fail(f"{what}: not a color, for the color socket {socket.name!r}")
            # Unauthored defaults go in as they are, as orr takes them in its working space;
            # the only one that isn't gray is subsurface_radius_scale.
            rgb = working_color(usd_input.GetAttr()) if usd_input is not None else list(value)
            mapped[socket.name] = set_color(socket, rgb)
            continue
        if color or not isinstance(value, (bool, int, float)):
            fail(f"{what}: {value!r}, not a scalar, for the {socket.type} socket {socket.name!r}")
        if socket.type == "BOOLEAN":
            mapped[socket.name] = assign(socket, "default_value", bool(value))
        elif socket.type == "VALUE":
            scale = CENTIMETER if name in LENGTHS else 1.0
            mapped[socket.name] = assign(socket, "default_value", float(value) * scale)
        else:
            fail(f"{what}: a {socket.type} socket, which the script doesn't set")
    luminance = bsdf.inputs[socket_name("emission_luminance")]
    thin = bsdf.inputs[socket_name("geometry_thin_walled")].default_value
    if not thin and (luminance.is_linked or luminance.default_value != 0.0):
        # Cycles' emission leaves both sides; a surface that isn't thin-walled bounds an
        # interior, whose side emits nothing.
        backfacing = tree.nodes.new("ShaderNodeNewGeometry").outputs["Backfacing"]
        front = math_node(tree, "SUBTRACT", 1.0, backfacing, vector=False)
        source = luminance.links[0].from_socket if luminance.is_linked else luminance.default_value
        tree.links.new(math_node(tree, "MULTIPLY", source, front, vector=False), luminance)
        mapped["front_emission"] = True
    return mapped


def hair_material(bl_material, shader, defaults, images, scene_dir):
    """Makes `bl_material` a Principled Hair BSDF of Chiang et al.'s model from a MaterialX
    `surface` whose `bsdf` is a `chiang_hair_bsdf`, and returns what it set. That node's own fits
    of the lobes' widths and of the absorption are `chiang_hair_roughness`'s and
    `chiang_hair_absorption_from_color`'s, so the scene states both, with one azimuthal roughness."""
    surface = authored_inputs(shader, {"bsdf"})
    if "bsdf" not in surface:
        fail(f"{shader.GetPath()}: no bsdf")
    strand = producer_of(surface["bsdf"], HAIR)
    lobes = ("roughness_R", "roughness_TT", "roughness_TRT")
    inputs = authored_inputs(strand, {"absorption_coefficient", "cuticle_angle", "ior", *lobes})

    def source(name, kind, output):
        """The `kind` shader whose `output` the strand's input `name` reads."""
        if name not in inputs:
            fail(f"{strand.GetPath()}: no {name}")
        found = producer_of(inputs[name], kind)
        if inputs[name].GetValueProducingAttributes()[0].GetBaseName() != output:
            fail(f"{inputs[name].GetAttr().GetPath()}: not {output} of the {kind}")
        return found

    widths = {w.GetPath(): w for w in (source(n, HAIR_ROUGHNESS, n) for n in lobes)}
    if len(widths) != 1:
        fail(f"{strand.GetPath()}: its lobes' roughness from several shaders")
    (width,) = widths.values()
    authored_inputs(width, {"longitudinal", "azimuthal"})
    longitudinal = value_of(width, "longitudinal", 0.1)
    azimuthal = value_of(width, "azimuthal", 0.2)
    absorption = source("absorption_coefficient", HAIR_COLOR, "absorption")
    color = authored_inputs(absorption, {"color", "azimuthal_roughness"}).get("color")
    if color is None:
        fail(f"{absorption.GetPath()}: no color")
    if value_of(absorption, "azimuthal_roughness", 0.2) != azimuthal:
        fail(f"{absorption.GetPath()}: its azimuthal_roughness isn't the lobes' {azimuthal}")

    tree, node = surface_node(bl_material, "ShaderNodeBsdfHairPrincipled")
    mapped = {
        "model": assign(node, "model", "CHIANG"),
        "parametrization": assign(node, "parametrization", "COLOR"),
    }
    values = {
        "Roughness": longitudinal,
        "Radial Roughness": azimuthal,
        # No smoother in the reflected lobe than in the others.
        "Coat": 0.0,
        "IOR": value_of(strand, "ior", 1.55),
        # The angle runs over 0..1 for half a turn, no tilt in its middle.
        "Offset": (value_of(strand, "cuticle_angle", 0.5) - 0.5) * math.pi,
        "Random Roughness": 0.0,
    }
    for name, value in values.items():
        mapped[name] = assign(node.inputs[name], "default_value", value)
    socket = node.inputs["Color"]
    if color.HasConnectedSource():
        out, mapped["Color"] = primvar_color(tree, producer_of(color, PRIMVAR_COLOR))
        tree.links.new(out, socket)
    else:
        mapped["Color"] = set_color(socket, working_color(color.GetAttr()))
    return mapped


def uv_texture_node(tree, shader, images, scene_dir):
    """An Image Texture node for a `UsdUVTexture`, and what it maps, for the render key."""
    inputs = {i.GetBaseName(): i for i in shader.GetInputs() if valued(i)}
    extra = set(inputs) - UV_TEXTURE_INPUTS
    if extra:
        fail(f"{shader.GetPath()}: inputs {sorted(extra)}, which the script doesn't map")
    if "file" not in inputs:
        fail(f"{shader.GetPath()}: no file")
    file_attr = inputs["file"].GetAttr()
    path = Path(file_attr.Get().resolvedPath)
    if not path.is_file():
        fail(f"{file_attr.GetPath()}: {file_attr.Get().path} doesn't resolve")

    def token(name, table):
        value = inputs[name].Get() if name in inputs else None
        if value not in table:
            fail(f"{shader.GetPath()}: {name} {value!r}, which the script doesn't map")
        return table[value]

    space = token("sourceColorSpace", SOURCE_SPACES)
    u, v = token("wrapS", WRAP_MODES), token("wrapT", WRAP_MODES)
    if u != v:
        fail(f"{shader.GetPath()}: wrap modes {u} and {v}; Blender's image has one")
    if "st" not in inputs:
        fail(f"{shader.GetPath()}: no st, whose default (0, 0) reads one texel")
    source = producer(inputs["st"])
    transform = None
    if source.GetIdAttr().Get() == TRANSFORM2D:
        names = authored_inputs(source, {"in", "scale", "rotation", "translation"})
        if "in" not in names:
            fail(f"{source.GetPath()}: no in")
        transform = {
            "scale": list(value_of(source, "scale", (1.0, 1.0))),
            "rotation": value_of(source, "rotation", 0.0),
            "translation": list(value_of(source, "translation", (0.0, 0.0))),
        }
        source = producer(names["in"])
    names = {i.GetBaseName(): i for i in source.GetInputs() if valued(i)}
    if source.GetIdAttr().Get() != PRIMVAR_UV or set(names) != {"varname"}:
        fail(f"{source.GetPath()}: not a {PRIMVAR_UV} with only a varname")
    uv = names["varname"].Get()
    # UsdUVTexture's fallbacks: each output is its channel as stored.
    scale, bias = (
        [float(v) for v in inputs[n].Get()] if n in inputs else [k] * 4
        for n, k in (("scale", 1.0), ("bias", 0.0))
    )
    key = (str(path), space)
    if key not in images:
        images[key] = float_texture(path, space, file_attr.GetPath())
    node = tree.nodes.new("ShaderNodeTexImage")
    node.image = images[key]
    node.interpolation = "Linear"
    node.extension = u
    uv_node = tree.nodes.new("ShaderNodeUVMap")
    uv_node.uv_map = uv
    coordinates = uv_node.outputs["UV"]
    if transform is not None:
        # UsdTransform2d scales, then turns counterclockwise, then translates.
        scaled = math_node(tree, "MULTIPLY", coordinates, (*transform["scale"], 1.0))
        turned = rotated_uv(tree, scaled, transform["rotation"])
        coordinates = math_node(tree, "ADD", turned, (*transform["translation"], 0.0))
    tree.links.new(coordinates, node.inputs["Vector"])
    try:
        name = path.relative_to(scene_dir).as_posix()
    except ValueError:
        name = path.name
    return node, {
        "transform": transform,
        "file": name,
        "color_space": space,
        "stored_as": stored_as(images[key]),
        "interpolation": node.interpolation,
        "extension": u,
        "uv": uv,
        "scale": scale,
        "bias": bias,
    }


def uv_texture_channel(tree, usd_input, images, scene_dir):
    """The socket of a `UsdPreviewSurface` scalar input connected to a `UsdUVTexture`'s output
    r, g or b: `scale * t + bias` of its file's channel, as UsdUVTexture defines its outputs; and
    what it maps."""
    source = producer(usd_input)
    out = usd_input.GetValueProducingAttributes()[0].GetBaseName()
    if source.GetIdAttr().Get() != UV_TEXTURE or out not in UV_TEXTURE_OUTPUTS:
        fail(f"{usd_input.GetAttr().GetPath()}: not a channel r, g or b of a {UV_TEXTURE}")
    node, texture = uv_texture_node(tree, source, images, scene_dir)
    value = channel(tree, node.outputs["Color"], UV_TEXTURE_OUTPUTS[out])
    c = "rgb".index(out)
    if texture["scale"][c] != 1.0 or texture["bias"][c] != 0.0:
        value = math_node(
            tree, "MULTIPLY_ADD", value, texture["scale"][c], texture["bias"][c], vector=False
        )
    return value, {"texture": texture, "channel": out}


def preview_material(bl_material, shader, defaults, images, scene_dir):
    """Makes `bl_material` an OpenPBR BSDF from a `UsdPreviewSurface`, as orr's cook maps one,
    and returns what it set: its inputs in PREVIEW_INPUTS set their `open_pbr_surface` inputs,
    and an `opacityThreshold` above 0 alpha-tests `opacity`, which is a value or a channel of a
    `UsdUVTexture`, as a presence of 1 where it reaches the threshold and 0 below. The rest take
    the nodedef's defaults, as orr's do."""
    tree, bsdf = surface_node(bl_material, "ShaderNodeBsdfOpenPBR")
    authored = {i.GetBaseName(): i for i in shader.GetInputs() if valued(i)}
    workflow = authored.pop("useSpecularWorkflow", None)
    if workflow is not None and workflow.Get():
        fail(f"{workflow.GetAttr().GetPath()}: the specular workflow, which the script skips")
    authored.pop("displacement", None)  # displacement() maps it
    opacity = authored.pop("opacity", None)
    threshold = authored.pop("opacityThreshold", None)
    extra = set(authored) - set(PREVIEW_INPUTS)
    if extra:
        fail(f"{shader.GetPath()}: inputs {sorted(extra)}, which the script doesn't map")
    # orr's cook turns coat darkening off for a UsdPreviewSurface, whose coat doesn't darken.
    values = dict(defaults, coat_darkening=0.0)
    for name, target in PREVIEW_INPUTS.items():
        if name not in authored:
            # The spec's default; diffuseColor's is gray, the same in every working space.
            values[target] = PREVIEW_DEFAULTS[name]
        elif authored[name].HasConnectedSource():
            fail(f"{authored[name].GetAttr().GetPath()}: connected, which the script doesn't map")
        elif name == "diffuseColor":
            values[target] = tuple(working_color(authored[name].GetAttr()))
        else:
            values[target] = authored[name].Get()
    mapped = {}
    for name in sorted(values):
        socket = bsdf.inputs.get(socket_name(name))
        if socket is None:
            fail(f"{PREVIEW} {name}: the OpenPBR node has no socket {socket_name(name)!r}")
        value = values[name]
        if socket.type == "VECTOR":
            continue
        if socket.type == "RGBA":
            mapped[socket.name] = set_color(socket, value)
        elif socket.type == "BOOLEAN":
            mapped[socket.name] = assign(socket, "default_value", bool(value))
        else:
            scale = CENTIMETER if name in LENGTHS else 1.0
            mapped[socket.name] = assign(socket, "default_value", float(value) * scale)
    if threshold is not None and threshold.HasConnectedSource():
        fail(f"{threshold.GetAttr().GetPath()}: connected, which the script doesn't map")
    cutoff = threshold.Get() if threshold is not None else 0.0
    if opacity is None:
        return mapped
    if not cutoff > 0.0:
        fail(f"{opacity.GetAttr().GetPath()}: opacity without a threshold, which the script skips")
    socket = bsdf.inputs["Geometry Opacity"]
    if opacity.HasConnectedSource():
        value, mapped["opacity"] = uv_texture_channel(tree, opacity, images, scene_dir)
    else:
        constant = tree.nodes.new("ShaderNodeValue")
        constant.outputs[0].default_value = opacity.Get()
        value = constant.outputs[0]
        mapped["opacity"] = opacity.Get()
    # Present where opacity reaches the threshold: 1 - (opacity < threshold).
    below = tree.nodes.new("ShaderNodeMath")
    below.operation = "LESS_THAN"
    tree.links.new(value, below.inputs[0])
    below.inputs[1].default_value = cutoff
    present = tree.nodes.new("ShaderNodeMath")
    present.operation = "SUBTRACT"
    present.inputs[0].default_value = 1.0
    tree.links.new(below.outputs[0], present.inputs[1])
    tree.links.new(present.outputs[0], socket)
    mapped["opacity_threshold"] = cutoff
    return mapped


def math_node(tree, operation, *inputs, vector=True):
    """The output of a Vector Math node, or a Math node, doing `operation` on `inputs`, each a
    socket or a value. A vector SCALE takes a vector and the scale."""
    node = tree.nodes.new("ShaderNodeVectorMath" if vector else "ShaderNodeMath")
    node.operation = operation
    slots = (
        [node.inputs[0], node.inputs["Scale"]] if vector and operation == "SCALE" else node.inputs
    )
    for slot, value in zip(slots, inputs, strict=False):
        if isinstance(value, bpy.types.NodeSocket):
            tree.links.new(value, slot)
        else:
            slot.default_value = value
    return node.outputs[
        "Value" if not vector or operation in ("DOT_PRODUCT", "LENGTH") else "Vector"
    ]


def object_vector(tree, socket, kind):
    """`socket`, a world space vector or normal (`kind` VECTOR or NORMAL), in the object's space."""
    node = tree.nodes.new("ShaderNodeVectorTransform")
    node.vector_type = kind
    node.convert_from = "WORLD"
    node.convert_to = "OBJECT"
    tree.links.new(socket, node.inputs["Vector"])
    return node.outputs["Vector"]


def displacement_normal(tree):
    """The unit normal a point displaces along, in the object's space: a polygonal mesh's normal
    as orr reads it, which set_mesh writes in NORMAL_ATTRIBUTE, or for a mesh without one, a
    subdivision surface, the limit normal Cycles dices it with."""
    attribute = tree.nodes.new("ShaderNodeAttribute")
    attribute.attribute_type = "GEOMETRY"
    attribute.attribute_name = NORMAL_ATTRIBUTE
    read = attribute.outputs["Vector"]
    limit = object_vector(tree, tree.nodes.new("ShaderNodeNewGeometry").outputs["Normal"], "NORMAL")
    # The attribute reads 0 on a mesh without it; a normal is longer than 0.5 anywhere.
    has = math_node(tree, "GREATER_THAN", math_node(tree, "LENGTH", read), 0.5, vector=False)
    lacks = math_node(tree, "SUBTRACT", 1.0, has, vector=False)
    both = math_node(
        tree, "ADD", math_node(tree, "SCALE", read, has), math_node(tree, "SCALE", limit, lacks)
    )
    return math_node(tree, "NORMALIZE", both)


def displacement(bl_material, prim, images, scene_dir):
    """Gives `bl_material` the material's displacement, as the module's doc says, and returns
    what it set; None where the material doesn't displace."""
    material = UsdShade.Material(prim)
    if not displaces(material):
        return None
    source, _, _ = material.ComputeDisplacementSource("mtlx")
    if not source:  # a UsdPreviewSurface's, which orr reads from the surface either way
        source, _, _ = material.ComputeSurfaceSource("mtlx")
    kind = source.GetIdAttr().Get()
    tree = bl_material.node_tree
    mapped = {"shader": kind}
    if kind == PREVIEW:
        scale, usd_input = 1.0, source.GetInput("displacement")
    elif kind in (DISPLACE_FLOAT, DISPLACE_VECTOR):
        inputs = {i.GetBaseName(): i for i in source.GetInputs() if valued(i)}
        if extra := set(inputs) - {"displacement", "scale"}:
            fail(f"{source.GetPath()}: inputs {sorted(extra)}, which the script doesn't map")
        # The nodedef's default scale, 1.
        scale = mapped["scale"] = float(inputs["scale"].Get()) if "scale" in inputs else 1.0
        usd_input = inputs["displacement"]
    else:
        fail(f"{source.GetPath()}: a displacement of {kind}, which the script doesn't map")
    vector = kind == DISPLACE_VECTOR
    # The displacement before its scale: a value, a UsdUVTexture channel or an image's channels.
    if not usd_input.HasConnectedSource():
        values = mapped["displacement"] = [float(v) for v in np.atleast_1d(usd_input.Get())]
    elif kind == PREVIEW:
        value, record = uv_texture_channel(tree, usd_input, images, scene_dir)
        mapped.update(record)
        values = [value]
    else:
        texture = producer(usd_input)
        node, mapped["texture"] = image_node(tree, texture, images, scene_dir, data=True)
        names = ("Red", "Green", "Blue") if vector else ("Red",)
        values = [channel(tree, node.outputs["Color"], c) for c in names]
    move = tree.nodes.new("ShaderNodeVectorDisplacement")
    move.inputs["Midlevel"].default_value = 0.0
    if vector:
        # MaterialX's (dPdu, dPdv, N) is Cycles' tangent space's (x, z, y).
        move.space = "TANGENT"
        move.inputs["Scale"].default_value = scale
        offset = tree.nodes.new("ShaderNodeCombineXYZ")
        for value, axis in zip(values, ("X", "Z", "Y"), strict=True):
            if isinstance(value, bpy.types.NodeSocket):
                tree.links.new(value, offset.inputs[axis])
            else:
                offset.inputs[axis].default_value = value
        offset = offset.outputs["Vector"]
    else:
        # Along the normal orr moves the point along, in the object's space.
        move.space = "OBJECT"
        move.inputs["Scale"].default_value = 1.0
        height = math_node(tree, "MULTIPLY", values[0], scale, vector=False)
        offset = math_node(tree, "SCALE", displacement_normal(tree), height)
    tree.links.new(offset, move.inputs["Vector"])
    out = next(n for n in tree.nodes if n.type == "OUTPUT_MATERIAL")
    tree.links.new(move.outputs["Displacement"], out.inputs["Displacement"])
    mapped["method"] = assign(bl_material, "displacement_method", "DISPLACEMENT")
    mapped["space"] = move.space
    return mapped


def shaping(obj, prim):
    """Gives the light an emission shader that scales it as UsdLux's ShapingAPI does, and
    returns what it set. hdEmbree, the reference implementation
    UsdLux's overview names, scales each sample's emission by the angle θ between the direction
    from the sampled point on the light to the lit point and the light's -Z axis: by
    `lerp(|cos θ|^focus, focusTint, 1)` where `focus` is above 0, and by
    `1 - smoothstep(θ, cone (1 - softness), cone)`, a step at the cone where the two meet. In
    Cycles' light shader that direction is Incoming, which points back along the ray, toward
    the lit point it left."""
    api = UsdLux.ShapingAPI(prim)
    cone = math.radians(api.GetShapingConeAngleAttr().Get())
    softness = min(max(api.GetShapingConeSoftnessAttr().Get(), 0.0), 1.0)
    focus = api.GetShapingFocusAttr().Get()
    tint = working_color(api.GetShapingFocusTintAttr())
    for attr in ("inputs:shaping:ies:file", "inputs:shaping:ies:angleScale"):
        if prim.GetAttribute(attr).HasAuthoredValue():
            fail(f"{prim.GetPath()}.{attr}: authored, which the script doesn't map")
    # Blender's lights shine along their -Z, as UsdLux's do, in Blender's world space, which
    # Incoming is in.
    axis = obj.matrix_world.to_3x3() @ mathutils.Vector((0.0, 0.0, -1.0))
    axis = list(axis.normalized())
    light = obj.data
    if light.node_tree is None:
        light.use_nodes = True
    tree = light.node_tree
    tree.nodes.clear()
    emission = tree.nodes.new("ShaderNodeEmission")
    emission.inputs["Strength"].default_value = 1.0
    out = tree.nodes.new("ShaderNodeOutputLight")
    tree.links.new(emission.outputs["Emission"], out.inputs["Surface"])
    incoming = tree.nodes.new("ShaderNodeNewGeometry").outputs["Incoming"]
    cos = math_node(tree, "DOT_PRODUCT", incoming, axis)
    theta = math_node(tree, "ARCCOSINE", cos, vector=False)
    soft = cone * (1.0 - softness)
    if cone > soft:
        t = math_node(
            tree,
            "DIVIDE",
            math_node(tree, "SUBTRACT", theta, soft, vector=False),
            cone - soft,
            vector=False,
        )
        t = math_node(
            tree, "MINIMUM", math_node(tree, "MAXIMUM", t, 0.0, vector=False), 1.0, vector=False
        )
        # 1 - t² (3 - 2t)
        step = math_node(
            tree,
            "MULTIPLY",
            math_node(tree, "MULTIPLY", t, t, vector=False),
            math_node(tree, "MULTIPLY_ADD", t, -2.0, 3.0, vector=False),
            vector=False,
        )
    else:
        step = math_node(tree, "GREATER_THAN", theta, cone, vector=False)
    inside = math_node(tree, "SUBTRACT", 1.0, step, vector=False)
    color = tree.nodes.new("ShaderNodeCombineXYZ")
    for c in "XYZ":
        tree.links.new(inside, color.inputs[c])
    scaled = color.outputs["Vector"]
    if focus > 0.0:
        ff = math_node(
            tree, "POWER", math_node(tree, "ABSOLUTE", cos, vector=False), focus, vector=False
        )
        # tint + ff (1 - tint), per channel
        rest = tree.nodes.new("ShaderNodeCombineXYZ")
        for c, k in zip("XYZ", tint, strict=True):
            tree.links.new(
                math_node(tree, "MULTIPLY_ADD", ff, 1.0 - k, k, vector=False), rest.inputs[c]
            )
        scaled = math_node(tree, "MULTIPLY", scaled, rest.outputs["Vector"])
    tree.links.new(scaled, emission.inputs["Color"])
    return {
        "cone": cone,
        "softness": softness,
        "focus": focus,
        "focus_tint": tint,
        "axis": axis,
    }


def set_light(obj, prim):
    """Gives the light UsdLux's radiance, and returns what it set; see the module's doc."""
    for attr in prim.GetAttributes():
        name = attr.GetName()
        mapped = name == "inputs:shadow:enable" or name.startswith("inputs:shaping:")
        if attr.HasAuthoredValue() and name.startswith("inputs:shadow:") and not mapped:
            fail(f"{attr.GetPath()}: authored, which the script doesn't map")
    kinds = {UsdLux.DistantLight: "SUN", UsdLux.RectLight: "AREA", UsdLux.SphereLight: "POINT"}
    kind = next((k for t, k in kinds.items() if prim.IsA(t)), None)
    if kind is None:
        fail(f"{prim.GetPath()}: a {prim.GetTypeName()} light, which the script doesn't map")
    shaped = prim.HasAPI(UsdLux.ShapingAPI)
    if obj.type == "LIGHT" and shaped and (kind, obj.data.type) == ("POINT", "SPOT"):
        # The importer makes a shaped sphere light a spot; shaping() shapes the point light.
        obj.data.type = "POINT"
    if obj.type != "LIGHT" or obj.data.type != kind:
        fail(f"{prim.GetPath()}: imported as {obj.type} {getattr(obj.data, 'type', '')}")
    light = obj.data
    api = UsdLux.LightAPI(prim)
    if api.GetEnableColorTemperatureAttr().Get():
        fail(f"{prim.GetPath()}: a color temperature, which the script doesn't map")
    radiance = api.GetIntensityAttr().Get() * 2.0 ** api.GetExposureAttr().Get()
    normalize = bool(api.GetNormalizeAttr().Get())
    set_ = {
        "type": kind,
        "color": list(assign(light, "color", working_color(api.GetColorAttr()))),
        "exposure": assign(light, "exposure", 0.0),
        "normalize": assign(light, "normalize", normalize),
        "diffuse_factor": assign(light, "diffuse_factor", api.GetDiffuseAttr().Get()),
        "specular_factor": assign(light, "specular_factor", api.GetSpecularAttr().Get()),
        # UsdLux's fallback without ShadowAPI is a light that casts shadows.
        "use_shadow": assign(
            light, "use_shadow", prim.GetAttribute("inputs:shadow:enable").Get() is not False
        ),
    }
    if shaped:
        if kind == "SUN":
            fail(f"{prim.GetPath()}: a shaped distant light, which UsdLux doesn't shape")
        if kind == "AREA":
            # The importer narrows a shaped rect light's spread; shaping() shapes it.
            set_["spread"] = assign(light, "spread", math.pi)
        set_["shaping"] = shaping(obj, prim)
    if kind == "SUN":
        if normalize:
            fail(f"{prim.GetPath()}: a normalized distant light, which the script can't map")
        angle = math.radians(UsdLux.DistantLight(prim).GetAngleAttr().Get())
        set_["angle"] = assign(light, "angle", angle)
        set_["energy"] = assign(light, "energy", radiance)
        set_["visible_camera"] = assign(obj, "visible_camera", True)
    elif kind == "AREA":
        if light.shape != "RECTANGLE":
            fail(f"{prim.GetPath()}: imported as a {light.shape} area light")
        if UsdLux.RectLight(prim).GetTextureFileAttr().Get():
            fail(f"{prim.GetPath()}: a textured rect light, which the script doesn't map")
        set_["energy"] = assign(light, "energy", radiance * math.pi)
        set_["visible_camera"] = assign(obj, "visible_camera", False)
    else:
        sphere = UsdLux.SphereLight(prim)
        # Blender's point radius takes no scale from its object, so the scene's must be 1.
        scale = world_scale(prim)
        if abs(scale - 1.0) > 1e-6:
            fail(f"{prim.GetPath()}: a sphere light under a scale of {scale}")
        radius = sphere.GetRadiusAttr().Get()
        set_["soft_falloff"] = assign(light, "use_soft_falloff", False)
        if sphere.GetTreatAsPointAttr().Get():
            if normalize:
                fail(f"{prim.GetPath()}: treatAsPoint with normalize, which the script can't map")
            set_["radius"] = assign(light, "shadow_soft_size", 0.0)
            set_["energy"] = assign(light, "energy", radiance * math.pi * radius**2 * math.pi)
        else:
            set_["radius"] = assign(light, "shadow_soft_size", radius)
            set_["energy"] = assign(light, "energy", radiance * math.pi)
        set_["visible_camera"] = assign(obj, "visible_camera", False)
    return set_


def set_dome(world, prim):
    """Sets the world's background strength from the DomeLight, and its color when it has no
    texture."""
    api = UsdLux.LightAPI(prim)
    nodes = world.node_tree.nodes
    background = next((n for n in nodes if n.type == "BACKGROUND"), None)
    textures = [n for n in nodes if n.type == "TEX_ENVIRONMENT"]
    textured = bool(UsdLux.DomeLight(prim).GetTextureFileAttr().Get())
    if background is None or len(textures) != int(textured):
        fail(f"{prim.GetPath()}: imported as {len(textures)} environment textures")
    color = working_color(api.GetColorAttr())
    strength = api.GetIntensityAttr().Get() * 2.0 ** api.GetExposureAttr().Get()
    built = {"strength": assign(background.inputs["Strength"], "default_value", strength)}
    if not textured:
        built["color"] = list(assign(background.inputs["Color"], "default_value", (*color, 1.0)))
        return built
    if not np.allclose(color, 1.0):
        fail(f"{prim.GetPath()}: a tinted textured dome, which the script doesn't map")
    dome = UsdLux.DomeLight(prim)
    # UsdLux's fallback, automatic, reads a lat-long file as lat-long, as orr does.
    if dome.GetTextureFormatAttr().Get() not in ("automatic", "latlong"):
        fail(f"{prim.GetPath()}: texture:format {dome.GetTextureFormatAttr().Get()}, not latlong")
    file_attr = dome.GetTextureFileAttr()
    space = file_attr.GetColorSpace() or Usd.ColorSpaceAPI.ComputeColorSpaceName(file_attr, None)
    if space not in TEXTURE_SPACES:
        fail(f"{file_attr.GetPath()}: color space {space!r}, which the script doesn't map")
    path = Path(file_attr.Get().resolvedPath)
    if not path.is_file():
        fail(f"{file_attr.GetPath()}: {file_attr.Get().path} doesn't resolve")
    image = float_texture(path, TEXTURE_SPACES[space], file_attr.GetPath())
    textures[0].image = image
    built["texture"] = {
        "file": path.name,
        "color_space": TEXTURE_SPACES[space],
        "stored_as": stored_as(image),
        "interpolation": textures[0].interpolation,
        "rotation": list(
            next(n for n in nodes if n.type == "MAPPING").inputs["Rotation"].default_value
        ),
    }
    return built


def drawn(prim):
    """Whether a gprim renders: visible, of purpose default or render, as lint_scenes.py
    checks the scene's meshes."""
    gprim = UsdGeom.Gprim(prim)
    hidden = gprim.ComputeVisibility() == UsdGeom.Tokens.invisible
    return not hidden and gprim.ComputePurpose() not in (UsdGeom.Tokens.proxy, UsdGeom.Tokens.guide)


def displaced_polygons(prim, obj, mesh):
    """Writes the polygonal mesh's normals, as orr reads them, into NORMAL_ATTRIBUTE, which its
    displacement moves along."""
    counts = np.array(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int64)
    indices = np.array(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64)
    points = np.array(mesh.GetPointsAttr().Get(), dtype=np.float64).reshape(-1, 3)
    newell = face_normals(counts, indices, points)
    normals = corner_normals(prim, mesh, counts, indices, newell)
    attribute = obj.data.attributes.new(NORMAL_ATTRIBUTE, "FLOAT_VECTOR", "CORNER")
    attribute.data.foreach_set("vector", normals.astype(np.float32).ravel())


def set_mesh(prim, imported, displacements, prototypes):
    """Shades a polygonal mesh without authored normals by its face normals, as orr and Hydra
    Storm do, where Blender's importer shades every face smooth, and has Cycles dice a
    subdivision surface or a displaced mesh; see the module's doc. `displacements` holds each
    material binding's faces (None for the mesh's own) and its displacement record, None where it
    doesn't displace. `prototypes` are the paths of PointInstancers' prototypes. Returns the
    mesh's record. `imported` finds the object the importer made of a prim."""
    mesh = UsdGeom.Mesh(prim)
    counts = np.array(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int64)
    # Which faces displace, and the records of those that do.
    displacing = np.zeros(len(counts), dtype=bool)
    for faces, record in displacements:
        displacing[slice(None) if faces is None else np.asarray(faces, dtype=np.int64)] = bool(
            record
        )
    displaced = bool(displacing.any())
    scheme = mesh.GetSubdivisionSchemeAttr().Get()
    polygonal = scheme in (UsdGeom.Tokens.none, UsdGeom.Tokens.bilinear)
    if not polygonal and scheme != UsdGeom.Tokens.catmullClark:
        fail(f"{prim.GetPath()}: subdivisionScheme {scheme}, which the script doesn't map")
    authored = mesh.GetNormalsAttr().HasAuthoredValue()
    authored |= UsdGeom.PrimvarsAPI(prim).GetPrimvar("normals").HasAuthoredValue()
    record = {"scheme": str(scheme)}
    if polygonal:
        record["normals"] = "authored" if authored else "faces"
        if not displaced and authored and scheme == UsdGeom.Tokens.none:
            return record
    if prim.IsInstanceProxy():
        fail(f"{prim.GetPath()}: a mesh in an instance, which the script can't set")
    obj = imported(prim, bpy.types.Object)
    if obj.type != "MESH":
        fail(f"{prim.GetPath()}: imported as {obj.type}")
    # The importer's modifier, on a bilinear or catmullClark mesh.
    found = [m for m in obj.modifiers if m.type == "SUBSURF"]
    if polygonal and not displaced:
        # orr reads a bilinear mesh as polygons, as Hydra Storm draws it.
        for m in found:
            obj.modifiers.remove(m)
        if not authored:
            obj.data.shade_flat()
        return record
    modifier = found[0] if found else obj.modifiers.new("Dicing", "SUBSURF")
    if polygonal:
        displaced_polygons(prim, obj, mesh)
        assign(modifier, "subdivision_type", "SIMPLE")
    else:
        record["boundary"] = modifier.boundary_smooth
        record["uv_smooth"] = modifier.uv_smooth
        record["use_creases"] = modifier.use_creases
    # Cycles shades a diced surface by the normals it dices with, and a displaced one by the
    # displaced surface's; a polygonal face that doesn't displace, by its plane.
    obj.data.shade_smooth()
    if polygonal and not displacing.all():
        obj.data.polygons.foreach_set("use_smooth", displacing)
        record["flat_faces"] = int((~displacing).sum())
    assign(modifier, "use_adaptive_subdivision", True)
    if any(prim.GetPath().HasPrefix(p) for p in prototypes):
        assign(modifier, "adaptive_space", "OBJECT")
        record["dicing_length"] = assign(modifier, "adaptive_object_edge_length", DICING_LENGTH)
    else:
        assign(modifier, "adaptive_space", "PIXEL")
        record["dicing_pixels"] = assign(modifier, "adaptive_pixel_size", DICING_PIXELS)
    return record


def pose_meshes(stage, records, imported):
    """Gives each skinned mesh of `records`, set_mesh's by path, the points and normals UsdSkel
    gives it in its skeleton's pose."""
    # Over the scene, in a layer of its own.
    posed = Usd.Stage.Open(stage.GetRootLayer(), Sdf.Layer.CreateAnonymous(".usda"))
    layer = posed.GetSessionLayer()
    posed.SetEditTarget(layer)
    for root in [p for p in posed.Traverse() if p.IsA(UsdSkel.Root)]:
        if not UsdSkel.BakeSkinning(UsdSkel.Root(root), Gf.Interval.GetFullInterval()):
            fail(f"{root.GetPath()}: UsdSkel can't pose it")
        for prim in Usd.PrimRange(root):
            path = str(prim.GetPath())
            if path not in records or not layer.GetPrimAtPath(path):
                continue
            # UsdSkel moves a mesh whose influences are constant by its transform instead.
            if not layer.GetAttributeAtPath(f"{path}.points"):
                fail(f"{path}: skinned as a whole; give each point its influences")
            obj, mesh = imported(prim, bpy.types.Object), UsdGeom.Mesh(prim)
            # set_mesh dices what is displaced or a subdivision surface.
            if obj.modifiers:
                fail(f"{path}: skinned, and a subdivision surface or displaced")
            if UsdGeom.PrimvarsAPI(prim).GetPrimvar("normals").HasAuthoredValue():
                fail(f"{path}: skinned, with its normals in a primvar, which UsdSkel doesn't turn")
            normals = mesh.GetNormalsAttr().Get()
            if normals and mesh.GetNormalsInterpolation() != UsdGeom.Tokens.vertex:
                fail(f"{path}: skinned, with normals that aren't one per point")
            points = np.array(mesh.GetPointsAttr().Get(), dtype=np.float32)
            obj.data.vertices.foreach_set("co", points.ravel())
            # Blender stores custom normals relative to the ones it derives from the points.
            obj.data.update()
            if normals:
                obj.data.normals_split_custom_set_from_vertices(np.array(normals))
            obj.data.update()
            records[path]["posed"] = True


def bound_material(bindable):
    """The path of the material a prim or GeomSubset binds, None without one."""
    material, _ = UsdShade.MaterialBindingAPI(bindable).ComputeBoundMaterial()
    return str(material.GetPath()) if material else None


def set_curves(prim, imported, materials):
    """Has Cycles draw the scene's curves as round tubes with straight segments, and the prim's
    with its material, of `materials` by path; see the module's doc. Returns the prim's record.
    `imported` finds the object the importer made of a prim."""
    curves = UsdGeom.BasisCurves(prim)
    kind, wrap = curves.GetTypeAttr().Get(), curves.GetWrapAttr().Get()
    if (kind, wrap) != (UsdGeom.Tokens.linear, UsdGeom.Tokens.nonperiodic):
        fail(f"{prim.GetPath()}: {wrap} {kind} curves, where Cycles draws open linear ones")
    if not curves.GetWidthsAttr().HasAuthoredValue():
        fail(f"{prim.GetPath()}: curves without widths")
    if curves.GetWidthsInterpolation() == UsdGeom.Tokens.uniform:
        fail(f"{prim.GetPath()}: a width per curve, which the importer reads as one per point")
    path = bound_material(prim)
    if path is None:
        fail(f"{prim.GetPath()}: curves without a material")
    obj = imported(prim, bpy.types.Object)
    if obj.type != "CURVES":
        fail(f"{prim.GetPath()}: imported as {obj.type}")
    obj.data.materials.clear()
    obj.data.materials.append(materials[path])
    shape = assign(bpy.context.scene.cycles_curves, "shape", CURVE_SHAPE)
    return {"material": path, "shape": shape}


def check_colors(prim, names):
    """Fails on a color primvar of the prim that materials read, of `names`, stated in a space
    other than the linear Rec.709 the importer converts from. Returns the names it holds."""
    held = []
    for name in sorted(names):
        primvar = UsdGeom.PrimvarsAPI(prim).GetPrimvar(name)
        if not primvar or not primvar.HasAuthoredValue():
            continue
        space = Usd.ColorSpaceAPI.ComputeColorSpaceName(primvar.GetAttr(), None)
        if space != AUTHORED_SPACE:
            fail(f"{primvar.GetAttr().GetPath()}: a color in {space!r}, not {AUTHORED_SPACE}")
        held.append(name)
    return held


class OrrImport(bpy.types.USDHook):
    """Sets what Blender's USD importer reads otherwise than orr; see the module's doc."""

    bl_idname = "orr_import"
    bl_label = "orr reference"
    built = None
    # The scene header's uv set 1, and the color primvars materials read.
    uv1 = None
    colors = None
    # Whether ready() has registered it.
    registered = False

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

        # The light mappings take sizes in the scene's unit as Blender's meters. A layer that
        # doesn't author metersPerUnit is in USD's fallback, centimeters.
        if UsdGeom.GetStageMetersPerUnit(stage) != 1.0:
            fail(f"{stage.GetRootLayer().identifier}: metersPerUnit isn't 1")
        built = {"materials": {}, "lights": {}, "meshes": {}, "world": None, "ids": ids}
        OrrImport.colors = set()
        images = {}
        defaults = None
        meshes, prototypes = [], []
        prims = list(Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()))
        curves = [p for p in prims if p.IsA(UsdGeom.BasisCurves) and drawn(p)]
        # Blender's materials for those, by path.
        on_curves = dict.fromkeys(bound_material(p) for p in curves)
        for prim in prims:
            path = str(prim.GetPath())
            if prim.IsInstanceProxy() and (
                prim.IsA(UsdShade.Material) or prim.HasAPI(UsdLux.LightAPI)
            ):
                fail(f"{path}: a material or light in an instance, which the script can't set")
            if prim.IsA(UsdShade.Material):
                # The mtlx context's surface, or else the universal one.
                shader, _, _ = UsdShade.Material(prim).ComputeSurfaceSource("mtlx")
                makers = {
                    OPEN_PBR: open_pbr_material,
                    PREVIEW: preview_material,
                    SURFACE: hair_material,
                }
                make = makers.get(shader.GetIdAttr().Get()) if shader else None
                if make is None:
                    fail(f"{path}: a surface that isn't {', '.join(makers)}")
                # The importer makes only the materials something other than curves binds.
                materials = [i for i in ids.get(path, []) if isinstance(i, bpy.types.Material)]
                if path in on_curves:
                    materials = materials or [bpy.data.materials.new(prim.GetName())]
                    on_curves[path] = materials[0]
                if materials:
                    defaults = defaults or open_pbr_defaults()
                    built["materials"][path] = make(
                        materials[0], shader, defaults, images, scene_dir
                    )
                    built["materials"][path]["displacement"] = displacement(
                        materials[0], prim, images, scene_dir
                    )
            elif prim.IsA(UsdLux.DomeLight) or prim.IsA(UsdLux.DomeLight_1):
                if built["world"] is not None:
                    fail(f"{path}: a second dome")
                built["world"] = set_dome(bpy.context.scene.world, prim)
            elif prim.HasAPI(UsdLux.LightAPI):
                built["lights"][path] = set_light(imported(prim, bpy.types.Object), prim)
            elif prim.IsA(UsdGeom.Mesh) and drawn(prim):
                meshes.append(prim)
            elif prim.IsA(UsdGeom.PointInstancer):
                # Its prototypes, which may be anywhere on the stage.
                prototypes += UsdGeom.PointInstancer(prim).GetPrototypesRel().GetForwardedTargets()
        # Then the meshes, which dice if a material they bind displaces.
        for prim in meshes:
            subsets = UsdShade.MaterialBindingAPI(prim).GetMaterialBindSubsets()
            # Each binding's faces, None for the mesh's own, and its displacement record.
            displacements = []
            for bindable in [prim, *subsets]:
                path = bound_material(bindable)
                faces = None if bindable == prim else bindable.GetIndicesAttr().Get() or []
                record = built["materials"].get(path, {}).get("displacement")
                displacements.append((faces, record))
            built["meshes"][str(prim.GetPath())] = set_mesh(
                prim, imported, displacements, prototypes
            )
            if colors := check_colors(prim, OrrImport.colors):
                built["meshes"][str(prim.GetPath())]["colors"] = colors
        if any(p.IsA(UsdSkel.Root) for p in prims):
            pose_meshes(stage, built["meshes"], imported)
        for prim in curves:
            record = set_curves(prim, imported, on_curves)
            if colors := check_colors(prim, OrrImport.colors):
                record["colors"] = colors
            built.setdefault("curves", {})[str(prim.GetPath())] = record
        OrrImport.built = built
        return True


def use_device(scene, device):
    if device is None:
        return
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


def camera_record(obj):
    """What the importer made of a camera, for the render key."""
    data = obj.data
    return {
        "lens": data.lens,
        "sensor": [data.sensor_width, data.sensor_height, data.sensor_fit],
        "shift": [data.shift_x, data.shift_y],
        "clip": [data.clip_start, data.clip_end],
        "dof": data.dof.use_dof,
        "f_stop": data.dof.aperture_fstop,
        "focus_distance": data.dof.focus_distance,
        "aperture": [data.dof.aperture_blades, data.dof.aperture_ratio],
        "matrix": [list(row) for row in obj.matrix_world],
    }


def build(path, cameras, header, device):
    """Blender's scene for the USD scene, and what the script set in it."""
    extent, spp = header["extent"], header["render"]["spp"]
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
    OrrImport.uv1 = header["uv1"]
    result = bpy.ops.wm.usd_import(
        filepath=str(path), import_subdivision=True, import_skeletons=False
    )
    built = OrrImport.built
    if result != {"FINISHED"} or built is None:
        fail(f"{path}: import {result}")
    ids = built.pop("ids")
    objects = {}
    for name, prim in cameras.items():
        found = [i for i in ids.get(str(prim.GetPath()), []) if isinstance(i, bpy.types.Object)]
        if not found:
            fail(f"{prim.GetPath()}: not imported")
        objects[name] = found[0]
    scene.camera = objects[None]
    built["camera"] = camera_record(objects[None])
    # The cameras a shot cuts or travels to.
    if len(objects) > 1:
        built["cuts"] = {name: camera_record(o) for name, o in objects.items() if name}
    lights = {}
    for light in built["lights"]:
        lights[light] = next(i for i in ids[light] if isinstance(i, bpy.types.Object))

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
    return scene, built, {"cameras": objects, "lights": lights, "ids": ids}


def between(objects, left, reached, share):
    """A camera `share` of the way from camera `left` to `reached`, as orr's shots travel: its
    place along the line between them and its turn along the shorter arc."""
    a, b = (objects["cameras"][name].matrix_world.decompose() for name in (left, reached))
    traveler = objects["cameras"][left].copy()
    bpy.context.scene.collection.objects.link(traveler)
    traveler.matrix_world = mathutils.Matrix.LocRotScale(
        a[0].lerp(b[0], share), a[1].slerp(b[1], share), None
    )
    return traveler


def ready():
    """Readies Blender to import scenes as the script does."""
    if bpy.app.version < (5, 4, 0):
        fail(f"Blender {bpy.app.version_string} has no OpenPBR BSDF; it needs 5.4 or later")
    if not OrrImport.registered:
        bpy.utils.register_class(OrrImport)
        OrrImport.registered = True


def blender_version():
    return {"version": bpy.app.version_string, "build": bpy.app.build_hash.decode()}


def states(header):
    """What the script renders: the scene, or each state of a shot, by its frame (None for a
    still scene), its camera (None for the shot's first), its lights' scales and its spp, and
    where the view travels, the camera it is on its way to and the share it has come."""
    shot, spp = header["shot"], header["render"]["spp"]
    if shot is None:
        return [{"frame": None, "camera": None, "scales": {}, "moving": False, "spp": spp}]
    result = []
    for frame in shot["references"]:
        scales, camera = shot_state(shot, frame)
        still = not moving(shot, frame)
        result.append(
            {
                "frame": frame,
                "camera": camera,
                "scales": scales,
                "moving": not still,
                "spp": spp if still else header["render"].get("moving_spp", spp),
            }
        )
        if on_way := travel(shot, frame):
            result[-1]["travel"] = on_way
    return result


def render_key(path, header, built):
    """What a reference's pixels depend on, hashed: see the module's doc."""
    key = scene_digest(path)
    inputs = {
        "built": built,
        "settings": SETTINGS,
        "spp": header["render"]["spp"],
        "extent": header["extent"],
        "seeds": seeds(header["render"]["replicas"]),
        "rendering_space": RENDERING_SPACE,
        "blender": blender_version(),
        "ocio": ocio_config().getCacheID(),
    }
    if header["shot"] is not None:
        inputs["states"] = states(header)
    key.update(json.dumps(inputs, sort_keys=True).encode())
    key.update(dependencies_digest(path).encode())
    return key.hexdigest()


def prepare(scene_path, device):
    """The scene's header, Blender scene, what the script set in it and its render key, once
    tools/lint_scenes.py's checks pass. None for a furnace scene."""
    stage, cameras, header = lint(scene_path)
    if header["render"] is None:
        return header, None, None, None
    scene, built, objects = build(scene_path, cameras, header, device)
    paths = {name: str(camera.GetPath()) for name, camera in cameras.items()}
    prepared = {"stage": stage, "scene": scene, "objects": objects, "cameras": paths}
    return header, prepared, built, render_key(scene_path, header, built)


def stale(scene_path):
    # The key leaves the device out, as it renders the same image, so stale needs none.
    header, _, _, key = prepare(scene_path, None)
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


def check_instances(stage, ids, frame):
    """Fails where an instance Blender renders at `frame` isn't where pxr places it at that
    time code, in its PointInstancer's space."""
    dg = bpy.context.evaluated_depsgraph_get()
    rendered = {}
    for i in dg.object_instances:
        if i.is_instance and i.parent is not None:
            local = i.parent.matrix_world.inverted() @ i.matrix_world
            rendered.setdefault(i.parent.original, []).append(list(local.translation))
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.PointInstancer):
            continue
        xforms = UsdGeom.PointInstancer(prim).ComputeInstanceTransformsAtTime(frame, frame)
        want = sorted([list(m.ExtractTranslation()) for m in xforms])
        found = [i for i in ids.get(str(prim.GetPath()), []) if isinstance(i, bpy.types.Object)]
        if not found:
            fail(f"{prim.GetPath()}: not imported")
        got = sorted(rendered.get(found[0], []))
        if len(got) != len(want) or not np.allclose(got, want, rtol=0.0, atol=1e-5):
            fail(
                f"{prim.GetPath()}: at frame {frame} Blender renders instances at {got}, not {want}"
            )


def render(scene_path, device, provenance):
    header, prepared, built, key = prepare(scene_path, device)
    scene_id = header["id"]
    if key is None:
        print(f"{scene_id}: a furnace scene, which has no reference")
        return True
    scene, objects = prepared["scene"], prepared["objects"]
    replicas = header["render"]["replicas"]

    done = reference_dir(scene_path, RENDERER)
    out = done.with_name(done.name + ".partial")
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    results = []
    for state in states(header):
        frame, prefix, what = state["frame"], "", scene_id
        if frame is not None:
            prefix, what = f"f{frame}.", f"{scene_id} frame {frame}"
            scene.frame_set(frame)
            check_instances(prepared["stage"], objects["ids"], frame)
            scene.camera = objects["cameras"][state["camera"]]
            if "travel" in state:
                scene.camera = between(objects, state["camera"], *state["travel"])
            if unknown := set(state["scales"]) - set(objects["lights"]):
                fail(f"{scene_id}: events scale {sorted(unknown)}, which are no lights it built")
            for light, obj in objects["lights"].items():
                energy = built["lights"][light]["energy"] * state["scales"].get(light, 1.0)
                assign(obj.data, "energy", energy)
        scene.cycles.samples = state["spp"]
        seconds = []
        for k, seed in enumerate(seeds(replicas)):
            file = out / f"{prefix}{k}.exr"
            scene.cycles.seed = seed
            scene.render.filepath = str(file)
            start = time.monotonic()
            bpy.ops.render.render(write_still=True)
            seconds.append(time.monotonic() - start)
            if not file.is_file():
                fail(f"{file}: not written")
            rewrite_exr(file, {"C": True})
            print(f"{what}: replica {k} (seed {seed}) in {seconds[-1]:.1f} s", flush=True)
        files = [f"{prefix}{k}.exr" for k in range(replicas)]
        images = [read_rgb(out / f) for f in files]
        result = {
            "render_seconds": seconds,
            "replicas": files,
            "checks": check(images, header["regions"], BT2087, converge=not state["moving"]),
        }
        if frame is not None:
            result = {
                "frame": frame,
                "camera": prepared["cameras"][state["camera"]],
                "light_scales": state["scales"],
                "spp": state["spp"],
            } | result
            if "travel" in state:
                reached, share = state["travel"]
                result["travel"] = {"camera": prepared["cameras"][reached], "share": share}
        results.append(result)

    spp = header["render"]["spp"]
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
        "settings": SETTINGS | {"samples": spp},
        "built": built,
        "chromaticities": REC2020,
    } | provenance
    if header["shot"] is None:
        (result,) = results
        sidecar |= result
    else:
        parts = {
            out / f: f"f{r['frame']}.{k}" for r in results for k, f in enumerate(r.pop("replicas"))
        }
        pack_exr(out / "frames.exr", parts)
        sidecar["replicas"] = ["frames.exr"]
        sidecar["parts"] = list(parts.values())
        sidecar["states"] = results
        sidecar["checks"] = {"passed": all(r["checks"]["passed"] for r in results)}
    (out / "sidecar.json").write_text(json.dumps(sidecar, indent=2) + "\n")
    if not sidecar["checks"]["passed"]:
        failed = [r["checks"] for r in results if not r["checks"]["passed"]]
        print(f"{scene_id}: FAILED, kept in {out}: {json.dumps(failed)}")
        return False
    replace(done, out)
    for r in results:
        what = scene_id if "frame" not in r else f"{scene_id} frame {r['frame']}"
        checks = r["checks"]
        print(
            f"{what}: passed, noise {checks['noise_rms']:.2%} rms, {checks['noise_max']:.2%} in "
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
    ready()
    scenes = [scene.resolve() for scene in args.scenes]
    if args.stale:
        for scene in scenes:
            if stale(scene):
                print(f"stale: {scene}")
        return
    # Every scene first, so that a bad one fails before anything renders.
    for scene in scenes:
        prepare(scene, None)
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
