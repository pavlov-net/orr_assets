"""Renders and checks the Blender Cycles references of scenes, as tools/render_karma.py does
Karma's. Run it with Blender 5.4 or later, whose Cycles has an OpenPBR BSDF and which brings
pxr, OpenImageIO, PyOpenColorIO and numpy:

    blender -b --factory-startup --python-exit-code 1 --python tools/render_blender.py -- \\
        scenes/calibration/sun.usda [more scenes ...]
    blender -b --factory-startup --python-exit-code 1 --python tools/render_blender.py -- \\
        --stale scenes/calibration/*.usda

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
lists, at that frame, from the camera the shot's events have cut to by then, with each light an
event has scaled by then at that scale of its energy; a moving frame at `render`'s `moving_spp`,
without the convergence check. Its replicas are packed into one `frames.exr`, a part per state
and replica named `f<frame>.<k>`, beside the sidecar, which lists the states. Blender's importer
rereads a PointInstancer's time-sampled positions at the frame it renders; the script checks the
instances it renders at each state against pxr's at that time code.

Blender's USD importer reads the scene's meshes, transforms and camera. Where it reads a scene
otherwise than orr, the script sets what it imported from the scene itself, in a USD import
hook:
- materials: the importer reads only UsdPreviewSurface, so each material whose surface is
  MaterialX's `open_pbr_surface` becomes an OpenPBR BSDF node with the same inputs. An input is
  a value, or an `image` node (`ND_image_color3`) whose texture coordinates are a
  `geompropvalue` UV set or the default one. An input the shader doesn't give a value takes
  the nodedef's default, unconverted, as orr's working-space default is (only
  `subsurface_radius_scale`'s isn't gray). `transmission_depth` and `subsurface_radius` are in
  OpenPBR's centimeters, as a USD input states no unit. An `image_float` (`ND_image_float`)
  reads its file's first channel into a scalar input. A `UsdPreviewSurface` becomes the
  OpenPBR BSDF that orr's cook maps it to, for the inputs the script knows: `diffuseColor`,
  `roughness`, `metallic` and `ior`, and `opacity` alpha-tested at an `opacityThreshold` above
  0, from a value or a `UsdUVTexture` channel's `scale * t + bias`;
- meshes: the importer shades a mesh without authored normals smooth, where Hydra Storm and
  orr shade a polygonal one (`subdivisionScheme` none or bilinear) by its face normals, so the
  script shades those flat. A cube of 8 shared points would otherwise refract like a lens. A
  `catmullClark` mesh is a subdivision surface: the importer reads its `interpolateBoundary`
  and `faceVaryingLinearInterpolation` into a Subdivision Surface modifier, which Cycles
  evaluates on its limit surface with limit normals, as UsdGeom has it. The script writes its
  creases and corners itself: the importer stores a sharpness s as Blender's crease sqrt(s / 10),
  which Cycles turns back into a sharpness of 10 times the crease, not s, and skips sharpnesses
  given per edge. The script fails on what the modifier doesn't hold: `interpolateBoundary`
  none, a `triangleSubdivisionRule` of smooth, holes, and the loop scheme;
- displacement: the importer maps none, so the script gives a material Cycles' true
  displacement (no bump) from its MaterialX displacement (`ND_displacement_float` or
  `ND_displacement_vector3`, whose `displacement` is a value, or an `image_float` or
  `image_vector3` read as data, times `scale`), or from a `UsdPreviewSurface`'s `displacement`,
  a value or a `UsdUVTexture` channel's `scale * t + bias`, which the material's displacement
  output must read from its surface's shader. A height moves a point along the unit normal; a vector is in the tangent
  frame, as MaterialX's (dPdu, dPdv, N) for uvs that aren't skewed: Cycles' tangent of the
  mesh's default uv set made orthogonal to that normal, the normal's cross product with it,
  turned over where the uvs are mirrored, and the normal. Each is a length in the mesh's space,
  which a scale on the mesh scales, as Cycles and Blender's importer read it; USD states no
  space. A polygonal mesh displaces along its normals as orr reads them, interpolated across each
  face and normalized: its authored normals, else its faces'. So each face is planar and winds
  right-handed, and as Cycles interpolates across a quad or larger face bilinearly, not by
  triangles, such a face that displaces has one normal and uvs that are affine on it. Cycles
  shades a face of a displaced mesh that doesn't displace by its vertices' normals, so such a
  face has flat normals, which the script shades flat. A vector displacement reads a texture,
  whose uv set is the tangent frame's. A subdivision surface displaces along its limit normal.
  Cycles dices every
  displaced mesh and subdivision surface, before it displaces it, into quads of DICING_PIXELS
  pixels on a side, or of DICING_LENGTH in the mesh's space for a PointInstancer's prototype,
  which Cycles dices once for all its instances, so the reference holds the surface and not a
  dice rate. Cycles re-dices by pixels only when the camera's own data changes, so a shot with
  such a surface doesn't cut between cameras. Cycles moves a point that faces share once, by the first of them that displaces
  it, so a scene keeps the displacement the same from every side where faces meet with two
  normals or two displaced materials;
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
import numpy as np
import OpenImageIO as oiio
import PyOpenColorIO as ocio
from pxr import Sdr, Usd, UsdGeom, UsdLux, UsdShade

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lint_scenes import (
    AUTHORED_SPACE,
    SceneError,
    displaces,
    lint,
    moving,
    nonzero,
    shot_state,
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
PREVIEW = "UsdPreviewSurface"
UV_TEXTURE = "UsdUVTexture"
PRIMVAR_UV = "UsdPrimvarReader_float2"
UV = "ND_geompropvalue_vector2"
DISPLACE_FLOAT = "ND_displacement_float"
DISPLACE_VECTOR = "ND_displacement_vector3"
IMAGE_VECTOR = "ND_image_vector3"
# The mesh attribute that holds a polygonal mesh's normals, as orr reads them, at its corners.
NORMAL_ATTRIBUTE = "orr_displacement_normal"
# How finely Cycles dices a displaced mesh or a subdivision surface: quads this many pixels on a
# side, or for a PointInstancer's prototype, which Cycles dices once in its own space for every
# instance, this long in the mesh's space, which is under a pixel wherever a scene puts one.
DICING_PIXELS = 0.25
DICING_LENGTH = 0.002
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


def unvarying(prim):
    """Fails on a prim with an attribute that varies in time, as the script reads the default
    time and Blender's importer the render frame."""
    for attr in prim.GetAttributes():
        if attr.GetNumTimeSamples() or attr.ValueMightBeTimeVarying():
            fail(f"{attr.GetPath()}: has time samples, and the script reads the default time")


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
    unvarying(attrs[0].GetPrim())  # the stage walk skips inactive prims
    return UsdShade.Shader(attrs[0].GetPrim())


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


def image_node(tree, shader, images, scene_dir):
    """An Image Texture node for an `image` shader (IMAGE, IMAGE_FLOAT or IMAGE_VECTOR), and what
    it maps, for the render key. A float or vector image is data, read unconverted whatever color
    space it has, as MaterialX manages color only for color types."""
    kind = shader.GetIdAttr().Get()
    data, channels = {IMAGE: (False, 3), IMAGE_FLOAT: (True, 1), IMAGE_VECTOR: (True, 3)}[kind]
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
    # MaterialX reads a file's channels as they are and zero past them, so a color3 or vector3
    # image of a gray file is red, where Blender repeats the gray.
    if channels == 3 and read_image(path, file_attr.GetPath())[1].nchannels < 3:
        fail(f"{file_attr.GetPath()}: a 3-channel image of a file with fewer than 3 channels")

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
        names = {i.GetBaseName(): i for i in source.GetInputs() if valued(i)}
        if set(names) != {"geomprop"}:
            fail(f"{source.GetPath()}: inputs {sorted(names)}, not only geomprop")
        uv = names["geomprop"].Get()

    # One image per file and color space, as Blender's image has one.
    key = (str(path), TEXTURE_SPACES[space])
    if key not in images:
        images[key] = float_texture(path, TEXTURE_SPACES[space], file_attr.GetPath())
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
        "stored_as": stored_as(images[key]),
        "interpolation": filtering,
        "extension": u,
        "uv": uv,
    }


def open_pbr_node(bl_material):
    """Empties `bl_material`'s node tree and gives it an OpenPBR BSDF as its surface."""
    if bl_material.node_tree is None:
        bl_material.use_nodes = True
    tree = bl_material.node_tree
    tree.nodes.clear()
    bsdf = tree.nodes.new("ShaderNodeBsdfOpenPBR")
    out = tree.nodes.new("ShaderNodeOutputMaterial")
    out.target = "ALL"
    tree.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return tree, bsdf


def channel(tree, color, name):
    """A Separate Color node's `name` channel of the `color` output."""
    split = tree.nodes.new("ShaderNodeSeparateColor")
    tree.links.new(color, split.inputs["Color"])
    return split.outputs[name]


def open_pbr_material(bl_material, shader, defaults, images, scene_dir):
    """Makes `bl_material` an OpenPBR BSDF with the shader's inputs, and the nodedef's
    `defaults` for those it doesn't author, and returns what it set."""
    tree, bsdf = open_pbr_node(bl_material)
    authored = {i.GetBaseName(): i for i in shader.GetInputs()}
    mapped = {}
    for name in sorted(set(defaults) | set(authored)):
        what = authored[name].GetAttr().GetPath() if name in authored else f"{OPEN_PBR}.{name}"
        socket = bsdf.inputs.get(socket_name(name))
        if socket is None:
            fail(f"{what}: the OpenPBR BSDF node has no socket {socket_name(name)!r}")
        usd_input = authored.get(name)
        if usd_input is not None and not valued(usd_input):
            usd_input = None  # declared without a value: the default, as orr reads it
        if usd_input is not None and usd_input.HasConnectedSource():
            source = producer(usd_input)
            # A float image reads the file's first channel, as MaterialX's image does.
            image = {"RGBA": IMAGE, "VALUE": IMAGE_FLOAT}.get(socket.type)
            if image is None:
                fail(f"{what}: connected, where the {socket.type} socket takes no texture")
            if source.GetIdAttr().Get() != image:
                fail(f"{what}: connected to {source.GetIdAttr().Get()}, not {image}")
            if image == IMAGE_FLOAT and name in LENGTHS:
                fail(f"{what}: a textured length, which the script doesn't scale")
            node, mapped[socket.name] = image_node(tree, source, images, scene_dir)
            color = node.outputs["Color"]
            tree.links.new(color if image == IMAGE else channel(tree, color, "Red"), socket)
            continue
        if usd_input is None and socket.type == "VECTOR":
            continue  # geometry_normal and the like: the node's default reads the geometry's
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
            mapped[socket.name] = list(assign(socket, "default_value", (*rgb, 1.0)))[:3]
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
    names = {i.GetBaseName(): i for i in source.GetInputs() if valued(i)}
    if source.GetIdAttr().Get() != PRIMVAR_UV or set(names) != {"varname"}:
        fail(f"{source.GetPath()}: not a {PRIMVAR_UV} with only a varname")
    uv = names["varname"].Get()
    # UsdUVTexture's fallbacks: each output is its channel as stored.
    for name in ("scale", "bias"):
        if name in inputs and inputs[name].HasConnectedSource():
            fail(f"{inputs[name].GetAttr().GetPath()}: connected, which the script doesn't map")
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
    tree.links.new(uv_node.outputs["UV"], node.inputs["Vector"])
    try:
        name = path.relative_to(scene_dir).as_posix()
    except ValueError:
        name = path.name
    return node, {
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
    tree, bsdf = open_pbr_node(bl_material)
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
            mapped[socket.name] = list(assign(socket, "default_value", (*value, 1.0)))[:3]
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
    surface, _, _ = material.ComputeSurfaceSource("mtlx")
    source, _, _ = material.ComputeDisplacementSource("mtlx")
    own = bool(surface) and bool(source) and source.GetPrim() == surface.GetPrim()
    if surface and surface.GetIdAttr().Get() == PREVIEW and not own:
        height = surface.GetInput("displacement")
        if nonzero(height):
            fail(f"{height.GetAttr().GetPath()}: a displacement the material's output doesn't read")
    kind = source.GetIdAttr().Get()
    if kind == PREVIEW and not own:
        fail(f"{source.GetPath()}: a {PREVIEW} displacement under another surface")
    unvarying(source.GetPrim())
    tree = bl_material.node_tree
    mapped = {"shader": kind}
    # The displacement's values, a height or a vector's, each a value or a socket, before scale.
    if kind == PREVIEW:
        scale = 1.0
        usd_input = source.GetInput("displacement")
        if usd_input.HasConnectedSource():
            value, record = uv_texture_channel(tree, usd_input, images, scene_dir)
            mapped.update(record)
            values = [value]
        else:
            values = mapped["displacement"] = [float(usd_input.Get())]
    elif kind in (DISPLACE_FLOAT, DISPLACE_VECTOR):
        inputs = {i.GetBaseName(): i for i in source.GetInputs() if valued(i)}
        if extra := set(inputs) - {"displacement", "scale"}:
            fail(f"{source.GetPath()}: inputs {sorted(extra)}, which the script doesn't map")
        if "scale" in inputs and inputs["scale"].HasConnectedSource():
            fail(f"{inputs['scale'].GetAttr().GetPath()}: connected, which the script doesn't map")
        # The nodedef's default scale, 1.
        scale = mapped["scale"] = float(inputs["scale"].Get()) if "scale" in inputs else 1.0
        usd_input = inputs["displacement"]
        if usd_input.HasConnectedSource():
            image = IMAGE_FLOAT if kind == DISPLACE_FLOAT else IMAGE_VECTOR
            texture = producer(usd_input)
            if texture.GetIdAttr().Get() != image:
                fail(
                    f"{usd_input.GetAttr().GetPath()}: connected to "
                    f"{texture.GetIdAttr().Get()}, not {image}"
                )
            node, mapped["texture"] = image_node(tree, texture, images, scene_dir)
            color = node.outputs["Color"]
            names = ("Red",) if kind == DISPLACE_FLOAT else ("Red", "Green", "Blue")
            values = [channel(tree, color, c) for c in names]
        elif kind == DISPLACE_VECTOR:
            fail(f"{usd_input.GetAttr().GetPath()}: a vector that reads no texture's uv set")
        else:
            values = mapped["displacement"] = [float(usd_input.Get())]
    else:
        fail(f"{source.GetPath()}: a displacement of {kind}, which the script doesn't map")
    height, vector = (None, values) if kind == DISPLACE_VECTOR else (values[0], None)

    def scaled(axis, value):
        return math_node(
            tree, "SCALE", axis, math_node(tree, "MULTIPLY", value, scale, vector=False)
        )

    normal = displacement_normal(tree)
    if vector is None:
        offset = scaled(normal, height)
    else:

        def probe(axis):
            """Cycles' tangent-space axis, which its Vector Displacement node takes the
            tangent and bitangent of from the mesh's default uv set before it displaces it, in
            the object's space."""
            node = tree.nodes.new("ShaderNodeVectorDisplacement")
            node.space = "TANGENT"
            node.inputs["Midlevel"].default_value = 0.0
            node.inputs["Scale"].default_value = 1.0
            node.inputs["Vector"].default_value = (*axis, 1.0)  # a color socket
            return object_vector(tree, node.outputs["Displacement"], "VECTOR")

        # Cycles' tangent made orthogonal to the normal, and their cross product turned to the
        # side Cycles' bitangent is on, which uvs that are mirrored turn over.
        along = probe((1.0, 0.0, 0.0))
        dot = math_node(tree, "DOT_PRODUCT", normal, along)
        along = math_node(
            tree,
            "NORMALIZE",
            math_node(tree, "SUBTRACT", along, math_node(tree, "SCALE", normal, dot)),
        )
        across = math_node(tree, "CROSS_PRODUCT", normal, along)
        side = math_node(
            tree,
            "SIGN",
            math_node(tree, "DOT_PRODUCT", across, probe((0.0, 0.0, 1.0))),
            vector=False,
        )
        frame = (along, math_node(tree, "SCALE", across, side), normal)
        offset = scaled(frame[0], vector[0])
        for axis, value in zip(frame[1:], vector[1:], strict=True):
            offset = math_node(tree, "ADD", offset, scaled(axis, value))
    # The offset in the object's space, which Cycles takes into the world's.
    move = tree.nodes.new("ShaderNodeVectorDisplacement")
    move.space = "OBJECT"
    move.inputs["Midlevel"].default_value = 0.0
    move.inputs["Scale"].default_value = 1.0
    tree.links.new(offset, move.inputs["Vector"])
    out = next(n for n in tree.nodes if n.type == "OUTPUT_MATERIAL")
    tree.links.new(move.outputs["Displacement"], out.inputs["Displacement"])
    mapped["method"] = assign(bl_material, "displacement_method", "DISPLACEMENT")
    mapped["space"] = move.space
    return mapped


def set_light(obj, prim):
    """Gives the light UsdLux's radiance, and returns what it set; see the module's doc."""
    for attr in prim.GetAttributes():
        name = attr.GetName()
        if attr.HasAuthoredValue() and name.startswith(("inputs:shaping:", "inputs:shadow:")):
            fail(f"{attr.GetPath()}: authored, which the script doesn't map")
    kinds = {UsdLux.DistantLight: "SUN", UsdLux.RectLight: "AREA", UsdLux.SphereLight: "POINT"}
    kind = next((k for t, k in kinds.items() if prim.IsA(t)), None)
    if kind is None:
        fail(f"{prim.GetPath()}: a {prim.GetTypeName()} light, which the script doesn't map")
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
    }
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
            if not radius > 0.0:
                fail(f"{prim.GetPath()}: a point light of radius 0, which emits nothing")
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


def face_normals(counts, indices, points):
    """Each face's Newell normal, the normal of the plane its points come closest to, twice its
    area long."""
    ring = points[indices]
    following = np.arange(len(indices)) + 1
    following[np.cumsum(counts) - 1] -= counts  # each corner's next, around its face
    return np.add.reduceat(np.cross(ring, ring[following]), np.cumsum(counts) - counts)


def corner_normals(prim, mesh, counts, indices, newell):
    """The polygonal mesh's normal at each corner, as orr reads it: its authored normals, else
    its faces' (`newell`), each of unit length."""
    primvar = UsdGeom.PrimvarsAPI(prim).GetPrimvar("normals")
    if primvar.HasAuthoredValue():
        values, interpolation = primvar.ComputeFlattened(), primvar.GetInterpolation()
    elif mesh.GetNormalsAttr().HasAuthoredValue():
        values, interpolation = mesh.GetNormalsAttr().Get(), mesh.GetNormalsInterpolation()
    else:
        values, interpolation = newell, UsdGeom.Tokens.uniform
    values = np.asarray(values, dtype=np.float64).reshape(-1, 3)
    pick = {
        UsdGeom.Tokens.constant: np.zeros(len(indices), dtype=np.int64),
        UsdGeom.Tokens.uniform: np.repeat(np.arange(len(counts)), counts),
        UsdGeom.Tokens.vertex: indices,
        UsdGeom.Tokens.varying: indices,
        UsdGeom.Tokens.faceVarying: np.arange(len(indices)),
    }.get(interpolation)
    if pick is None or pick.max(initial=-1) >= len(values):
        fail(f"{prim.GetPath()}: normals don't match the mesh's {interpolation} interpolation")
    normals = values[pick]
    length = np.linalg.norm(normals, axis=1, keepdims=True)
    if not (length > 0.0).all():
        fail(f"{prim.GetPath()}: a normal of length 0, or a face of no area")
    return normals / length


def blender_array(collection, prop, dtype, width=1):
    """A Blender collection's property, read at the type Blender keeps it in, which
    foreach_get copies without converting."""
    values = np.zeros(len(collection) * width, dtype=dtype)
    collection.foreach_get(prop, values)
    return values.reshape(-1, width) if width > 1 else values


def displaced_polygons(prim, obj, mesh, faces, displacing, uv_sets):
    """Writes the polygonal mesh's normals, as orr reads them, into NORMAL_ATTRIBUTE, which its
    displacement moves along. `faces` is its (counts, indices, points), `displacing` which faces
    displace, and `uv_sets` the uv sets its displacements read. Fails where Cycles would displace
    or shade the mesh otherwise than orr: a face of no area or that isn't planar, faces that wind
    left-handed, a face that doesn't displace with normals that aren't flat, and a quad or larger
    face that displaces with more than one normal or uvs that aren't affine on it."""
    if mesh.GetOrientationAttr().Get() != UsdGeom.Tokens.rightHanded:
        fail(f"{prim.GetPath()}: left-handed, which the importer turns around")
    counts, indices, points = faces
    data = obj.data
    if not np.array_equal(blender_array(data.loops, "vertex_index", np.int32), indices):
        fail(f"{prim.GetPath()}: imported with its corners in another order")
    starts = np.cumsum(counts) - counts
    face_of = np.repeat(np.arange(len(counts)), counts)

    def check(bad, what):
        """Fails on the first face that a corner of `bad` is in."""
        if bad.any():
            fail(f"{prim.GetPath()}: face {face_of[np.argmax(bad)]} {what}")

    newell = face_normals(counts, indices, points)
    area = np.linalg.norm(newell, axis=1)
    check(area[face_of] == 0.0, "has no area")
    plane = (newell / area[:, None])[face_of]
    normals = corner_normals(prim, mesh, counts, indices, newell)
    ring = points[indices]
    centroid = np.add.reduceat(ring, starts) / counts[:, None]
    size = (np.maximum.reduceat(ring, starts) - np.minimum.reduceat(ring, starts)).max(axis=1)
    off = np.einsum("ij,ij->i", ring - centroid[face_of], plane)
    check(np.abs(off) > 1e-6 * size[face_of], "isn't planar")
    flat = np.einsum("ij,ij->i", normals, plane) >= 1.0 - 1e-6
    check(~displacing[face_of] & ~flat, "doesn't displace, and its normals aren't flat")
    large = displacing & (counts > 3)
    varies = np.abs(normals - normals[starts][face_of]).max(axis=1) > 1e-6
    check(large[face_of] & varies, "displaces with more than one normal")
    for name in sorted(uv_sets, key=str):
        if name is None or name not in data.uv_layers:
            fail(f"{prim.GetPath()}: no uv set {name}, which its displacement reads")
        uv = blender_array(data.uv_layers[name].uv, "vector", np.float32, 2).astype(np.float64)
        for n in np.unique(counts[large]):
            group = np.flatnonzero(large & (counts == n))
            corners = starts[group][:, None] + np.arange(n)
            affine = np.concatenate([ring[corners], np.ones((len(group), n, 1))], axis=2)
            fit = np.linalg.pinv(affine) @ uv[corners]
            bad = np.abs(affine @ fit - uv[corners]).max(axis=(1, 2)) > 1e-5
            if bad.any():
                fail(
                    f"{prim.GetPath()}: face {group[np.argmax(bad)]} displaces with uv set {name} not affine"
                )
    attribute = data.attributes.new(NORMAL_ATTRIBUTE, "FLOAT_VECTOR", "CORNER")
    attribute.data.foreach_set("vector", normals.astype(np.float32).ravel())


def tally(creases):
    """How many of each crease above 0 there are, for the mesh's record."""
    values, numbers = np.unique(creases[creases > 0.0], return_counts=True)
    return {str(v): int(n) for v, n in zip(values, numbers, strict=True)}


def set_creases(prim, mesh, obj, points):
    """Writes the subdivision surface's creases and corners as the Blender creases that Cycles
    reads as their sharpnesses (a crease of sharpness / 10), and returns what it set."""

    def read(attr, dtype):
        return np.array(attr.Get() or [], dtype=dtype)

    lengths = read(mesh.GetCreaseLengthsAttr(), np.int64)
    ends = read(mesh.GetCreaseIndicesAttr(), np.int64)
    sharpnesses = read(mesh.GetCreaseSharpnessesAttr(), np.float64)
    corners = read(mesh.GetCornerIndicesAttr(), np.int64)
    corner_sharpnesses = read(mesh.GetCornerSharpnessesAttr(), np.float64)
    data = obj.data
    imported = blender_array(data.vertices, "co", np.float32, 3)
    if imported.shape != points.shape or np.abs(imported - points).max(initial=0.0) > 1e-6:
        fail(f"{prim.GetPath()}: imported with its points in another order")
    if (lengths < 2).any() or lengths.sum() != len(ends):
        fail(f"{prim.GetPath()}: creaseLengths don't match creaseIndices")
    # Each crease's edges, from each of its points but its last to the next, and a sharpness per
    # crease or per edge, as UsdGeom allows.
    inside = np.ones(len(ends), dtype=bool)
    inside[np.cumsum(lengths) - 1] = False
    a, b = ends[np.flatnonzero(inside)], ends[np.flatnonzero(inside) + 1]
    if len(sharpnesses) == len(lengths):
        sharpnesses = np.repeat(sharpnesses, lengths - 1)
    elif len(sharpnesses) != len(a):
        fail(f"{prim.GetPath()}: creaseSharpnesses, neither one per crease nor one per edge")
    if len(corners) != len(corner_sharpnesses) or ((corners < 0) | (corners >= len(points))).any():
        fail(f"{prim.GetPath()}: cornerSharpnesses don't match cornerIndices")
    attributes = data.attributes
    for name in ("crease_edge", "crease_vert"):
        if name in attributes:
            attributes.remove(attributes[name])
    record = {}
    if len(a):
        # Edges by a key of their points, lower first, to find each crease's edges.
        edges = np.sort(blender_array(data.edges, "vertices", np.int32, 2), axis=1)
        keys = edges[:, 0].astype(np.int64) * len(points) + edges[:, 1]
        order = np.argsort(keys)
        wanted = np.minimum(a, b) * len(points) + np.maximum(a, b)
        at = np.minimum(np.searchsorted(keys[order], wanted), len(keys) - 1)
        if (keys[order][at] != wanted).any():
            k = np.argmax(keys[order][at] != wanted)
            fail(f"{prim.GetPath()}: a crease along {a[k]}-{b[k]}, which is no edge")
        creases = np.zeros(len(keys), dtype=np.float32)
        creases[order[at]] = np.clip(sharpnesses, 0.0, 10.0) / 10.0
        attributes.new("crease_edge", "FLOAT", "EDGE").data.foreach_set("value", creases)
        record["crease_edge"] = tally(creases)
    if len(corners):
        creases = np.zeros(len(points), dtype=np.float32)
        creases[corners] = np.clip(corner_sharpnesses, 0.0, 10.0) / 10.0
        attributes.new("crease_vert", "FLOAT", "POINT").data.foreach_set("value", creases)
        record["crease_vert"] = tally(creases)
    return record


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
    displacements = [record for _, record in displacements if record]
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
    if len(found) > 1 or (found and obj.modifiers[-1] != found[0]):
        fail(f"{prim.GetPath()}: imported with modifiers {[m.type for m in obj.modifiers]}")
    if polygonal and not displaced:
        # orr reads a bilinear mesh as polygons, as Hydra Storm draws it.
        for m in found:
            obj.modifiers.remove(m)
        if not authored:
            obj.data.shade_flat()
        return record
    if mesh.GetHoleIndicesAttr().Get():
        fail(f"{prim.GetPath()}: holes, which the importer doesn't read")
    # A texture without a uv set reads the default one, which Cycles also takes the tangent
    # frame from.
    default = next((uv.name for uv in obj.data.uv_layers if uv.active_render), None)
    uv_sets = {d["texture"]["uv"] or default for d in displacements if "texture" in d}
    for d in displacements:
        if d["shader"] == DISPLACE_VECTOR and d["texture"]["uv"] not in (None, default):
            fail(
                f"{prim.GetPath()}: a vector displacement on uv set {d['texture']['uv']}, not {default}"
            )
    if not polygonal and not found:
        fail(f"{prim.GetPath()}: a subdivision surface the importer gave no modifier")
    modifier = found[0] if found else obj.modifiers.new("Dicing", "SUBSURF")
    indices = np.array(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64)
    points = np.array(mesh.GetPointsAttr().Get(), dtype=np.float64).reshape(-1, 3)
    if polygonal:
        faces = (counts, indices, points)
        displaced_polygons(prim, obj, mesh, faces, displacing, uv_sets)
        assign(modifier, "subdivision_type", "SIMPLE")
    else:
        rule = mesh.GetTriangleSubdivisionRuleAttr().Get()
        if rule != UsdGeom.Tokens.catmullClark:
            fail(f"{prim.GetPath()}: triangleSubdivisionRule {rule}, which Cycles doesn't have")
        if mesh.GetInterpolateBoundaryAttr().Get() == UsdGeom.Tokens.none:
            fail(f"{prim.GetPath()}: interpolateBoundary none, which Cycles doesn't have")
        assign(modifier, "subdivision_type", "CATMULL_CLARK")
        record["boundary"] = modifier.boundary_smooth
        record["uv_smooth"] = modifier.uv_smooth
        record["use_creases"] = assign(modifier, "use_creases", True)
        record.update(set_creases(prim, mesh, obj, points))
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


class OrrImport(bpy.types.USDHook):
    """Sets what Blender's USD importer reads otherwise than orr; see the module's doc."""

    bl_idname = "orr_import"
    bl_label = "orr reference"
    built = None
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
        images = {}
        defaults = None
        meshes, prototypes = [], []
        # Every active prim, classes and overs too, which connections can reach.
        everything = Usd.TraverseInstanceProxies(Usd.PrimIsActive)
        for prim in Usd.PrimRange(stage.GetPseudoRoot(), everything):
            # A shot's PointInstancers move, which lint_scenes.py allows only in a shot and only
            # within its motions, and which the importer rereads at the frame it renders.
            if not prim.IsA(UsdGeom.PointInstancer):
                unvarying(prim)
        for prim in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
            path = str(prim.GetPath())
            if prim.IsInstanceProxy() and (
                prim.IsA(UsdShade.Material) or prim.HasAPI(UsdLux.LightAPI)
            ):
                fail(f"{path}: a material or light in an instance, which the script can't set")
            if prim.IsA(UsdShade.Material):
                # The mtlx context's surface, or else the universal one.
                shader, _, _ = UsdShade.Material(prim).ComputeSurfaceSource("mtlx")
                makers = {OPEN_PBR: open_pbr_material, PREVIEW: preview_material}
                make = makers.get(shader.GetIdAttr().Get()) if shader else None
                if make is None:
                    fail(f"{path}: a surface that isn't {OPEN_PBR} or {PREVIEW}")
                # The importer makes only the materials something binds.
                materials = [i for i in ids.get(path, []) if isinstance(i, bpy.types.Material)]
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
                material, _ = UsdShade.MaterialBindingAPI(bindable).ComputeBoundMaterial()
                path = str(material.GetPath()) if material else None
                faces = None if bindable == prim else bindable.GetIndicesAttr().Get() or []
                record = built["materials"].get(path, {}).get("displacement")
                displacements.append((faces, record))
            built["meshes"][str(prim.GetPath())] = set_mesh(
                prim, imported, displacements, prototypes
            )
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
        "matrix": [list(row) for row in obj.matrix_world],
    }


def build(path, cameras, extent, spp, device):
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
    result = bpy.ops.wm.usd_import(filepath=str(path), import_subdivision=True)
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
    # The cameras a shot cuts to.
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
    still scene), its camera (None for the shot's first), its lights' scales and its spp."""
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
    scene, built, objects = build(
        scene_path, cameras, header["extent"], header["render"]["spp"], device
    )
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
    diced = None  # the camera of the frames rendered so far
    pixel_diced = any("dicing_pixels" in m for m in built["meshes"].values())
    for state in states(header):
        frame, prefix, what = state["frame"], "", scene_id
        if frame is not None:
            prefix, what = f"f{frame}.", f"{scene_id} frame {frame}"
            scene.frame_set(frame)
            check_instances(prepared["stage"], objects["ids"], frame)
            camera = objects["cameras"][state["camera"]]
            if pixel_diced and diced not in (None, camera):
                fail(f"{scene_id}: a camera cut, which Cycles doesn't re-dice for")
            scene.camera = diced = camera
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
                print(scene)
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
