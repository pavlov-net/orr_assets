"""Renders and checks the Karma CPU references of scenes. Run it with the hython of Houdini 22
or later, which brings husk, pxr, OpenImageIO and numpy:

    hython tools/render_karma.py scenes/calibration/sun.usda [more scenes ...]
    hython tools/render_karma.py --stale scenes/calibration/*.usda

A scene's test data is in its layer header, under `customLayerData`'s `orr` dictionary: its
`id`, `tags`, `extent` [width, height], either `render` (`spp`, and `replicas`, at least 2:
the settings every renderer's references take) or `furnace` (a radiance every pixel reads,
which needs no rendered reference, so the script skips it), and optional `regions`: one
dictionary per region, named as an identifier, with `rect` [x0, y0, x1, y1] in pixels
(top-left origin, half-open) and `expect`, a closed-form value of 1 or 3 numbers. Optional
`gates` belong to orr and the script ignores them. A still scene has one camera, and a shot the
cameras its header names. The script renders nothing until every scene passes
tools/lint_scenes.py's checks.

A scene with `render` settings may be a temporal shot, with a `shot` dictionary that orr's
module `tests/src/render/shot.rs` describes. Its reference is one per frame its `references`
lists: the stage at that time code, from the camera the shot's events have cut to by then, with
each light an event has scaled by then at that scale of its intensity. Each state passes the
checks below, but a moving frame (one within a motion, which orr judges against its own
reference) renders `render`'s optional `moving_spp` and needn't converge: orr takes a
reference's noise out of the error it measures, so a noisier one costs it precision, not
accuracy, and a motion's frames are many.
Its replicas go into one multi-part `frames.exr`, a part per state and replica named
`f<frame>.<k>`, state after state in frame order, so a release carries one file for the shot's
frames. The rest of a state's files are named for its frame, `f<frame>.aovs.exr` and
`f<frame>.<k>.usda`, beside one `sidecar.json` that lists the states in frame order, with
`frames.exr` as its `replicas` and its parts' names as `parts`.

Scenes live under `scenes/`, and each one's reference goes to the same path under
`build/karma/`, with `.ref` for `.usda` (`build/karma/lights/point.ref/` for
`scenes/lights/point.usda`): `0.exr`, `1.exr`, ... (one replica per `replicas`, each from its
own seed), `aovs.exr` (replica 0's albedo, normal and depth), `<k>.usda` (the layer husk
rendered replica k from) and `sidecar.json` (what was rendered, how, by what, and what the
checks found). Its `render_key` hashes what the pixels depend on: the
scene without its test data, every file it reads, the layer husk reads with the settings
below, husk's flags, Karma's version, and OCIO's matrix into the rendering space. Editing its
id, tags, regions or gates, or the layer's `doc`, leaves the key as it was. `--stale` lists
the scenes whose reference is missing a file, has another key, or was checked against other
regions or criteria, and renders nothing.

Rendering exits 1 if any reference fails its checks:
- converged: the replicas agree within the noise a reference may have (`NOISE_RMS` across
  16-pixel tiles, `NOISE_MAX` in any one), so a comparison against it measures the scene and
  not Karma's noise;
- expected: each region's `expect` (linear Rec.709, `[v]` for every channel alike or
  `[r, g, b]`) holds within the replicas' noise, or a small floor where they have almost
  none. The calibration scenes prove the settings below this way.
Every pixel must be finite, the image must not be black, and the replicas must differ. A
reference that fails stays in `<name>.ref.partial/` beside it and leaves the reference before it
as it was. Deleting `build/` removes every reference.

The settings make Karma render what orr's reference mode does, with nothing that biases it:
- a fixed number of samples in every pixel (`spp`), one indirect ray per bounce, no adaptive
  sampling, path guiding off;
- a 1-pixel box pixel filter, as orr's reference jitters its samples within the pixel;
- no color limit, so bright samples keep their value as orr's reference radiance does;
- no roughness clamping along a path, and caustics traced, not faked;
- a path leaving a solid dielectric reflects at its inner face too, as orr's does, which
  Karma skips by default;
- shadow rays start at the hit, where Karma would move them off meshes with smooth normals;
- direct light through a refracting surface from lights on either side of it, where Karma
  would take only those on the side its normal faces;
- ray depth limits of 64 of each kind, as orr's reference has no roulette before 64 bounces
  and at least 64 dielectric vertices, and a path that reaches one stops there, where Karma
  would let it through the surface as if thin-walled;
- the camera sees domes and distant light discs, as orr's sky pixels do, and not sphere or rect
  lights, which orr's camera rays pass through;
- a SphereLight with `treatAsPoint` emits as the sphere it stands for, as orr reads it;
- no headlight, which husk otherwise adds to a scene it finds no lights in;
- `open_pbr_surface`'s `transmission_depth` and `subsurface_radius` in meters, as Karma reads
  them, where OpenPBR states them in centimeters.

Karma renders in linear Rec.2020, orr's working space, so that it multiplies colors where orr
does: the script gives husk Houdini's OCIO config with that as its scene_linear role. Karma
takes a color with no color space as already in that space, where USD and orr take it as
linear Rec.709, so every color in a scene must have one: the scene's root prim applies
ColorSpaceAPI with `colorSpace:name = "lin_rec709_scene"`, which Karma resolves as USD does.
Karma converts textures from linear Rec.709 whatever they state. Each replica is linear,
scene-referred radiance in nits, in linear Rec.2020, as its EXR's `chromaticities` say. Its
header keeps only the attributes `EXR_ATTRIBUTES` names: husk's others record the host, the
user, local paths and the hardware, which no published file holds. The sidecar records husk's
version number alone, as husk prints its own path with it.
"""

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import OpenImageIO as oiio
import PyOpenColorIO as ocio
from lint_scenes import AUTHORED_SPACE, SceneError, lint, shot_state
from lint_scenes import moving as is_moving
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade, UsdUtils

REPO = Path(__file__).resolve().parent.parent
RENDERER = "BRAY_HdKarma"
DEPTH = 64.0
# Karma has no switch to turn its color limit off: this is far above any radiance, with room
# left before a float overflows.
NO_LIMIT = 1e30
REC2020 = (0.708, 0.292, 0.170, 0.797, 0.131, 0.046, 0.3127, 0.3290)
OPEN_PBR = "ND_open_pbr_surface_surfaceshader"
# `open_pbr_surface` lengths, which OpenPBR states in centimeters and Karma reads in meters,
# with their defaults.
LENGTHS = {"transmission_depth": 0.0, "subsurface_radius": 1.0}
CENTIMETER = 0.01
# The header attributes a reference's EXRs keep. husk also writes the host, the user, local paths
# and the hardware, which no published file may hold, and the run's memory and times.
EXR_ATTRIBUTES = {
    "chromaticities",
    "compression",
    "name",
    "oiio:subimagename",
    "PixelAspectRatio",
    "screenWindowCenter",
    "screenWindowWidth",
    "Software",
}
# orr's working space, and so Karma's rendering space, by OCIO's aliases.
RENDERING_SPACE = "lin_rec2020_scene"
LUMINANCE = np.array([0.2627, 0.6780, 0.0593])
# Linear Rec.709 to linear Rec.2020 (ITU-R BT.2087).
BT2087 = np.array(
    [
        [0.6274039, 0.3292830, 0.0433131],
        [0.0690973, 0.9195404, 0.0113623],
        [0.0163914, 0.0880133, 0.8955953],
    ]
)

TILE = 16
# A reference's noise, as a share of the light it measures: across all tiles, and in its worst
# tile. A scene that fails needs more spp.
NOISE_RMS = 0.005
NOISE_MAX = 0.02
# Where a tile or region is dark, the share is of this share of the image's mean instead.
DARK = 0.05
# The share an expect may miss by where the replicas' noise is smaller still.
EXPECT_FLOOR = 1e-3
EXPECT_SIGMAS = 4.0
CRITERIA = {
    "tile": TILE,
    "noise_rms": NOISE_RMS,
    "noise_max": NOISE_MAX,
    "dark": DARK,
    "expect_floor": EXPECT_FLOOR,
    "expect_sigmas": EXPECT_SIGMAS,
}

# Attributes on the RenderSettings prim. The karma:object ones are fallbacks every prim takes
# where it states none, and scenes state none.
SETTINGS = {
    "karma:global:convergence_mode": (Sdf.ValueTypeNames.Token, "Path Traced"),
    "karma:global:pixeloracle": (Sdf.ValueTypeNames.String, '["uniform", {}]'),
    "karma:global:pixelfilter": (Sdf.ValueTypeNames.String, "box"),
    "karma:global:pixelfilterscale": (Sdf.ValueTypeNames.Float, 1.0),
    "karma:global:colorlimit": (Sdf.ValueTypeNames.Float, NO_LIMIT),
    "karma:global:colorlimitindlinked": (Sdf.ValueTypeNames.Bool, False),
    "karma:global:colorlimitindirect": (Sdf.ValueTypeNames.Float, NO_LIMIT),
    "karma:global:constrainmaxrough": (Sdf.ValueTypeNames.Bool, False),
    "karma:global:guiding_enable": (Sdf.ValueTypeNames.Bool, False),
    "karma:object:causticsenable": (Sdf.ValueTypeNames.Bool, True),
    "karma:object:causticsroughnessclamp": (Sdf.ValueTypeNames.Float, 0.0),
    "karma:object:internalreflectenable": (Sdf.ValueTypeNames.Bool, True),
    # Fix Shadow Terminator.
    "karma:object:smoothp": (Sdf.ValueTypeNames.Bool, False),
    # Direct Refraction Subset.
    "karma:object:lightsubset": (Sdf.ValueTypeNames.Token, "Both"),
    "karma:object:thinwallatrefractlimit": (Sdf.ValueTypeNames.Bool, False),
    "karma:object:diffuselimit": (Sdf.ValueTypeNames.Float, DEPTH),
    "karma:object:reflectlimit": (Sdf.ValueTypeNames.Float, DEPTH),
    "karma:object:refractlimit": (Sdf.ValueTypeNames.Float, DEPTH),
    "karma:object:volumelimit": (Sdf.ValueTypeNames.Float, DEPTH),
    "karma:object:ssslimit": (Sdf.ValueTypeNames.Float, DEPTH),
}

# Render vars: name, source, source type, data type, the format husk writes. The beauty is every
# light path Karma images, as its own beauty is; the AOVs take the sources Karma's render
# settings LOP gives its albedo, normal and camera-space depth.
BEAUTY = ("C", "C.*[LO]", "lpe", "color4f", "color4f")
# husk's flags but the seed, the layer and its log.
HUSK_FLAGS = [
    "--renderer",
    RENDERER,
    "--settings",
    "/Render/Settings",
    "--headlight",
    "none",
    "--ocio",
    "0",
    # husk renders the stage's whole time code range otherwise.
    "--frame-count",
    "1",
    # A summary of Karma's warnings, such as an input it doesn't support, after the render.
    "--error-summary",
    "force",
]
AOVS = [
    ("albedo", "CDA", "lpe", "color3f", "color3f"),
    ("N", "ray:hitN", "raw", "normal3f", "float3"),
    ("depth", "ray:hitPz", "raw", "float", "float"),
]


def fail(msg):
    sys.exit(f"render_karma.py: {msg}")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(*args):
    return subprocess.run(
        ["git", "-C", str(REPO), *args], check=True, capture_output=True, text=True
    ).stdout.strip()


def husk_path():
    hfs = os.environ.get("HFS")
    if not hfs:
        fail("HFS is not set: run this with Houdini's hython")
    return Path(hfs) / "bin" / ("husk.exe" if os.name == "nt" else "husk")


def husk_version():
    """husk's path and its version, such as `22.0.508`, which is Houdini's and Karma's. husk
    prints its own path before the version, which nothing records."""
    husk = husk_path()
    # husk exits with status 1 after printing its version.
    result = subprocess.run([str(husk), "--version"], capture_output=True, text=True, check=False)
    printed = result.stdout.strip()
    if " version " not in printed:
        fail(f"husk --version printed {printed!r}, {result.stderr.strip()!r}")
    return husk, printed.rsplit(" version ", 1)[1].split()[0]


def rendering_config(directory):
    """Writes Houdini's OCIO config with linear Rec.2020 as its scene_linear role, which Karma
    renders in, to `directory`. Returns its path, its name, and the matrix from linear Rec.709
    to linear Rec.2020."""
    if not os.environ.get("OCIO"):
        fail("OCIO is not set: run this with Houdini's hython")
    config = ocio.Config.CreateFromFile(os.environ["OCIO"])
    for name in (RENDERING_SPACE, AUTHORED_SPACE):
        if config.getColorSpace(name) is None:
            fail(f"OCIO config {config.getName()} has no {name}")
    config.setRole(ocio.ROLE_SCENE_LINEAR, config.getColorSpace(RENDERING_SPACE).getName())
    # The copy lives elsewhere, so the files the config reads are found where they are.
    paths = list(config.getSearchPaths())
    config.clearSearchPaths()
    for search_path in paths:
        if not (os.path.isabs(search_path) or search_path.startswith("$")):
            search_path = os.path.join(config.getWorkingDir(), search_path)
        config.addSearchPath(search_path)
    if config.getWorkingDir():
        config.addSearchPath(config.getWorkingDir())
    config.setName(f"{config.getName()}, scene_linear {RENDERING_SPACE}")
    config.validate()
    path = Path(directory) / "rendering.ocio"
    path.write_text(config.serialize())
    written = ocio.Config.CreateFromFile(str(path))
    if (
        written.getColorSpace(ocio.ROLE_SCENE_LINEAR).getName()
        != written.getColorSpace(RENDERING_SPACE).getName()
    ):
        fail(f"{path}: scene_linear is not {RENDERING_SPACE}")
    to_rendering = config.getProcessor(AUTHORED_SPACE, RENDERING_SPACE).getDefaultCPUProcessor()
    matrix = np.array(
        [to_rendering.applyRGB([float(i == c) for i in range(3)]) for c in range(3)]
    ).T
    if np.abs(matrix - BT2087).max() > 1e-5:
        fail(
            f"OCIO's {AUTHORED_SPACE} to {RENDERING_SPACE} is {matrix.tolist()}, not BT.2087's, "
            "which scenes' expects take"
        )
    return path, config.getName(), matrix


def seeds(replicas):
    return list(range(replicas))


def outputs(k, prefix=""):
    """Replica k's products: its beauty, and the AOVs with replica 0's. A shot's state names
    them with `prefix`, `f<frame>.`."""
    return {f"{prefix}{k}.exr": [BEAUTY]} | ({f"{prefix}aovs.exr": AOVS} if k == 0 else {})


def render_key(path, header, states, karma_version, matrix):
    """What a reference's pixels depend on, hashed: see the module's doc."""
    key = scene_digest(path)
    # Replica 0's layer of each state holds the settings, the render vars and the light and
    # material overrides. Its path to the scene, hashed above, says only where the reference is
    # written.
    for state in states:
        settings = settings_layer(
            reference_dir(path) / "0.usda",
            path,
            state["camera"],
            header["extent"],
            state["spp"],
            outputs(0, state["prefix"]),
            state["lights"],
            state["materials"],
        )
        settings.subLayerPaths.clear()
        key.update(settings.ExportToString().encode())
    inputs = {
        "seeds": seeds(header["render"]["replicas"]),
        "husk": HUSK_FLAGS,
        "rendering_space": RENDERING_SPACE,
        "to_rendering_space": np.round(matrix, 6).tolist(),
        "karma_version": karma_version,
    }
    if header["shot"] is not None:
        inputs["frames"] = header["shot"]["references"]
    key.update(json.dumps(inputs, sort_keys=True).encode())
    key.update(dependencies_digest(path).encode())
    return key.hexdigest()


def scene_digest(path):
    """A hash of the scene without its test data: its `orr` header and its `doc`."""
    copy = Sdf.Layer.CreateAnonymous(".usda")
    copy.TransferContent(Sdf.Layer.FindOrOpen(str(path)))
    data = dict(copy.customLayerData)
    data.pop("orr", None)
    copy.customLayerData = data
    copy.documentation = ""
    return hashlib.sha256(copy.ExportToString().encode())


def dependencies_digest(path):
    """Every file the scene reads besides itself, by its path from the scene, and its sha256,
    one to a line."""
    layers, assets, unresolved = UsdUtils.ComputeAllDependencies(Sdf.AssetPath(str(path)))
    if unresolved:
        fail(f"{path}: unresolved {list(unresolved)}")
    files = {}
    for file in [layer.realPath for layer in layers] + list(assets):
        file = os.path.realpath(file)
        files[os.path.normcase(file)] = Path(file)
    files.pop(os.path.normcase(os.path.realpath(path)), None)
    lines = []
    for file in sorted(files.values()):
        try:
            name = os.path.relpath(file, path.parent).replace(os.sep, "/")
        except ValueError:  # on another drive
            name = str(file)
        lines.append(f"\n{name} {sha256(file)}")
    return "".join(lines)


def light_overrides(stage):
    """The attributes the script authors over each light, so that Karma lights the scene as
    orr reads it:
    - whether the camera sees the light: domes and distant lights it does, as orr's sky pixels
      show them; sphere, rect, disk and cylinder lights it does not, as orr's camera rays pass
      through them. Mesh lights are meshes, which the camera sees as it sees any.
    - a SphereLight with `treatAsPoint` emits as the sphere it stands for, `L π r²` candela,
      where Karma would take its `L` as the point's candela. UsdLux calls `treatAsPoint` a hint
      a renderer may ignore, so the point lights as its sphere does."""
    overrides = {}
    for prim in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
        if prim.IsA(UsdLux.BoundableLightBase):
            seen = False
        elif any(prim.IsA(t) for t in (UsdLux.DomeLight, UsdLux.DomeLight_1, UsdLux.DistantLight)):
            seen = True
        else:
            continue
        if prim.IsInstanceProxy():
            fail(f"{prim.GetPath()}: a light in an instance, which the script can't override")
        attrs = overrides[prim.GetPath()] = {
            "inputs:karma:light:renderlightgeo": (Sdf.ValueTypeNames.Bool, seen)
        }
        sphere = UsdLux.SphereLight(prim)
        if sphere and sphere.GetTreatAsPointAttr().Get():
            light = UsdLux.LightAPI(prim)
            values = [
                sphere.GetRadiusAttr(),
                sphere.GetTreatAsPointAttr(),
                light.GetIntensityAttr(),
                light.GetNormalizeAttr(),
            ]
            ancestors, up = [], prim
            while not up.IsPseudoRoot():
                ancestors.append(up)
                up = up.GetParent()
            if any(v.GetNumTimeSamples() for v in values) or any(
                UsdGeom.Xformable(a).TransformMightBeTimeVarying()
                for a in ancestors
                if a.IsA(UsdGeom.Xformable)
            ):
                fail(
                    f"{prim.GetPath()}: a point light whose values or transform vary in time, "
                    "which the script reads at one time"
                )
            if light.GetNormalizeAttr().Get():
                fail(f"{prim.GetPath()}: treatAsPoint with normalize, which the script can't map")
            world = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            scales = [
                world.TransformDir(axis).GetLength()
                for axis in (Gf.Vec3d(1, 0, 0), Gf.Vec3d(0, 1, 0), Gf.Vec3d(0, 0, 1))
            ]
            if max(scales) - min(scales) > 1e-6 * max(scales):
                fail(f"{prim.GetPath()}: a point light under a non-uniform scale")
            radius = sphere.GetRadiusAttr().Get() * scales[0]
            if not radius > 0.0:
                fail(f"{prim.GetPath()}: a point light of radius 0, which emits nothing")
            intensity = light.GetIntensityAttr().Get()
            attrs["inputs:intensity"] = (
                Sdf.ValueTypeNames.Float,
                float(intensity * math.pi * radius**2),
            )
    return overrides


def targets(prim, name, paths):
    Sdf.RelationshipSpec(prim, name, custom=False).targetPathList.explicitItems = paths


def add_product(product, vars_scope, product_name, render_vars):
    paths = []
    for name, source, source_type, data_type, file_format in render_vars:
        path = vars_scope.path.AppendChild(name)
        var = Sdf.PrimSpec(vars_scope, name, Sdf.SpecifierDef, "RenderVar")
        attrs = [
            ("sourceName", Sdf.ValueTypeNames.String, source),
            ("sourceType", Sdf.ValueTypeNames.Token, source_type),
            ("dataType", Sdf.ValueTypeNames.Token, data_type),
            ("driver:parameters:aov:husk:name", Sdf.ValueTypeNames.String, name),
            ("driver:parameters:aov:husk:format", Sdf.ValueTypeNames.Token, file_format),
            ("driver:parameters:aov:husk:multiSampled", Sdf.ValueTypeNames.Bool, True),
            # Each pixel the mean of its own samples.
            ("driver:parameters:aov:karma:filter", Sdf.ValueTypeNames.String, '["ubox", {}]'),
        ]
        for attr_name, ty, value in attrs:
            Sdf.AttributeSpec(var, attr_name, ty).default = value
        paths.append(path)
    Sdf.AttributeSpec(product, "productName", Sdf.ValueTypeNames.Token).default = product_name
    Sdf.AttributeSpec(product, "productType", Sdf.ValueTypeNames.Token).default = "raster"
    targets(product, "orderedVars", paths)


def length_overrides(stage):
    """The `open_pbr_surface` lengths in meters, as Karma reads them, over each shader: OpenPBR
    states them in centimeters, a default too."""
    overrides = {}
    for prim in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
        shader = UsdShade.Shader(prim)
        if not shader or shader.GetIdAttr().Get() != OPEN_PBR:
            continue
        if prim.IsInstanceProxy():
            fail(f"{prim.GetPath()}: a shader in an instance, which the script can't override")
        for name, default in LENGTHS.items():
            usd_input = shader.GetInput(name)
            attr = usd_input.GetAttr() if usd_input else None
            if usd_input and usd_input.HasConnectedSource():
                fail(f"{attr.GetPath()}: a connected length, which the script doesn't scale")
            if attr and attr.ValueMightBeTimeVarying():
                fail(f"{attr.GetPath()}: a length that varies in time")
            value = attr.Get() if attr and attr.HasAuthoredValue() else default
            if value:
                attrs = overrides.setdefault(prim.GetPath(), {})
                attrs[f"inputs:{name}"] = (Sdf.ValueTypeNames.Float, float(value * CENTIMETER))
    return overrides


def settings_layer(path, scene, camera, extent, spp, outputs, lights, materials):
    """The layer husk renders: the scene as a sublayer, its render settings and the lights' and
    materials' overrides, for husk to read from `path`. `outputs` maps each product's file name
    to its render vars."""
    layer = Sdf.Layer.CreateAnonymous(".usda")
    # The scene's rate, which otherwise USD's fallback of 24 would scale the scene's time codes
    # by, so that `--frame f` renders time code f.
    layer.timeCodesPerSecond = Sdf.Layer.FindOrOpen(str(scene)).timeCodesPerSecond
    layer.subLayerPaths.append(os.path.relpath(scene, path.parent).replace(os.sep, "/"))
    render = Sdf.PrimSpec(layer, "Render", Sdf.SpecifierDef, "Scope")
    settings = Sdf.PrimSpec(render, "Settings", Sdf.SpecifierDef, "RenderSettings")
    targets(settings, "camera", [camera])
    Sdf.AttributeSpec(settings, "resolution", Sdf.ValueTypeNames.Int2).default = Gf.Vec2i(*extent)
    Sdf.AttributeSpec(settings, "pixelAspectRatio", Sdf.ValueTypeNames.Float).default = 1.0
    Sdf.AttributeSpec(
        settings, "karma:global:pathtracedsamples", Sdf.ValueTypeNames.Int
    ).default = spp
    for name, (ty, value) in SETTINGS.items():
        Sdf.AttributeSpec(settings, name, ty).default = value
    products = []
    vars_scope = Sdf.PrimSpec(render, "Vars", Sdf.SpecifierDef, "Scope")
    for i, (file_name, render_vars) in enumerate(outputs.items()):
        product = Sdf.PrimSpec(render, f"Product{i}", Sdf.SpecifierDef, "RenderProduct")
        add_product(product, vars_scope, file_name, render_vars)
        products.append(product.path)
    targets(settings, "products", products)
    for prim, attrs in [*lights.items(), *materials.items()]:
        spec = Sdf.CreatePrimInLayer(layer, prim)
        spec.specifier = Sdf.SpecifierOver
        for name, (ty, value) in attrs.items():
            Sdf.AttributeSpec(spec, name, ty).default = value
    return layer


def rewrite_exr(path, colors):
    """Rewrites the EXR with Rec.2020 chromaticities on each part that holds a color, and no
    other header attribute than `EXR_ATTRIBUTES`. `colors` maps each part's name, in order, to
    whether it does; a file with other parts fails."""
    parts = len(colors)
    images = []
    for part in range(parts):
        image = oiio.ImageBuf(str(path))
        if not image.read(subimage=part, miplevel=0, force=True):
            fail(f"{path} part {part}: {image.geterror()}")
        images.append(image)
    names = [image.spec().getattribute("oiio:subimagename") for image in images]
    # husk leaves a file's only part unnamed.
    if images[0].nsubimages != parts or (parts > 1 and names != list(colors)):
        fail(f"{path}: parts {names} of {images[0].nsubimages}, not {list(colors)}")
    specs = []
    for image, color in zip(images, colors.values()):
        spec = image.spec()
        for name in [a.name for a in spec.extra_attribs if a.name not in EXR_ATTRIBUTES]:
            spec.erase_attribute(name)
        # An empty DateTime keeps OpenImageIO from stamping the time of this write.
        spec.attribute("DateTime", "")
        if color:
            spec.attribute("chromaticities", oiio.TypeDesc("float[8]"), REC2020)
        else:
            spec.erase_attribute("chromaticities")
        spec.attribute("compression", "zip")
        specs.append(spec)
    tmp = path.with_suffix(".tmp.exr")
    output = oiio.ImageOutput.create(str(tmp))
    if output is None:
        fail(f"{tmp}: {oiio.geterror()}")
    if not output.open(str(tmp), tuple(specs)):
        fail(f"{tmp}: {output.geterror()}")
    for part, (image, spec) in enumerate(zip(images, specs)):
        if part > 0 and not output.open(str(tmp), spec, "AppendSubimage"):
            fail(f"{tmp}: {output.geterror()}")
        if not output.write_image(image.get_pixels(spec.format)):
            fail(f"{tmp}: {output.geterror()}")
    if not output.close():
        fail(f"{tmp}: {output.geterror()}")
    os.replace(tmp, path)


def pack_exr(path, files):
    """Writes `files`, each a single-part EXR, as the parts of one EXR, named as `files` maps
    them, and deletes them."""
    images = []
    for file in files:
        image = oiio.ImageBuf(str(file))
        if not image.read(subimage=0, miplevel=0, force=True):
            fail(f"{file}: {image.geterror()}")
        images.append(image)
    specs = []
    for image, name in zip(images, files.values()):
        spec = image.spec()
        for attribute in [a.name for a in spec.extra_attribs if a.name not in EXR_ATTRIBUTES]:
            spec.erase_attribute(attribute)
        # An empty DateTime keeps OpenImageIO from stamping the time of this write.
        spec.attribute("DateTime", "")
        spec.attribute("oiio:subimagename", name)
        specs.append(spec)
    tmp = path.with_suffix(".tmp.exr")
    output = oiio.ImageOutput.create(str(tmp))
    if output is None:
        fail(f"{tmp}: {oiio.geterror()}")
    if not output.open(str(tmp), tuple(specs)):
        fail(f"{tmp}: {output.geterror()}")
    for part, (image, spec) in enumerate(zip(images, specs)):
        if part > 0 and not output.open(str(tmp), spec, "AppendSubimage"):
            fail(f"{tmp}: {output.geterror()}")
        if not output.write_image(image.get_pixels(spec.format)):
            fail(f"{tmp}: {output.geterror()}")
    if not output.close():
        fail(f"{tmp}: {output.geterror()}")
    os.replace(tmp, path)
    for file in files:
        file.unlink()


def read_rgb(path):
    image = oiio.ImageInput.open(str(path))
    if image is None:
        fail(f"{path}: {oiio.geterror()}")
    pixels = image.read_image(oiio.FLOAT)
    error = image.geterror()
    image.close()
    if pixels is None:
        fail(f"{path}: {error}")
    if pixels.ndim != 3 or pixels.shape[2] < 3:
        fail(f"{path}: no RGB")
    return pixels[:, :, :3].astype(np.float64)


def mean_and_noise(images, y0, y1, x0, x1):
    """The replicas' pooled mean over rows y0..y1 and columns x0..x1, per channel, and its
    noise: each pixel's variance across the replicas, as Karma's pixels are independent, over
    every sample of the mean."""
    block = np.stack([im[y0:y1, x0:x1] for im in images])
    n = block.shape[0] * block.shape[1] * block.shape[2]
    return block.mean(axis=(0, 1, 2)), np.sqrt(block.var(axis=0, ddof=1).mean(axis=(0, 1)) / n)


def check(images, regions, matrix, converge=True):
    """The reference's checks, as the module's doc states them; `converge` false leaves out
    convergence, for a shot's moving frame."""
    finite = all(np.isfinite(im).all() for im in images)
    distinct = all(
        not np.array_equal(a, b, equal_nan=True)
        for i, a in enumerate(images)
        for b in images[i + 1 :]
    )
    floor = DARK * float(np.mean([im.mean(axis=(0, 1)) @ LUMINANCE for im in images]))
    black = finite and not floor > 0.0
    if not finite or black:
        return {
            "passed": False,
            "finite": finite,
            "distinct": distinct,
            "black": black,
            "converged": False,
            "noise_rms": None,
            "noise_max": None,
            "regions": [],
        }
    height, width, _ = images[0].shape

    shares = []
    for y in range(0, height, TILE):
        for x in range(0, width, TILE):
            mean, noise = mean_and_noise(images, y, y + TILE, x, x + TILE)
            shares.append(float(noise @ LUMINANCE) / max(float(mean @ LUMINANCE), floor))
    shares = np.array(shares)
    noise_rms, noise_max = float(np.sqrt(np.mean(shares**2))), float(shares.max())

    results = []
    for region in regions:
        x0, y0, x1, y1 = region["rect"]
        # Expects are linear Rec.709, the image linear Rec.2020.
        expect = matrix @ np.broadcast_to(np.asarray(region["expect"], dtype=np.float64), (3,))
        mean, noise = mean_and_noise(images, y0, y1, x0, x1)
        allowed = np.maximum(
            EXPECT_SIGMAS * noise, EXPECT_FLOOR * max(float(expect @ LUMINANCE), floor)
        )
        results.append(
            {
                "name": region["name"],
                "mean": mean.tolist(),
                "expect_rec2020": expect.tolist(),
                "noise": noise.tolist(),
                "allowed": allowed.tolist(),
                "passed": bool((np.abs(mean - expect) <= allowed).all()),
            }
        )

    converged = noise_rms <= NOISE_RMS and noise_max <= NOISE_MAX
    return {
        "passed": distinct and (converged or not converge) and all(r["passed"] for r in results),
        "finite": finite,
        "distinct": distinct,
        "black": False,
        "converged": converged,
        "noise_rms": noise_rms,
        "noise_max": noise_max,
        "regions": results,
    }


def reference_dir(scene, renderer="karma"):
    """`build/<renderer>/` and the scene's path under `scenes/`, with `.ref` for `.usda`. The
    suffix keeps `a.usda`'s reference from holding `a/b.usda`'s, and `a.ref.partial` from being
    a scene's."""
    scenes = (REPO / "scenes").resolve()
    try:
        relative = scene.relative_to(scenes)
    except ValueError:
        fail(f"{scene}: not under {scenes}")
    return REPO / "build" / renderer / relative.with_suffix(".ref")


def replace(done, out):
    """Puts the passing reference in `out` where `done` is. The old one moves aside first, so a
    file held open in it can't leave half of it."""
    old = done.with_name(done.name + ".old")
    shutil.rmtree(old, ignore_errors=True)
    if done.exists():
        os.replace(done, old)
    os.replace(out, done)
    shutil.rmtree(old, ignore_errors=True)


def states(stage, header, cameras, lights):
    """What Karma renders: the scene, or each state of a shot. Each has its frame (None for a
    still scene's default time), its files' prefix, its camera's path and its light overrides:
    `lights`, with the intensity of each light the shot has scaled by then scaled."""
    shot = header["shot"]
    spp = header["render"]["spp"]
    if shot is None:
        return [
            {
                "frame": None,
                "prefix": "",
                "camera": cameras[None].GetPath(),
                "lights": lights,
                "moving": False,
                "spp": spp,
            }
        ]
    result = []
    for frame in shot["references"]:
        scales, camera = shot_state(shot, frame)
        overrides = {p: dict(attrs) for p, attrs in lights.items()}
        moving = is_moving(shot, frame)
        for path, scale in scales.items():
            prim = stage.GetPrimAtPath(path)
            if not prim or Sdf.Path(path) not in overrides:
                fail(f"{header['id']}: {path}, which an event scales, is no light")
            attrs = overrides[Sdf.Path(path)]
            if "inputs:intensity" in attrs:
                intensity = attrs["inputs:intensity"][1]
            else:
                intensity = UsdLux.LightAPI(prim).GetIntensityAttr().Get()
            attrs["inputs:intensity"] = (Sdf.ValueTypeNames.Float, float(intensity * scale))
        result.append(
            {
                "frame": frame,
                "prefix": f"f{frame}.",
                "camera": cameras[camera].GetPath(),
                "lights": overrides,
                "scales": scales,
                "moving": moving,
                "spp": header["render"].get("moving_spp", spp) if moving else spp,
            }
        )
    return result


def prepare(scene, karma_version, matrix):
    """The scene's header, what Karma renders of it (`states`) and its render key, once
    tools/lint_scenes.py's checks pass."""
    stage, cameras, header = lint(scene)
    if header["render"] is None:
        return header, None, None
    rendered = states(stage, header, cameras, light_overrides(stage))
    materials = length_overrides(stage)
    for state in rendered:
        state["materials"] = materials
    return header, rendered, render_key(scene, header, rendered, karma_version, matrix)


def stale(scene, karma_version, matrix):
    """Whether the scene's Karma reference is missing a file, made from other inputs, or
    checked against other regions or criteria."""
    header, _, key = prepare(scene, karma_version, matrix)
    if key is None:
        return False
    try:
        sidecar = json.loads((reference_dir(scene) / "sidecar.json").read_text())
    except (OSError, ValueError):
        return True
    try:
        aovs = [s["aovs"] for s in sidecar["states"]] if "states" in sidecar else [sidecar["aovs"]]
        files = [*sidecar["replicas"], *(a["file"] for a in aovs)]
        present = all((reference_dir(scene) / f).is_file() for f in files)
    except (KeyError, TypeError):
        return True
    return (
        not present
        or sidecar.get("render_key") != key
        or sidecar.get("regions") != header["regions"]
        or sidecar.get("criteria") != CRITERIA
    )


def render(scene, prepared, husk, ocio_path, matrix, provenance):
    header, rendered, key = prepared
    scene_id, extent = header["id"], header["extent"]
    if key is None:
        print(f"{scene_id}: a furnace scene, which has no Karma reference")
        return True
    spp, replicas = header["render"]["spp"], header["render"]["replicas"]

    # Rendered beside the reference it replaces, which stays until this one passes.
    done = reference_dir(scene)
    out = done.with_name(done.name + ".partial")
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)

    results = []
    for state in rendered:
        prefix, what = state["prefix"], scene_id
        if state["frame"] is not None:
            what = f"{scene_id} frame {state['frame']}"
        frame_flags = [] if state["frame"] is None else ["--frame", str(state["frame"])]
        seconds = []
        for k, seed in enumerate(seeds(replicas)):
            layer = out / f"{prefix}{k}.usda"
            settings_layer(
                layer,
                scene,
                state["camera"],
                extent,
                state["spp"],
                outputs(k, prefix),
                state["lights"],
                state["materials"],
            ).Export(str(layer))
            command = [
                str(husk),
                *HUSK_FLAGS,
                *frame_flags,
                "--lock-random",
                str(seed),
                "--no-mplay",
                "--verbose",
                "1",
                str(layer),
            ]
            start = time.monotonic()
            subprocess.run(command, check=True, cwd=out, env=os.environ | {"OCIO": str(ocio_path)})
            seconds.append(time.monotonic() - start)
            rewrite_exr(out / f"{prefix}{k}.exr", {BEAUTY[0]: True})
            if k == 0:
                aov_colors = {v[0]: v[3].startswith("color") for v in AOVS}
                rewrite_exr(out / f"{prefix}aovs.exr", aov_colors)
            print(f"{what}: replica {k} (seed {seed}) in {seconds[-1]:.1f} s")
        files = [f"{prefix}{k}.exr" for k in range(replicas)]
        images = [read_rgb(out / f) for f in files]
        result = {
            "render_seconds": seconds,
            "replicas": files,
            "aovs": {"file": f"{prefix}aovs.exr", "replica": 0, "planes": [v[0] for v in AOVS]},
            "light_overrides": {
                str(p): {name: value for name, (_, value) in attrs.items()}
                for p, attrs in state["lights"].items()
            },
            "material_overrides": {
                str(p): {name: value for name, (_, value) in attrs.items()}
                for p, attrs in state["materials"].items()
            },
            "checks": check(images, header["regions"], matrix, converge=not state["moving"]),
        }
        if state["frame"] is not None:
            result = {
                "frame": state["frame"],
                "spp": state["spp"],
                "camera": str(state["camera"]),
                "light_scales": state["scales"],
            } | result
        results.append(result)

    sidecar = {
        "scene": scene_id,
        "oracle": "karma",
        "renderer": RENDERER,
        "render_key": key,
        "regions": header["regions"],
        "criteria": CRITERIA,
        "extent": extent,
        "spp": spp,
        "seeds": seeds(replicas),
        "replicas": [f for r in results for f in r["replicas"]],
        "settings": {name: value for name, (_, value) in SETTINGS.items()}
        | {"karma:global:pathtracedsamples": spp},
        "husk_flags": HUSK_FLAGS,
        "chromaticities": REC2020,
    }
    if header["shot"] is None:
        (result,) = results
        sidecar |= {
            k: result[k]
            for k in ("render_seconds", "aovs", "light_overrides", "material_overrides", "checks")
        }
    else:
        parts = {
            out / f: f"f{r['frame']}.{k}" for r in results for k, f in enumerate(r.pop("replicas"))
        }
        pack_exr(out / "frames.exr", parts)
        sidecar["replicas"] = ["frames.exr"]
        sidecar["parts"] = list(parts.values())
        sidecar["states"] = results
        sidecar["checks"] = {"passed": all(r["checks"]["passed"] for r in results)}
    sidecar |= provenance
    (out / "sidecar.json").write_text(json.dumps(sidecar, indent=2) + "\n")
    if not sidecar["checks"]["passed"]:
        failed = [r for r in results if not r["checks"]["passed"]]
        print(f"{scene_id}: FAILED, kept in {out}: {json.dumps([r['checks'] for r in failed])}")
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
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--stale",
        action="store_true",
        help="list the scenes whose reference needs rendering, and render none",
    )
    parser.add_argument("scenes", nargs="+", type=Path)
    args = parser.parse_args()
    scenes = [scene.resolve() for scene in args.scenes]
    husk, version = husk_version()
    ocio_dir = tempfile.TemporaryDirectory()
    ocio_path, ocio_name, matrix = rendering_config(ocio_dir.name)
    if args.stale:
        for scene in scenes:
            if stale(scene, version, matrix):
                print(scene)
        return
    provenance = {
        "karma_version": version,
        "ocio_config": ocio_name,
        "rendering_space": RENDERING_SPACE,
        "script_commit": git("rev-parse", "HEAD"),
        # Whether the script differs from that commit, which then doesn't name what made this.
        "script_dirty": bool(
            git(
                "status",
                "--porcelain",
                "--",
                str(Path(__file__).resolve()),
                str(Path(__file__).resolve().with_name("lint_scenes.py")),
            )
        ),
    }
    # Every scene first, so that a bad one fails before anything renders.
    prepared = [prepare(scene, version, matrix) for scene in scenes]
    passed = [
        render(scene, p, husk, ocio_path, matrix, provenance) for scene, p in zip(scenes, prepared)
    ]
    sys.exit(0 if all(passed) else 1)


if __name__ == "__main__":
    try:
        main()
    except SceneError as e:
        fail(str(e))
