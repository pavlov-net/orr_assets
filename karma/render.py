"""Renders the Karma CPU references of scenes, for `admit` in an orr checkout to check before a
release takes them. Run it with Houdini's hython, which brings husk, pxr and OpenImageIO:

    hython karma/render.py scenes/calibration/sun.toml [more manifests ...]

For each manifest it writes `<name>.ref/` beside it: `0.exr`, `1.exr`, ... (one replica per
`replicas` of the manifest's `karma-cpu` oracle, each from its own seed), `aovs.exr` (replica
0's albedo, normal and depth) and `sidecar.json` (what was rendered, how, and by what). Then run
`cargo run -p tests --bin admit -- <manifest>` from an orr checkout. `<k>.usda` is the layer
husk rendered replica k from.

The settings make Karma render what orr's reference mode does, with nothing that biases it:
- a fixed number of samples in every pixel (`spp`), one indirect ray per bounce, no adaptive
  sampling, path guiding off;
- a 1-pixel box pixel filter, as orr's reference jitters its samples within the pixel;
- no color limit, so bright samples keep their value as orr's reference radiance does;
- no roughness clamping along a path, and caustics traced, not faked;
- ray depth limits of 64 of each kind, as orr's reference has no roulette before 64 bounces
  and at least 64 dielectric vertices;
- the camera sees domes and distant light discs, as orr's sky pixels do, and not sphere or rect
  lights, which orr's camera rays pass through;
- no headlight, which husk otherwise adds to a scene it finds no lights in.

Each replica is linear, scene-referred radiance in nits, in Karma's rendering space, which the
script requires to be linear Rec.709 (USD's default color space, so authored colors pass
unconverted); its EXR states so in `chromaticities`.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import tomllib
from pathlib import Path

import OpenImageIO as oiio
import PyOpenColorIO as ocio
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux

REPO = Path(__file__).resolve().parent.parent
RENDERER = "BRAY_HdKarma"
DEPTH = 64.0
# Karma has no switch to turn its color limit off: this is far above any radiance, with room
# left before a float overflows.
NO_LIMIT = 1e30
REC709 = (0.64, 0.33, 0.30, 0.60, 0.15, 0.06, 0.3127, 0.3290)
RENDERING_SPACE = "Linear Rec.709 (sRGB)"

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
    "karma:object:diffuselimit": (Sdf.ValueTypeNames.Float, DEPTH),
    "karma:object:reflectlimit": (Sdf.ValueTypeNames.Float, DEPTH),
    "karma:object:refractlimit": (Sdf.ValueTypeNames.Float, DEPTH),
    "karma:object:volumelimit": (Sdf.ValueTypeNames.Float, DEPTH),
    "karma:object:ssslimit": (Sdf.ValueTypeNames.Float, DEPTH),
}

# Render vars: name, source, source type, data type. The beauty is every light path Karma
# images, as its own beauty is.
BEAUTY = ("C", "C.*[LO]", "lpe", "color4f")
AOVS = [
    ("albedo", "albedo", "raw", "color3f"),
    ("N", "N", "raw", "normal3f"),
    ("depth", "Pz", "raw", "float"),
]
FORMATS = {"color4f": "color4f", "color3f": "color3f", "normal3f": "vector3f", "float": "float"}


def fail(msg):
    sys.exit(f"render.py: {msg}")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(*args):
    return subprocess.run(["git", "-C", str(REPO), *args], check=True, capture_output=True,
                          text=True).stdout.strip()


def husk_path():
    hfs = os.environ.get("HFS")
    if not hfs:
        fail("HFS is not set: run this with Houdini's hython")
    return Path(hfs) / "bin" / ("husk.exe" if os.name == "nt" else "husk")


def check_rendering_space():
    config = ocio.GetCurrentConfig()
    space = config.getColorSpace(ocio.ROLE_SCENE_LINEAR)
    if space is None or space.getName() != RENDERING_SPACE:
        fail(f"OCIO's scene_linear role is {space and space.getName()}, not {RENDERING_SPACE}: "
             "scene colors would not be linear Rec.709")
    return config.getName()


def karma_oracle(manifest):
    oracles = [o for o in manifest.get("oracle", []) if o.get("kind") == "karma-cpu"]
    if len(oracles) != 1:
        fail(f"{manifest['scene']['id']}: {len(oracles)} karma-cpu oracles, not 1")
    return oracles[0]


def scene_camera(stage, extent):
    cameras = [p for p in stage.Traverse() if p.IsA(UsdGeom.Camera)]
    if len(cameras) != 1:
        fail(f"{stage.GetRootLayer().identifier}: {len(cameras)} cameras, not 1")
    camera = UsdGeom.Camera(cameras[0])
    aperture = (camera.GetHorizontalApertureAttr().Get()
                / camera.GetVerticalApertureAttr().Get())
    if abs(aperture / (extent[0] / extent[1]) - 1.0) > 1e-4:
        fail(f"{camera.GetPath()}: aperture aspect {aperture} is not the extent's")
    for name in camera.GetSchemaAttributeNames():
        if name.startswith("exposure") and camera.GetPrim().GetAttribute(name).HasAuthoredValue():
            fail(f"{camera.GetPath()}: {name} is authored; references are scene-referred")
    return camera.GetPath()


def light_visibility(stage):
    """Whether the camera sees each light: domes and distant lights it does, as orr's sky pixels
    show them; sphere, rect, disk and cylinder lights it does not, as orr's camera rays pass
    through them. Mesh lights are meshes, which the camera sees as it sees any."""
    seen = {}
    for prim in stage.Traverse():
        if prim.IsA(UsdLux.BoundableLightBase):
            seen[prim.GetPath()] = False
        elif prim.IsA(UsdLux.DomeLight) or prim.IsA(UsdLux.DomeLight_1) \
                or prim.IsA(UsdLux.DistantLight):
            seen[prim.GetPath()] = True
    return seen


def targets(prim, name, paths):
    Sdf.RelationshipSpec(prim, name, custom=False).targetPathList.explicitItems = paths


def add_product(product, vars_scope, product_name, render_vars):
    paths = []
    for name, source, source_type, data_type in render_vars:
        path = vars_scope.path.AppendChild(name)
        var = Sdf.PrimSpec(vars_scope, name, Sdf.SpecifierDef, "RenderVar")
        attrs = [
            ("sourceName", Sdf.ValueTypeNames.String, source),
            ("sourceType", Sdf.ValueTypeNames.Token, source_type),
            ("dataType", Sdf.ValueTypeNames.Token, data_type),
            ("driver:parameters:aov:name", Sdf.ValueTypeNames.String, name),
            ("driver:parameters:aov:format", Sdf.ValueTypeNames.String, FORMATS[data_type]),
            # Each pixel the mean of its own samples.
            ("driver:parameters:aov:karma:filter", Sdf.ValueTypeNames.String, '["ubox", {}]'),
        ]
        for attr_name, ty, value in attrs:
            Sdf.AttributeSpec(var, attr_name, ty).default = value
        paths.append(path)
    Sdf.AttributeSpec(product, "productName", Sdf.ValueTypeNames.Token).default = product_name
    Sdf.AttributeSpec(product, "productType", Sdf.ValueTypeNames.Token).default = "raster"
    targets(product, "orderedVars", paths)


def settings_layer(path, scene, camera, extent, spp, outputs, seen):
    """The layer husk renders: the scene as a sublayer, its render settings, and the lights'
    camera visibility. `outputs` maps each product's file name to its render vars."""
    layer = Sdf.Layer.CreateNew(str(path))
    layer.subLayerPaths.append(os.path.relpath(scene, path.parent).replace(os.sep, "/"))
    render = Sdf.PrimSpec(layer, "Render", Sdf.SpecifierDef, "Scope")
    settings = Sdf.PrimSpec(render, "Settings", Sdf.SpecifierDef, "RenderSettings")
    targets(settings, "camera", [camera])
    Sdf.AttributeSpec(settings, "resolution", Sdf.ValueTypeNames.Int2).default = Gf.Vec2i(*extent)
    Sdf.AttributeSpec(settings, "pixelAspectRatio", Sdf.ValueTypeNames.Float).default = 1.0
    Sdf.AttributeSpec(settings, "karma:global:pathtracedsamples",
                      Sdf.ValueTypeNames.Int).default = spp
    for name, (ty, value) in SETTINGS.items():
        Sdf.AttributeSpec(settings, name, ty).default = value
    products = []
    vars_scope = Sdf.PrimSpec(render, "Vars", Sdf.SpecifierDef, "Scope")
    for i, (file_name, render_vars) in enumerate(outputs.items()):
        product = Sdf.PrimSpec(render, f"Product{i}", Sdf.SpecifierDef, "RenderProduct")
        add_product(product, vars_scope, file_name, render_vars)
        products.append(product.path)
    targets(settings, "products", products)
    for light, visible in seen.items():
        spec = Sdf.CreatePrimInLayer(layer, light)
        spec.specifier = Sdf.SpecifierOver
        Sdf.AttributeSpec(spec, "inputs:karma:light:renderlightgeo",
                          Sdf.ValueTypeNames.Bool).default = visible
    layer.Save()


def set_chromaticities(path):
    image = oiio.ImageBuf(str(path))
    if not image.read(force=True):
        fail(f"{path}: {image.geterror()}")
    image.specmod().attribute("chromaticities", oiio.TypeDesc("float[8]"), REC709)
    image.specmod().attribute("compression", "zip")
    tmp = path.with_suffix(".tmp.exr")
    if not image.write(str(tmp)):
        fail(f"{tmp}: {image.geterror()}")
    os.replace(tmp, path)


def render(manifest_path, husk, provenance):
    manifest_path = manifest_path.resolve()
    manifest = tomllib.loads(manifest_path.read_text())
    scene_id = manifest["scene"]["id"]
    scene = manifest_path.parent / manifest["scene"]["usd"]
    extent = manifest["render"]["extent"]
    oracle = karma_oracle(manifest)
    spp, replicas = oracle["spp"], oracle["replicas"]
    if replicas < 2:
        fail(f"{scene_id}: {replicas} replicas; admission compares at least 2")

    stage = Usd.Stage.Open(str(scene))
    camera = scene_camera(stage, extent)
    seen = light_visibility(stage)

    out = manifest_path.parent / f"{manifest_path.stem}.ref"
    out.mkdir(exist_ok=True)
    for old in out.iterdir():
        old.unlink()

    seeds = list(range(replicas))
    seconds = []
    for k, seed in enumerate(seeds):
        outputs = {f"{k}.exr": [BEAUTY]}
        if k == 0:
            outputs["aovs.exr"] = AOVS
        layer = out / f"{k}.usda"
        settings_layer(layer, scene, camera, extent, spp, outputs, seen)
        command = [str(husk), "--renderer", RENDERER, "--settings", "/Render/Settings",
                   "--lock-random", str(seed), "--headlight", "none", "--ocio", "0",
                   "--no-mplay", "--verbose", "1", str(layer)]
        start = time.monotonic()
        subprocess.run(command, check=True, cwd=out)
        seconds.append(time.monotonic() - start)
        for name in outputs:
            set_chromaticities(out / name)
        print(f"{scene_id}: replica {k} (seed {seed}) in {seconds[-1]:.1f} s")

    sidecar = {
        "scene": scene_id,
        "oracle": "karma-cpu",
        "renderer": RENDERER,
        "usd_sha256": sha256(scene),
        "manifest_sha256": sha256(manifest_path),
        "extent": extent,
        "spp": spp,
        "seeds": seeds,
        "render_seconds": seconds,
        "replicas": [f"{k}.exr" for k in range(replicas)],
        "aovs": {"file": "aovs.exr", "replica": 0, "planes": [v[0] for v in AOVS]},
        "settings": {name: value for name, (_, value) in SETTINGS.items()}
        | {"karma:global:pathtracedsamples": spp},
        "lights_seen_by_camera": {str(p): v for p, v in seen.items()},
        "chromaticities": REC709,
    } | provenance
    (out / "sidecar.json").write_text(json.dumps(sidecar, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("manifests", nargs="+", type=Path)
    args = parser.parse_args()
    husk = husk_path()
    version = subprocess.run([str(husk), "--version"], check=True, capture_output=True,
                             text=True).stdout.strip()
    provenance = {
        "karma_version": version,
        "ocio_config": check_rendering_space(),
        "rendering_space": RENDERING_SPACE,
        "script_commit": git("rev-parse", "HEAD"),
        # Whether the script differs from that commit, which then doesn't name what made this.
        "script_dirty": bool(git("status", "--porcelain", "--", "karma")),
    }
    for manifest in args.manifests:
        render(manifest, husk, provenance)


if __name__ == "__main__":
    main()
