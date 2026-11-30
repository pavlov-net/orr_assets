"""Renders and checks the Karma CPU references of scenes. Run it with the hython of Houdini 22
or later, which brings husk, pxr, OpenImageIO and numpy:

    hython karma/render.py scenes/calibration/sun.toml [more manifests ...]

For each manifest it writes `<name>.ref/` beside it: `0.exr`, `1.exr`, ... (one replica per
`replicas` of the manifest's `karma-cpu` oracle, each from its own seed), `aovs.exr` (replica
0's albedo, normal and depth), `<k>.usda` (the layer husk rendered replica k from) and
`sidecar.json` (what was rendered, how, by what, and what the checks found). It exits 1 if any
reference fails its checks:
- converged: the replicas agree within the noise a reference may have (`NOISE_RMS` across
  16-pixel tiles, `NOISE_MAX` in any one), so a comparison against it measures the scene and
  not Karma's noise;
- expected: each `[[region]]` with an `expect` (linear Rec.709, a number for every channel or
  one per channel) holds it within the replicas' noise, or a small floor where they have
  almost none. The calibration scenes prove the settings below this way.
Every pixel must be finite, the image must not be black, and the replicas must differ. A reference that fails stays in
`<name>.ref.partial/` and leaves the `<name>.ref/` before it as it was.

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
import shutil
import subprocess
import sys
import time
import tomllib
from pathlib import Path

import numpy as np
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
LUMINANCE = np.array([0.2126, 0.7152, 0.0722])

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

# Render vars: name, source, source type, data type, the format husk writes. The beauty is every
# light path Karma images, as its own beauty is; the AOVs take the sources Karma's render
# settings LOP gives its albedo, normal and camera-space depth.
BEAUTY = ("C", "C.*[LO]", "lpe", "color4f", "color4f")
AOVS = [
    ("albedo", "CDA", "lpe", "color3f", "color3f"),
    ("N", "ray:hitN", "raw", "normal3f", "float3"),
    ("depth", "ray:hitPz", "raw", "float", "float"),
]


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
        elif any(prim.IsA(t) for t in (UsdLux.DomeLight, UsdLux.DomeLight_1, UsdLux.DistantLight)):
            seen[prim.GetPath()] = True
    return seen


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
    if image.nsubimages != 1:
        fail(f"{path}: {image.nsubimages} parts, where a replica has its beauty alone")
    image.specmod().attribute("chromaticities", oiio.TypeDesc("float[8]"), REC709)
    image.specmod().attribute("compression", "zip")
    tmp = path.with_suffix(".tmp.exr")
    if not image.write(str(tmp)):
        fail(f"{tmp}: {image.geterror()}")
    os.replace(tmp, path)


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


def check_aovs(path):
    """Fails unless husk wrote each AOV as a part of its own."""
    image = oiio.ImageInput.open(str(path))
    if image is None:
        fail(f"{path}: {oiio.geterror()}")
    parts = 1
    while image.seek_subimage(parts, 0):
        parts += 1
    image.close()
    if parts != len(AOVS):
        fail(f"{path}: {parts} parts, not the {len(AOVS)} AOVs")


def check_regions(manifest, extent):
    """Fails on a region the checks can't measure, before anything renders."""
    for region in manifest.get("region", []):
        what = f"{manifest['scene']['id']} region {region.get('name')}"
        rect = region.get("rect")
        if not (isinstance(rect, list) and len(rect) == 4
                and all(type(v) is int for v in rect)):
            fail(f"{what}: rect is not 4 integers")
        x0, y0, x1, y1 = rect
        if not (0 <= x0 < x1 <= extent[0] and 0 <= y0 < y1 <= extent[1]):
            fail(f"{what}: rect {rect} is not inside {extent}")
        if "expect" in region:
            expect = region["expect"]
            values = expect if isinstance(expect, list) else [expect]
            if len(values) not in (1, 3) or not all(
                    type(v) in (int, float) and np.isfinite(v) for v in values):
                fail(f"{what}: expect is not 1 or 3 finite numbers")


def mean_and_noise(images, y0, y1, x0, x1):
    """The replicas' pooled mean over rows y0..y1 and columns x0..x1, per channel, and its
    noise: each pixel's variance across the replicas, as Karma's pixels are independent, over
    every sample of the mean."""
    block = np.stack([im[y0:y1, x0:x1] for im in images])
    n = block.shape[0] * block.shape[1] * block.shape[2]
    return block.mean(axis=(0, 1, 2)), np.sqrt(block.var(axis=0, ddof=1).mean(axis=(0, 1)) / n)


def check(images, regions):
    """The reference's checks, as the module's doc states them."""
    finite = all(np.isfinite(im).all() for im in images)
    distinct = all(not np.array_equal(a, b, equal_nan=True)
                   for i, a in enumerate(images) for b in images[i + 1:])
    floor = DARK * float(np.mean([im.mean(axis=(0, 1)) @ LUMINANCE for im in images]))
    black = finite and not floor > 0.0
    if not finite or black:
        return {"passed": False, "finite": finite, "distinct": distinct, "black": black,
                "converged": False, "noise_rms": None, "noise_max": None, "regions": []}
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
        if "expect" not in region:
            continue
        x0, y0, x1, y1 = region["rect"]
        expect = np.broadcast_to(np.asarray(region["expect"], dtype=np.float64), (3,))
        mean, noise = mean_and_noise(images, y0, y1, x0, x1)
        allowed = np.maximum(EXPECT_SIGMAS * noise,
                             EXPECT_FLOOR * max(float(expect @ LUMINANCE), floor))
        results.append({
            "name": region["name"],
            "mean": mean.tolist(),
            "expect": expect.tolist(),
            "noise": noise.tolist(),
            "allowed": allowed.tolist(),
            "passed": bool((np.abs(mean - expect) <= allowed).all()),
        })

    converged = noise_rms <= NOISE_RMS and noise_max <= NOISE_MAX
    return {
        "passed": distinct and converged and all(r["passed"] for r in results),
        "finite": finite,
        "distinct": distinct,
        "black": False,
        "converged": converged,
        "noise_rms": noise_rms,
        "noise_max": noise_max,
        "regions": results,
    }


def render(manifest_path, husk, provenance):
    manifest_path = manifest_path.resolve()
    manifest = tomllib.loads(manifest_path.read_text())
    scene_id = manifest["scene"]["id"]
    scene = manifest_path.parent / manifest["scene"]["usd"]
    extent = manifest["render"]["extent"]
    oracle = karma_oracle(manifest)
    spp, replicas = oracle["spp"], oracle["replicas"]
    if replicas < 2:
        fail(f"{scene_id}: {replicas} replicas; the convergence check compares at least 2")

    check_regions(manifest, extent)
    stage = Usd.Stage.Open(str(scene))
    camera = scene_camera(stage, extent)
    seen = light_visibility(stage)

    # Rendered beside the reference it replaces, which stays until this one passes.
    done = manifest_path.parent / f"{manifest_path.stem}.ref"
    out = done.with_name(done.name + ".partial")
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir()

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
        set_chromaticities(out / f"{k}.exr")
        if k == 0:
            check_aovs(out / "aovs.exr")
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
    images = [read_rgb(out / f) for f in sidecar["replicas"]]
    checks = sidecar["checks"] = check(images, manifest.get("region", []))
    (out / "sidecar.json").write_text(json.dumps(sidecar, indent=2) + "\n")
    if not checks["passed"]:
        print(f"{scene_id}: FAILED, kept in {out}: {json.dumps(checks)}")
        return False
    # The old reference moves aside first, so a file held open in it can't leave half of it.
    old = done.with_name(done.name + ".old")
    shutil.rmtree(old, ignore_errors=True)
    if done.exists():
        os.replace(done, old)
    os.replace(out, done)
    shutil.rmtree(old, ignore_errors=True)
    print(f"{scene_id}: passed, noise {checks['noise_rms']:.2%} rms, {checks['noise_max']:.2%} in "
          "the worst tile")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("manifests", nargs="+", type=Path)
    args = parser.parse_args()
    husk = husk_path()
    # husk exits with status 1 after printing its version.
    result = subprocess.run([str(husk), "--version"], capture_output=True, text=True)
    version = result.stdout.strip()
    if " version " not in version:
        fail(f"husk --version printed {version!r}, {result.stderr.strip()!r}")
    provenance = {
        "karma_version": version,
        "ocio_config": check_rendering_space(),
        "rendering_space": RENDERING_SPACE,
        "script_commit": git("rev-parse", "HEAD"),
        # Whether the script differs from that commit, which then doesn't name what made this.
        "script_dirty": bool(git("status", "--porcelain", "--", "karma")),
    }
    passed = [render(manifest, husk, provenance) for manifest in args.manifests]
    sys.exit(0 if all(passed) else 1)


if __name__ == "__main__":
    main()
