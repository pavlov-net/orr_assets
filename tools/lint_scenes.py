"""Checks test scenes before anything renders them, wherever they were authored. Run it with any
Python that has pxr and numpy (hython has both):

    python tools/lint_scenes.py              # every scene under scenes/
    python tools/lint_scenes.py a.usda b.usda

A scene passes when:
- its layer header holds valid test data (customLayerData's `orr`: see tools/render_karma.py);
- it has one camera, whose aperture has the extent's aspect and which authors no exposure;
- every color states its color space, as Karma reads a color without one as its rendering space
  where USD and orr read it as linear Rec.709;
- every prim that binds a material applies MaterialBindingAPI, without which Karma ignores the
  binding where orr follows it;
- each region sees one thing: the camera ray through every pixel center of its rect first hits
  the same mesh, or every one hits nothing. A region over a silhouette, or over the wrong
  object, fails where the silhouette crosses a pixel center. A scene with regions draws only
  polygon meshes (subdivisionScheme "none"), and no PointInstancer.

It prints each failing scene's first problem and exits 1 if any scene failed.
tools/render_karma.py runs these checks before it renders anything.
"""

import re
import sys
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Tf, Usd, UsdGeom, UsdShade

REPO = Path(__file__).resolve().parent.parent
# The space USD takes a color without a color space to be in.
AUTHORED_SPACE = "lin_rec709_scene"


class SceneError(Exception):
    pass


def ints(value, n):
    """`value` as a list of `n` ints, or None."""
    try:
        values = list(value)
    except TypeError:
        return None
    if len(values) != n or not all(type(v) is int for v in values):
        return None
    return values


def read_header(path):
    """The scene's test data, checked so that nothing fails on it after rendering starts."""
    layer = Sdf.Layer.FindOrOpen(str(path))
    if layer is None:
        raise SceneError(f"{path}: not a USD layer")
    header = layer.customLayerData.get("orr")
    if not isinstance(header, dict):
        raise SceneError(f"{path}: no customLayerData orr dictionary")
    scene_id = header.get("id")
    if not isinstance(scene_id, str) or not scene_id:
        raise SceneError(f"{path}: no id")
    extent = ints(header.get("extent"), 2)
    if extent is None or min(extent) < 1:
        raise SceneError(f"{scene_id}: extent is not 2 positive integers")
    karma = header.get("karma")
    if ("furnace" in header) == (karma is not None):
        raise SceneError(f"{scene_id}: needs one of karma and furnace")
    furnace = header.get("furnace", 1.0)
    if type(furnace) not in (int, float) or not np.isfinite(furnace):
        raise SceneError(f"{scene_id}: furnace is not a number")
    if karma is not None:
        if not isinstance(karma, dict):
            raise SceneError(f"{scene_id}: karma is not a dictionary")
        spp, replicas = karma.get("spp"), karma.get("replicas")
        if type(spp) is not int or spp < 1 or type(replicas) is not int or replicas < 2:
            raise SceneError(
                f"{scene_id}: karma needs spp >= 1 and replicas >= 2; the "
                "convergence check compares at least 2"
            )
    regions = []
    if not isinstance(header.get("regions", {}), dict):
        raise SceneError(f"{scene_id}: regions is not a dictionary")
    for name, region in sorted(header.get("regions", {}).items()):
        what = f"{scene_id} region {name}"
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
            raise SceneError(f"{what}: the name is not an identifier")
        if not isinstance(region, dict):
            raise SceneError(f"{what}: not a dictionary")
        rect = ints(region.get("rect"), 4)
        if rect is None:
            raise SceneError(f"{what}: rect is not 4 integers")
        x0, y0, x1, y1 = rect
        if not (0 <= x0 < x1 <= extent[0] and 0 <= y0 < y1 <= extent[1]):
            raise SceneError(f"{what}: rect {rect} is not inside {extent}")
        try:
            values = list(region["expect"])
        except (KeyError, TypeError):
            values = []
        if len(values) not in (1, 3) or not all(
            type(v) in (int, float) and np.isfinite(v) for v in values
        ):
            raise SceneError(f"{what}: expect is not 1 or 3 finite numbers")
        expect = [float(v) for v in values]
        regions.append({"name": name, "rect": rect, "expect": expect})
    return {"id": scene_id, "extent": extent, "karma": karma, "regions": regions}


def scene_camera(stage, extent):
    """The scene's one camera."""
    cameras = [p for p in stage.Traverse() if p.IsA(UsdGeom.Camera)]
    if len(cameras) != 1:
        raise SceneError(f"{stage.GetRootLayer().identifier}: {len(cameras)} cameras, not 1")
    camera = UsdGeom.Camera(cameras[0])
    width, height = camera.GetHorizontalApertureAttr().Get(), camera.GetVerticalApertureAttr().Get()
    if not all(type(v) in (int, float) and np.isfinite(v) and v > 0 for v in (width, height)):
        raise SceneError(f"{camera.GetPath()}: an aperture of {width} x {height}")
    aperture = width / height
    if abs(aperture / (extent[0] / extent[1]) - 1.0) > 1e-4:
        raise SceneError(f"{camera.GetPath()}: aperture aspect {aperture} is not the extent's")
    for name in camera.GetSchemaAttributeNames():
        if name.startswith("exposure") and camera.GetPrim().GetAttribute(name).HasAuthoredValue():
            raise SceneError(
                f"{camera.GetPath()}: {name} is authored; references are scene-referred"
            )
    return camera


def check_colors(stage):
    """Fails on a color with no color space. Karma takes such a color as in its rendering space,
    where USD and orr take it as linear Rec.709, so a scene states its colors' space, as one
    ColorSpaceAPI on its root prim can for all of them."""
    for prim in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
        for attr in prim.GetAttributes():
            if attr.GetName() == "inputs:enableColorTemperature" and attr.Get():
                raise SceneError(
                    f"{attr.GetPath()}: a color temperature, which orr multiplies in linear Rec.709"
                )
            # A connected input takes its source's color, converted where Karma reads it.
            if (
                attr.GetTypeName().role == "Color"
                and attr.HasAuthoredValue()
                and not attr.HasAuthoredConnections()
                and not Usd.ColorSpaceAPI.ComputeColorSpaceName(attr, None)
            ):
                raise SceneError(
                    f"{attr.GetPath()}: a color with no color space; apply "
                    f'ColorSpaceAPI with colorSpace:name = "{AUTHORED_SPACE}" to '
                    "the scene's root prim"
                )


def check_bindings(stage):
    for prim in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
        if any(
            r.GetName().startswith("material:binding") and r.GetTargets()
            for r in prim.GetRelationships()
        ) and not prim.HasAPI(UsdShade.MaterialBindingAPI):
            raise SceneError(
                f"{prim.GetPath()}: binds a material without MaterialBindingAPI, "
                "which Karma then ignores"
            )


# Triangles in a run of a mesh's faces, which are mostly near each other, share a bounding box.
CLUSTER = 32


def triangles(stage):
    """Every drawn mesh's triangles in world space: vertex 0, edge 1 and edge 2 arrays, the mesh
    each comes from, its clusters as [start, end) with bounds, each mesh's bounds and range of
    clusters; and the meshes' paths."""
    cache = UsdGeom.XformCache()
    v0, e1, e2, owner, spans, lo, hi, paths = [], [], [], [], [], [], [], []
    mesh_lo, mesh_hi, mesh_clusters = [], [], []
    start_tri = 0
    for prim in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
        if prim.IsA(UsdGeom.PointInstancer):
            raise SceneError(
                f"{prim.GetPath()}: a PointInstancer, which the region check can't place"
            )
        if not prim.IsA(UsdGeom.Gprim):
            continue
        gprim = UsdGeom.Gprim(prim)
        if gprim.ComputeVisibility() == UsdGeom.Tokens.invisible or gprim.ComputePurpose() in (
            UsdGeom.Tokens.proxy,
            UsdGeom.Tokens.guide,
        ):
            continue
        if not prim.IsA(UsdGeom.Mesh):
            raise SceneError(
                f"{prim.GetPath()}: a {prim.GetTypeName()}, where the region check sees only meshes"
            )
        mesh = UsdGeom.Mesh(prim)
        if mesh.GetSubdivisionSchemeAttr().Get() != UsdGeom.Tokens.none:
            raise SceneError(
                f"{prim.GetPath()}: a subdivision surface, where the region check "
                'sees only flat faces; author subdivisionScheme = "none"'
            )
        holes = set(mesh.GetHoleIndicesAttr().Get() or [])
        points = np.array(mesh.GetPointsAttr().Get() or [], dtype=np.float64).reshape(-1, 3)
        counts = list(mesh.GetFaceVertexCountsAttr().Get() or [])
        indices = np.array(mesh.GetFaceVertexIndicesAttr().Get() or [], dtype=np.int64)
        if not counts:
            continue
        if (
            min(counts) < 3
            or sum(counts) != len(indices)
            or indices.min() < 0
            or indices.max() >= len(points)
            or not np.isfinite(points).all()
        ):
            raise SceneError(
                f"{prim.GetPath()}: faceVertexCounts, faceVertexIndices and points don't make finite faces"
            )
        world = np.array(cache.GetLocalToWorldTransform(prim), dtype=np.float64)
        points = points @ world[:3, :3] + world[3, :3]
        fans, start = [], 0
        for face, n in enumerate(counts):  # each polygon but a hole as a fan
            if face not in holes:
                fans += [
                    (indices[start], indices[start + k], indices[start + k + 1])
                    for k in range(1, n - 1)
                ]
            start += n
        if not fans:
            continue
        tri = points[np.array(fans, dtype=np.int64)]
        v0.append(tri[:, 0])
        e1.append(tri[:, 1] - tri[:, 0])
        e2.append(tri[:, 2] - tri[:, 0])
        owner.append(np.full(len(tri), len(paths)))
        mesh_lo.append(tri.reshape(-1, 3).min(axis=0))
        mesh_hi.append(tri.reshape(-1, 3).max(axis=0))
        mesh_clusters.append((len(spans), len(spans) + -(-len(tri) // CLUSTER)))
        for k in range(0, len(tri), CLUSTER):
            spans.append((start_tri + k, start_tri + min(k + CLUSTER, len(tri))))
            lo.append(tri[k : k + CLUSTER].reshape(-1, 3).min(axis=0))
            hi.append(tri[k : k + CLUSTER].reshape(-1, 3).max(axis=0))
        start_tri += len(tri)
        paths.append(prim.GetPath())
    if not paths:
        return None, []
    return (
        np.concatenate(v0),
        np.concatenate(e1),
        np.concatenate(e2),
        np.concatenate(owner),
        np.array(spans),
        np.array(lo),
        np.array(hi),
        np.array(mesh_lo),
        np.array(mesh_hi),
        mesh_clusters,
    ), paths


def crossed(o, d, lo, hi):
    """Which boxes each ray crosses ahead of its origin (slab test). Each box grows by a hair, so
    a ray along a face shared by two boxes, or into a flat box, isn't lost to rounding."""
    pad = 1e-6 * (1.0 + np.maximum(np.abs(lo), np.abs(hi)))
    lo, hi = lo - pad, hi + pad
    with np.errstate(divide="ignore", invalid="ignore"):
        a, b = (lo - o) / d, (hi - o) / d
        near = np.where(np.isnan(a + b), -np.inf, np.minimum(a, b)).max(axis=2)
        far = np.where(np.isnan(a + b), np.inf, np.maximum(a, b)).min(axis=2)
    return (near <= far) & (far >= 0)


def first_hits(tris, origins, directions, chunk=64, block=4096):
    """The index of the mesh each ray first hits, -1 for none (Möller-Trumbore, both sides),
    testing `block` triangles at a time of the clusters whose bounds some ray of a chunk crosses,
    in the meshes whose bounds one does."""
    hits = np.full(len(origins), -1)
    if tris is None:
        return hits
    all_v0, all_e1, all_e2, owner, spans, lo, hi, mesh_lo, mesh_hi, mesh_clusters = tris
    for s in range(0, len(origins), chunk):
        o, d = origins[s : s + chunk, None, :], directions[s : s + chunk, None, :]
        meshes = np.flatnonzero(crossed(o, d, mesh_lo, mesh_hi).any(axis=0))
        if not len(meshes):
            continue
        clusters = np.concatenate([np.arange(*mesh_clusters[m]) for m in meshes])
        clusters = clusters[crossed(o, d, lo[clusters], hi[clusters]).any(axis=0)]
        if not len(clusters):
            continue
        pick = np.concatenate([np.arange(*spans[c]) for c in clusters])
        best_t = np.full(len(o), np.inf)
        best = np.full(len(o), -1)
        for k in range(0, len(pick), block):
            tri = pick[k : k + block]
            v0, e1, e2 = all_v0[tri], all_e1[tri], all_e2[tri]
            p = np.cross(d, e2)
            det = np.einsum("rtk,tk->rt", p, e1)
            # Parallel to the triangle, by a measure that scales with its size.
            ok = np.abs(det) > 1e-12 * np.linalg.norm(e1, axis=1) * np.linalg.norm(e2, axis=1)
            inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
            tv = o - v0
            u = np.einsum("rtk,rtk->rt", tv, p) * inv
            q = np.cross(tv, e1)
            v = np.einsum("rtk,rtk->rt", np.broadcast_to(d, q.shape), q) * inv
            t = np.einsum("rtk,tk->rt", q, e2) * inv
            # A hair of slack, so a ray through an edge two triangles share hits one of them.
            edge = 1e-9
            inside = (u >= -edge) & (v >= -edge) & (u + v <= 1 + edge)
            t = np.where(ok & inside & (t > 1e-9), t, np.inf)
            j = t.argmin(axis=1)
            tj = t[np.arange(len(j)), j]
            closer = tj < best_t
            best_t = np.where(closer, tj, best_t)
            best = np.where(closer, owner[tri][j], best)
        hits[s : s + chunk] = best
    return hits


def check_regions(stage, camera, header):
    if not header["regions"]:
        return
    width, height = header["extent"]
    frustum = camera.GetCamera(Usd.TimeCode.Default()).frustum
    tris, paths = triangles(stage)
    for region in header["regions"]:
        x0, y0, x1, y1 = region["rect"]
        rays = [
            frustum.ComputePickRay(
                Gf.Vec2d(2.0 * (x + 0.5) / width - 1.0, 1.0 - 2.0 * (y + 0.5) / height)
            )
            for y in range(y0, y1)
            for x in range(x0, x1)
        ]
        origins = np.array([r.startPoint for r in rays])
        directions = np.array([r.direction for r in rays])
        seen = {paths[h] if h >= 0 else "nothing" for h in first_hits(tris, origins, directions)}
        if len(seen) > 1:
            raise SceneError(
                f"{header['id']} region {region['name']}: sees "
                f"{', '.join(sorted(map(str, seen)))}, not one thing"
            )


def lint(path):
    try:
        stage = Usd.Stage.Open(str(path))
    except Tf.ErrorException as e:
        raise SceneError(f"{path}: {str(e).strip()}") from None
    header = read_header(path)
    camera = scene_camera(stage, header["extent"])
    check_colors(stage)
    check_bindings(stage)
    check_regions(stage, camera, header)
    return stage, camera, header


def is_scene(path):
    """Whether a .usda is a scene: its root layer has test data. Other layers are what scenes
    use, and one that doesn't parse is linted, to say so."""
    try:
        layer = Sdf.Layer.FindOrOpen(str(path))
    except Tf.ErrorException:
        return True
    return layer is None or "orr" in layer.customLayerData


def main():
    paths = [Path(a) for a in sys.argv[1:]] or [
        p for p in sorted((REPO / "scenes").rglob("*.usda")) if is_scene(p)
    ]
    failed = 0
    for path in paths:
        try:
            _, _, header = lint(path)
            print(f"{path}: {header['id']} ok")
        except SceneError as e:
            print(f"{path}: {e}")
            failed += 1
    if failed:
        sys.exit(f"lint_scenes.py: {failed} of {len(paths)} scenes failed")


if __name__ == "__main__":
    main()
