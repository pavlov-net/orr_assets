"""Checks test scenes before anything renders them, wherever they were authored. Run it with any
Python that has pxr and numpy (hython has both):

    python tools/lint_scenes.py              # every scene under scenes/tests/
    python tools/lint_scenes.py a.usda b.usda

A scene passes when:
- its layer header holds valid test data (customLayerData's `orr`: see tools/render_blender.py);
- it has one camera, or for a shot the cameras its header names, each with an aperture of the
  extent's aspect and no exposure authored, cameras a shot's view travels between differ in
  nothing but where they stand, and each light a shot's events scale is a UsdLux light other
  than a dome;
- a shot gives each event the still frames orr judges it over, runs at 60 time codes a second,
  as its layer states, and what it samples over time stays still outside the motions its events
  declare, and is a PointInstancer's, which orr cooks to moving instances;
- every color states its color space, as Karma reads a color without one as its rendering space
  where USD and orr read it as linear Rec.709;
- every prim that binds a material applies MaterialBindingAPI, without which Karma ignores the
  binding where orr follows it;
- a polygonal mesh's authored normals point out of the front of its faces. Where they don't, a
  path tracer draws the faces black, and orr's real time leaves them out unless the mesh is
  `doubleSided`;
- each region sees one thing: the camera ray through every pixel center of its rect first hits
  the same mesh, or every one hits nothing. A region over a silhouette, or over the wrong
  object, fails where the silhouette crosses a pixel center. A scene with regions draws only
  polygon meshes (subdivisionScheme "none") whose materials don't displace them, and no
  PointInstancer or SkelRoot. Scenes without regions may hold subdivision surfaces and
  displacement.

It prints each failing scene's first problem and exits 1 if any scene failed.
tools/render_blender.py and tools/render_karma.py run these checks before they render anything.
"""

import re
import sys
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Tf, Usd, UsdGeom, UsdLux, UsdShade, UsdSkel

REPO = Path(__file__).resolve().parent.parent
# The test scenes; a scene's name is its path below here without `.usda`.
SCENES = REPO / "scenes" / "tests"
# The space USD takes a color without a color space to be in.
AUTHORED_SPACE = "lin_rec709_scene"


# The frames in each of the windows orr judges a shot's event over.
WINDOW = 16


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
    render = header.get("render")
    if ("furnace" in header) == (render is not None):
        raise SceneError(f"{scene_id}: needs one of render and furnace")
    furnace = header.get("furnace", 1.0)
    if type(furnace) not in (int, float) or not np.isfinite(furnace):
        raise SceneError(f"{scene_id}: furnace is not a number")
    if render is not None:
        if not isinstance(render, dict):
            raise SceneError(f"{scene_id}: render is not a dictionary")
        spp, replicas = render.get("spp"), render.get("replicas")
        if type(spp) is not int or spp < 1 or type(replicas) is not int or replicas < 2:
            raise SceneError(
                f"{scene_id}: render needs spp >= 1 and replicas >= 2; the "
                "convergence check compares at least 2"
            )
    shot = read_shot(scene_id, header.get("shot"), render)
    if render is not None and "moving_spp" in render:
        moving_spp = render["moving_spp"]
        if shot is None or type(moving_spp) is not int or not 1 <= moving_spp <= render["spp"]:
            raise SceneError(
                f"{scene_id}: render moving_spp is for a shot's moving frames, from 1 to its spp"
            )
    regions = []
    if shot and header.get("regions"):
        raise SceneError(f"{scene_id}: a shot has no regions")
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
    uv1 = header.get("uv1")
    if uv1 is not None and (not isinstance(uv1, str) or not Sdf.Path.IsValidIdentifier(uv1)):
        raise SceneError(f"{scene_id}: uv1 is not a primvar name")
    return {
        "id": scene_id,
        "extent": extent,
        "render": render,
        "regions": regions,
        "shot": shot,
        "uv1": uv1,
    }


def read_shot(scene_id, shot, render):
    """A shot's `shot` dictionary, its events in frame order; None for a still scene."""
    if shot is None:
        return None
    what = f"{scene_id} shot"
    if not isinstance(shot, dict):
        raise SceneError(f"{what}: not a dictionary")
    if render is None:
        raise SceneError(f"{what}: needs render, the settings each of its states renders with")
    frames = shot.get("frames")
    if type(frames) is not int or frames < 1:
        raise SceneError(f"{what}: frames is not a positive integer")
    camera = shot.get("camera")
    if camera is not None and not (isinstance(camera, str) and Sdf.Path.IsValidPathString(camera)):
        raise SceneError(f"{what}: camera is not a prim path")
    try:
        references = sorted(set(shot["references"]))
    except (KeyError, TypeError):
        references = []
    if not references or not all(type(f) is int and 0 <= f < frames for f in references):
        raise SceneError(f"{what}: references are not frames of the shot")
    events = []
    if not isinstance(shot.get("events"), dict) or not shot["events"]:
        raise SceneError(f"{what}: events is not a dictionary of events")
    for name, event in sorted(shot["events"].items()):
        at = f"{what} event {name}"
        if not isinstance(event, dict):
            raise SceneError(f"{at}: not a dictionary")
        frame, until = event.get("frame"), event.get("until")
        if type(frame) is not int or not 0 <= frame < frames:
            raise SceneError(f"{at}: frame is not a frame of the shot")
        if until is not None and not (type(until) is int and frame < until < frames):
            raise SceneError(f"{at}: until is not a frame after its frame")
        light, scale = event.get("light"), event.get("scale")
        if (light is None) != (scale is None):
            raise SceneError(f"{at}: light and scale go together")
        if light is not None and not (
            isinstance(light, str)
            and Sdf.Path.IsValidPathString(light)
            and type(scale) in (int, float)
            and np.isfinite(np.float32(scale))
            and scale >= 0
        ):
            raise SceneError(f"{at}: light is not a prim path, or scale not a number of 0 or more")
        to = event.get("camera")
        if to is not None and not (isinstance(to, str) and Sdf.Path.IsValidPathString(to)):
            raise SceneError(f"{at}: camera is not a prim path")
        reset = event.get("reset", False)
        if type(reset) is not bool:
            raise SceneError(f"{at}: reset is not a bool")
        if light is None and to is None and not reset and until is None:
            raise SceneError(f"{at}: changes nothing")
        events.append(
            {
                "name": name,
                "frame": frame,
                "until": until,
                "light": light,
                # As orr reads it, an f32, so that every renderer and orr agree on its states.
                "scale": None if scale is None else float(np.float32(scale)),
                "camera": to,
                "reset": reset,
            }
        )
    events.sort(key=lambda e: e["frame"])
    # orr's tests/src/render/shot.rs judges each event over a still window before it and, once
    # it has played out, a recovery window and a settled one before the next event or the end.
    still_from = 0
    for e, after in zip(events, events[1:] + [None]):
        end = e["until"] if e["until"] is not None else e["frame"]
        if e["frame"] < still_from + WINDOW:
            raise SceneError(
                f"{what} event {e['name']}: fewer than {WINDOW} still frames before it"
            )
        if end + 1 + 2 * WINDOW > (frames if after is None else after["frame"]):
            raise SceneError(
                f"{what} event {e['name']}: fewer than {2 * WINDOW} frames after its last change"
            )
        still_from = end + 1
    shot = {"frames": frames, "camera": camera, "references": references, "events": events}
    # Every frame is judged against a reference: one within a motion against its own, a still
    # frame against a listed still frame of its state.
    still = {state_key(shot, f) for f in references if not moving(shot, f)}
    for f in range(frames):
        if moving(shot, f) and f not in references:
            raise SceneError(f"{what}: frame {f} moves and is not in references")
        if not moving(shot, f) and state_key(shot, f) not in still:
            raise SceneError(f"{what}: frame {f}'s state has no frame in references")
    return shot


def moving(shot, frame):
    """Whether `frame` lies within a motion, between its first frame and its last."""
    return any(e["until"] is not None and e["frame"] < frame < e["until"] for e in shot["events"])


def state_key(shot, frame):
    """What a still frame shows: the lights away from their authored emission, the camera, and
    how many motions have come to rest."""
    lights, camera = shot_state(shot, frame)
    played = sum(1 for e in shot["events"] if e["until"] is not None and e["until"] <= frame)
    changed = tuple(sorted((k, v) for k, v in lights.items() if v != 1.0))
    return changed, camera, played


def shot_state(shot, frame):
    """The lights' scales by prim path and the camera (None: the shot's first) at `frame`. While
    the view travels, the camera is the one it left: see `travel`."""
    lights, camera = {}, None
    for e in shot["events"]:
        if e["frame"] > frame:
            break
        if e["light"] is not None:
            lights[e["light"]] = e["scale"]
        # An event with an `until` arrives at its camera then; one without cuts to it.
        if e["camera"] is not None and frame >= (e["until"] or e["frame"]):
            camera = named_camera(shot, e)
    return lights, camera


def named_camera(shot, event):
    """An event's camera, None for the one the shot starts on, whose state a return to it is."""
    return None if event["camera"] == shot["camera"] else event["camera"]


def travel(shot, frame):
    """The camera the view is on its way to at `frame` (None: the shot's first) and the share of
    the way it has come, from the camera `shot_state` gives; None while it doesn't travel."""
    for e in shot["events"]:
        if e["camera"] is not None and e["until"] is not None and e["frame"] < frame < e["until"]:
            return named_camera(shot, e), (frame - e["frame"]) / (e["until"] - e["frame"])
    return None


def scene_cameras(stage, header):
    """The scene's one camera, or a shot's cameras: the one it starts on, under None, and those
    its events cut or travel to, by path."""
    cameras = {p.GetPath(): p for p in stage.Traverse() if p.IsA(UsdGeom.Camera)}
    shot = header["shot"]
    named = {}
    if shot is None or shot["camera"] is None:
        if len(cameras) != 1:
            raise SceneError(f"{stage.GetRootLayer().identifier}: {len(cameras)} cameras, not 1")
        named[None] = next(iter(cameras.values()))
    else:
        named[None] = cameras.get(Sdf.Path(shot["camera"]))
    for e in shot["events"] if shot else []:
        if e["camera"] is not None:
            named[e["camera"]] = cameras.get(Sdf.Path(e["camera"]))
    for name, prim in named.items():
        if prim is None:
            raise SceneError(f"{header['id']}: no camera {name or shot['camera']}")
    cameras = {name: check_camera(prim, header["extent"]) for name, prim in named.items()}
    for e in shot["events"] if shot else []:
        if e["camera"] is not None and e["until"] is not None:
            _, left = shot_state(shot, e["frame"])
            check_travel(cameras[left], cameras[named_camera(shot, e)])
    return cameras


def check_lights(stage, header):
    """Each light a shot's events scale is a light orr samples: a UsdLux light other than a
    dome, which orr lights the scene with as its environment."""
    shot = header["shot"]
    for e in shot["events"] if shot else []:
        if e["light"] is None:
            continue
        prim = stage.GetPrimAtPath(e["light"])
        if not prim or not prim.HasAPI(UsdLux.LightAPI) or prim.IsA(UsdLux.DomeLight):
            raise SceneError(
                f"{header['id']} event {e['name']}: {e['light']} is not a light other than a dome"
            )


def check_camera(prim, extent):
    camera = UsdGeom.Camera(prim)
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


def check_travel(left, reached):
    """Fails unless the two cameras differ in nothing but where they stand and look, which is all
    a traveling view changes on its way."""
    for name in UsdGeom.Camera.GetSchemaAttributeNames(False):
        a, b = (c.GetPrim().GetAttribute(name).Get() for c in (left, reached))
        if a != b:
            raise SceneError(f"{reached.GetPath()}: {name} is {b}, and {a} on {left.GetPath()}")
    for camera in (left, reached):
        world = UsdGeom.XformCache().GetLocalToWorldTransform(camera.GetPrim())
        turn = np.array(world)[:3, :3]
        if not np.allclose(turn @ turn.T, np.eye(3), atol=1e-5) or np.linalg.det(turn) < 0.0:
            raise SceneError(f"{camera.GetPath()}: more than a turn and a move")


def check_motion(stage, header):
    """A shot runs at 60 time codes a second, its frames' time codes. What it samples over time
    is a PointInstancer's, and holds still through each still stretch of the shot: from frame 0
    and after each motion an event declares, up to the next motion. Nothing animates a skeleton."""
    shot = header["shot"]
    # Every active prim, classes and overs too, which connections can reach.
    everything = Usd.TraverseInstanceProxies(Usd.PrimIsActive)
    sampled = []
    for prim in Usd.PrimRange(stage.GetPseudoRoot(), everything):
        # Without time samples it still poses UsdSkel's skeleton, but not orr's.
        if prim.IsA(UsdSkel.Animation):
            raise SceneError(f"{prim.GetPath()}: a skeleton's rest pose is the one it is seen in")
        sampled += [attr for attr in prim.GetAttributes() if attr.GetNumTimeSamples() > 0]
    if shot is None:
        if sampled:
            raise SceneError(f"{sampled[0].GetPath()}: samples time, in a scene that isn't a shot")
        return
    # orr poses frame f at time code f, 60 a second, whether or not anything moves.
    if stage.GetTimeCodesPerSecond() != 60:
        raise SceneError(
            f"{header['id']}: {stage.GetTimeCodesPerSecond()} time codes a second, not 60"
        )
    for attr in sampled:
        prim = attr.GetPrim()
        if not prim.IsA(UsdGeom.PointInstancer):
            raise SceneError(
                f"{attr.GetPath()}: samples time on a {prim.GetTypeName()}; only a "
                "PointInstancer's instances move"
            )
        held = None
        for frame in range(shot["frames"]):
            if moving(shot, frame):
                held = None
                continue
            try:
                value = np.asarray(attr.Get(frame), dtype=np.float64)
            except (TypeError, ValueError):
                raise SceneError(f"{attr.GetPath()}: samples values that aren't numbers") from None
            if held is None:
                held = value
            # Interpolating between equal samples may round in the last place.
            elif held.shape != value.shape or not np.allclose(
                held, value, rtol=1e-6, atol=1e-6 * max(1.0, float(np.abs(held).max(initial=0)))
            ):
                raise SceneError(
                    f"{attr.GetPath()}: changes at frame {frame}, outside every event's motion"
                )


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
    }[interpolation]
    normals = values[pick]
    length = np.linalg.norm(normals, axis=1, keepdims=True)
    return normals / length


def check_normals(stage):
    for prim in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        if mesh.GetSubdivisionSchemeAttr().Get() == UsdGeom.Tokens.catmullClark:
            continue  # its limit surface has its own normals
        counts = np.array(mesh.GetFaceVertexCountsAttr().Get())
        indices = np.array(mesh.GetFaceVertexIndicesAttr().Get())
        front = face_normals(counts, indices, np.array(mesh.GetPointsAttr().Get(), np.float64))
        if mesh.GetOrientationAttr().Get() == UsdGeom.Tokens.leftHanded:
            front = -front
        normals = corner_normals(prim, mesh, counts, indices, front)
        facing = (normals * np.repeat(front, counts, axis=0)).sum(axis=1)
        wrong = np.flatnonzero(np.minimum.reduceat(facing, np.cumsum(counts) - counts) < 0)
        if len(wrong):
            raise SceneError(
                f"{prim.GetPath()}: {len(wrong)} faces, the first {wrong[0]}, are wound against "
                "their normals"
            )


PREVIEW = "UsdPreviewSurface"
# The MaterialX displacements, which move a point by their `displacement` input.
DISPLACEMENTS = ("ND_displacement_float", "ND_displacement_vector3")


def nonzero(usd_input):
    """Whether a shader input is connected, or has a value other than 0."""
    if not usd_input:
        return False
    attr = usd_input.GetAttr()
    return usd_input.HasConnectedSource() or (attr.HasValue() and np.any(np.asarray(attr.Get())))


def displaces(material):
    """Whether a material displaces what it binds: its displacement output reads a MaterialX
    displacement whose `displacement` isn't 0, or another shader, or a `UsdPreviewSurface` (its
    own surface, which orr reads either way) has a `displacement` other than 0."""
    source, _, _ = material.ComputeDisplacementSource("mtlx")
    surface, _, _ = material.ComputeSurfaceSource("mtlx")
    previews = [s for s in (source, surface) if s and s.GetIdAttr().Get() == PREVIEW]
    if any(nonzero(s.GetInput("displacement")) for s in previews):
        return True
    if not source or source.GetIdAttr().Get() == PREVIEW:
        return False
    return source.GetIdAttr().Get() not in DISPLACEMENTS or nonzero(source.GetInput("displacement"))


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
        if prim.IsA(UsdGeom.PointInstancer) or prim.IsA(UsdSkel.Root):
            raise SceneError(
                f"{prim.GetPath()}: a {prim.GetTypeName()}, which the region check can't place"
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
        for bindable in [prim, *UsdShade.MaterialBindingAPI(prim).GetMaterialBindSubsets()]:
            material, _ = UsdShade.MaterialBindingAPI(bindable).ComputeBoundMaterial()
            if material and displaces(material):
                raise SceneError(
                    f"{bindable.GetPath()}: binds {material.GetPath()}, which displaces it, "
                    "where the region check sees only flat faces"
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
    cameras = scene_cameras(stage, header)
    check_lights(stage, header)
    check_motion(stage, header)
    check_colors(stage)
    check_bindings(stage)
    check_regions(stage, cameras[None], header)
    check_normals(stage)
    return stage, cameras, header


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
        p for p in sorted(SCENES.rglob("*.usda")) if is_scene(p)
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
