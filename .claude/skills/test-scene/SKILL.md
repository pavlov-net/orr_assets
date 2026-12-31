---
name: test-scene
description: "Explains how to write and check an orr test scene: its test data, the stage, mesh, material and light conventions, and the subdivision and displacement rules that keep Blender's reference true to it. Use when adding or editing anything under scenes/tests/, or when a scene's reference disagrees with the scene."
---

# Test scenes

A scene is a hand-written `scenes/tests/<group>/<name>.usda` whose root layer carries test data.
Each scene stands alone, and no script generates it. The layer's `doc` holds everything a reader
needs to check it: what it tests, where its geometry, colors and values come from, and how each
expected value is derived. Textures and other files it reads sit beside it and are named by relative
paths. A `.usda` without test data isn't a scene but a layer that scenes use.

## Test data

The `orr` dictionary in the root layer's `customLayerData`. tools/render_karma.py's module doc
specifies its keys, and orr's `tests/src/render/scene.rs` and `shot.rs` say how orr reads them.

- `id` names the scene's family in the test suite design: `C` calibration, `S` still scenes, `D`
  temporal shots. Scenes of one family share it, and the `doc`'s first sentence names it: `S05: a
  rect light over ...`.
- `tags` add `quick` for the quick playlist, plus the group.
- `render` gives enough `spp` for the replicas to pass the convergence check. A scene whose every
  pixel has a known radiance uses `furnace` instead.
  Where 16384 samples leave a scene with flat areas too noisy, raise `replicas` and not `spp`: Cycles
  sums a pixel in 32-bit floats, which drifts by up to 0.1% at 65536 equal samples.
- `regions` are only for closed forms, in scenes of polygon meshes without displacement or
  PointInstancers. Derive each `rect` and `expect` by ray casting and closed form, write the
  derivation in the `doc`, and derive them again whenever a camera, light or object moves.
- `gates` belong to orr. Override one only with the reason.
- `min_frames` is the least frames orr's reference mode renders for each mean. Set it where a complete
  run's frames leave that mode too noisy to judge, rather than loosening a gate. Real time renders the
  same frames in every scene.
- `uv1` names the primvar of a mesh's second uv set, which MaterialX nodes read at `index` 1. Set
  it only where a material reads one.

## Stage

- `metersPerUnit = 1`, `upAxis = "Y"`, `defaultPrim = "World"`.
- `/World` applies `ColorSpaceAPI` with `colorSpace:name = "lin_rec709_scene"`, and colors are
  linear Rec.709. A texture in another space states it as `colorSpace` on a MaterialX image's
  `file`. A `UsdUVTexture` reads data, with `sourceColorSpace = "raw"`.
- One camera, or for a shot the cameras its header names. `focalLength` and the apertures are in
  tenths of a scene unit, as UsdGeomCamera states, the aperture's aspect is the extent's, and
  no exposure is authored: references are scene-referred.

## Meshes

- Every mesh authors `subdivisionScheme`, since its fallback is `catmullClark`: `"none"` unless
  the scene tests subdivision.
- Faces are planar. Write a face that isn't as triangles, since renderers split a quad along
  different diagonals.
- A polygonal mesh without authored normals shades flat, by its face normals. Author normals to
  shade it smooth, pointing out of the front of its faces.
- Surfaces that only meet don't share a plane: a cube on a floor stands 1 mm above it.
- A prim that binds a material applies `MaterialBindingAPI`.

## Skinned meshes

- A scene poses a skeleton by its `restTransforms`, which differ from its `bindTransforms`, and
  animates nothing. orr and pxr's UsdSkel, which gives Blender its points and normals, both pose
  such a skeleton at rest.
- Skinned meshes are polygonal and not displaced, give joint influences per point, and author
  normals, if any, one per point.
- Blend joints by little where the mesh is smooth. orr turns a normal by the blended matrix's
  inverse transpose and UsdSkel by the blend of each joint's, which between two joints 22 degrees
  apart differ by up to 1.1 degrees, and by more between joints further apart.

## Curves

- `BasisCurves` are `linear` and `nonperiodic`, bind a material, and give `widths` per point or one
  for them all. Cycles draws straight tubes between a curve's control points, which lie on the
  curve only where it is linear, and Blender's importer reads a width per curve as one per point.
- Strands of a hair BSDF, which light passes through, touch neither each other nor a surface the
  camera sees: renderers differ in what a ray inside of a strand meets. The BSDF is of a strand's
  round side, so its ends lie outside of the frame or are under a pixel wide.

## Materials

- Materials are inline `UsdShade`, never referenced from `.mtlx` files. The surface
  is MaterialX's `ND_open_pbr_surface_surfaceshader`, through `outputs:mtlx:surface`. Use another
  USD material, such as `UsdPreviewSurface`, only where the scene tests that material.
- tools/render_blender.py builds Cycles' material from each shader. Its module doc lists the
  nodes and inputs it maps.

## Lights

- Rect and sphere lights author `inputs:normalize = 0`, so `intensity` is the radiance a closed
  form uses.
- A DistantLight's `angle` is 5 degrees or more: Karma dims smaller discs.

## Shots

A shot's layer has `timeCodesPerSecond = 60`. Its motions, light changes and camera cuts and
moves are declared by the `shot` events in its header, and only a PointInstancer's attributes
sample time. A camera moves by an event with a `camera` and an `until`, between two still cameras
that differ in nothing else than where they stand and look.
orr's `tests/src/render/shot.rs` describes the events, and tools/lint_scenes.py checks the stage
against them.

## Subdivision surfaces and displacement

Blender's USD importer and Cycles read these differently from orr in the cases below. Author
scenes so that both read them alike.

Subdivision surfaces:

- Creases and corners are infinitely sharp (10) or absent, with one sharpness per crease. The
  importer stores a sharpness `s` as `sqrt(s / 10)`, and Cycles reads that back as 10 times it.
- Use no holes, no `interpolateBoundary` `none`, no smooth `triangleSubdivisionRule` and no
  `loop` scheme. The importer or Cycles has none of these.

Displaced meshes:

- A vector displacement's texture uses the mesh's default uv set, and the mesh's authored
  normals match its smooth vertex normals, as on a plane or a finely tessellated sphere. Cycles
  moves the point in its own tangent frame and normal, built from these.
- Displaced polygonal faces are planar triangles, or quads with one normal and affine uvs. Cycles
  interpolates a quad bilinearly, while orr interpolates per triangle.
- Faces that share a point displace it equally: the same height, or none. Cycles moves a shared
  point once, by the first face that displaces it.
- Faces of a displaced polygonal mesh that don't displace have flat normals. Cycles drops a diced
  mesh's authored normals, so the script shades those faces flat.
- Don't author `orientation = "leftHanded"`.
- Displacement is a length in the mesh's own space, as Cycles and Karma read it.
- A shot with a displaced mesh or a subdivision surface doesn't cut or move its camera. Cycles
  keeps the pixel dicing of the camera before.

## The reference

- Blender Cycles renders every scene's reference unless tools/render.py's `RENDERERS` gives it
  another renderer, such as Karma, with a one-line reason. Carve a scene out only for a feature
  Cycles lacks.
- When Blender reads a scene differently from orr, prefer scene data Blender reads over new logic
  in tools/render_blender.py, which works around only what it must.
- Where the reference renderer is shown wrong and orr right, by a closed form or the OpenPBR
  spec, the difference goes in orr's `tests/render/known_differences.toml`, a change to orr
  made once the reference is published, not in the scene.

## Checking a scene

1. Lint it: `python tools/lint_scenes.py scenes/tests/<group>/<name>.usda`. Its module doc lists
   what it checks. It needs only pxr and numpy, and the render scripts run it too.
2. Render it: `python tools/render.py scenes/tests/<group>/<name>.usda`. Its module doc says what it
   needs. It fails unless the replicas converge and every region holds its `expect`. A furnace scene
   renders nothing, and a shot's moving frames skip the convergence check.
3. Look at the reference before trusting it. A shape that renders wrong, such as a cube that
   refracts like a lens, is the reference misreading the scene.
