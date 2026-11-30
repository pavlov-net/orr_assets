"""Writes the Karma calibration scenes in scenes/calibration/: each .usda, with its test data in
the layer header, and the dome's texture, from the same numbers, so a region's closed-form
`expect` can't drift from the scene it describes. Its output is committed; run it again after
editing it.

    python tools/make_calibration.py

Each scene proves one part of the Karma script before any reference it renders is kept, and
tools/render_karma.py checks it through its regions' `expect`:

- sun: a Lambert plane facing a DistantLight with `normalize = 0`, whose edge crosses a pixel
  column a quarter of the way in. It proves the distant light's units (`L π sin²θmax` lux) and
  the 1-pixel box pixel filter (the edge column holds the plane's share of the pixel, its
  neighbours none or all of it).
- rect: a Lambert plane under a RectLight with `normalize = 0`, seen through the light. It
  proves the rect light's units (nits from one side) and that the light is invisible to camera
  rays.
- dome: a latlong DomeLight of 8 x 4 constant blocks, seen across its seam above the horizon
  and lighting a Lambert plane below it. It proves the dome's orientation, handedness and
  intensity scale, seen directly and as light.

Every scene is Y up, 1 m per unit, with untessellated meshes. Its colors are linear Rec.709, as
the ColorSpaceAPI on its root prim states, and so are the expect values, though orr and Karma
multiply colors in linear Rec.2020. Pixel rects are [x0, y0, x1, y1], top-left origin,
half-open.
"""

import hashlib
import math
import re
import struct
import zlib
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "scenes" / "calibration"

EXTENT = 64
# Square 90-degree view: a point at depth z along the view axis spans [-z, z] across the image.
FOCAL = 10.0
APERTURE = 20.0
ALBEDO = (0.8, 0.5, 0.2)
SPP = 1024
REPLICAS = 2


# Linear Rec.709 to linear Rec.2020 (ITU-R BT.2087), as OCIO's config gives it. orr and the
# Karma script multiply colors in linear Rec.2020; scenes and expects are linear Rec.709.
TO_REC2020 = (
    (0.6274039, 0.3292830, 0.0433131),
    (0.0690973, 0.9195404, 0.0113623),
    (0.0163914, 0.0880133, 0.8955953),
)


def apply(m, v):
    return tuple(sum(m[r][c] * v[c] for c in range(3)) for r in range(3))


def inverse(m):
    (a, b, c), (d, e, f), (g, h, i) = m
    cof = ((e * i - f * h, c * h - b * i, b * f - c * e),
           (f * g - d * i, a * i - c * g, c * d - a * f),
           (d * h - e * g, b * g - a * h, a * e - b * d))
    det = a * cof[0][0] + b * cof[1][0] + c * cof[2][0]
    return tuple(tuple(x / det for x in row) for row in cof)


def product(u, v):
    """The product of two linear Rec.709 colors, taken in linear Rec.2020, in linear Rec.709."""
    w = tuple(p * q for p, q in zip(apply(TO_REC2020, u), apply(TO_REC2020, v)))
    return apply(inverse(TO_REC2020), w)


def f32(x):
    """`x` as the 32-bit float a `float` attribute stores."""
    return struct.unpack("<f", struct.pack("<f", x))[0]


def fmt(x):
    return repr(float(x))


def vec(v):
    return "(" + ", ".join(fmt(x) for x in v) + ")"


def color(v):
    return [float(f"{x:.7g}") for x in v]


def camera(translate, rotate):
    return f"""    def Camera "Camera"
    {{
        float focalLength = {fmt(FOCAL)}
        float horizontalAperture = {fmt(APERTURE)}
        float verticalAperture = {fmt(APERTURE)}
        float2 clippingRange = (0.01, 10000)
        double3 xformOp:translate = {vec(translate)}
        float3 xformOp:rotateXYZ = {vec(rotate)}
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateXYZ"]
    }}
"""


def plane(name, corners):
    """A one-quad mesh whose corners wind counterclockwise seen from the side it faces."""
    return f"""    def Mesh "{name}" (
        prepend apiSchemas = ["MaterialBindingAPI"]
    )
    {{
        uniform token subdivisionScheme = "none"
        int[] faceVertexCounts = [4]
        int[] faceVertexIndices = [0, 1, 2, 3]
        point3f[] points = [{", ".join(vec(c) for c in corners)}]
        rel material:binding = </World/Looks/Lambert>
    }}
"""


LOOKS = f"""    def Scope "Looks"
    {{
        def Material "Lambert"
        {{
            token outputs:mtlx:surface.connect = </World/Looks/Lambert/Surface.outputs:out>

            def Shader "Surface"
            {{
                uniform token info:id = "ND_open_pbr_surface_surfaceshader"
                float inputs:base_weight = 1
                color3f inputs:base_color = {vec(ALBEDO)}
                float inputs:base_diffuse_roughness = 0
                float inputs:specular_weight = 0
                token outputs:out
            }}
        }}
    }}
"""


def header(scene_id, doc, regions):
    """The layer header: its metadata, with the test data under customLayerData's `orr`."""
    assert '"' not in doc and "\\" not in doc
    assert all(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", r[0]) for r in regions)
    lines = [
        "    customLayerData = {",
        "        dictionary orr = {",
        f'            string id = "{scene_id}"',
        '            string[] tags = ["calibration"]',
        f"            int[] extent = [{EXTENT}, {EXTENT}]",
        "            dictionary karma = {",
        f"                int spp = {SPP}",
        f"                int replicas = {REPLICAS}",
        "            }",
        "            dictionary regions = {",
    ]
    for region_name, rect, expect in regions:
        lines += [
            f"                dictionary {region_name} = {{",
            f"                    int[] rect = [{', '.join(str(r) for r in rect)}]",
            f"                    double[] expect = [{', '.join(repr(e) for e in color(expect))}]",
            "                }",
        ]
    lines += [
        "            }",
        "        }",
        "    }",
        '    defaultPrim = "World"',
        f'    doc = "{doc} Written by tools/make_calibration.py."',
        "    metersPerUnit = 1",
        '    upAxis = "Y"',
    ]
    return "\n".join(lines)


def write(name, scene_id, doc, body, regions):
    usda = f"""#usda 1.0
(
{header(scene_id, doc, regions)}
)

def Xform "World" (
    prepend apiSchemas = ["ColorSpaceAPI"]
)
{{
    uniform token colorSpace:name = "lin_rec709_scene"

{body}
{LOOKS}}}
"""
    (OUT / f"{name}.usda").write_text(usda, newline="\n")


def scaled(k):
    return tuple(k * f32(a) for a in ALBEDO)


def sun():
    # The camera 1 m above the plane looks straight down: image x is world +x, image up is
    # world -z, and pixel column u spans world x in [2u/64 - 1, 2(u+1)/64 - 1].
    height = 1.0
    edge_column, edge_share = 32, 0.75
    edge_x = height * (2.0 * (edge_column + 1 - edge_share) / EXTENT - 1.0)
    # Karma takes a distant light's cone in single precision: at 0.53 degrees its 1 - cos θmax
    # loses 0.25%, at 5 degrees under 1e-4.
    angle = f32(5.0)
    sin2 = math.sin(math.radians(angle / 2.0)) ** 2
    # Radiance chosen so the plane's illuminance is about π lux: it reflects about its albedo
    # in nits.
    intensity = f32(1.0 / sin2)
    radiance = intensity * sin2
    body = (
        camera((0, height, 0), (-90, 0, 0))
        + plane("Plane", [(edge_x, 0, 50), (50, 0, 50), (50, 0, -50), (edge_x, 0, -50)])
        + f"""    def DistantLight "Sun"
    {{
        float inputs:angle = {fmt(angle)}
        float inputs:intensity = {fmt(intensity)}
        bool inputs:normalize = 0
        float3 xformOp:rotateXYZ = (-90, 0, 0)
        uniform token[] xformOpOrder = ["xformOp:rotateXYZ"]
    }}
"""
    )
    rows = (8, EXTENT - 8)
    regions = [
        ("beside_edge", (edge_column - 4, rows[0], edge_column, rows[1]), (0, 0, 0)),
        ("edge_column", (edge_column, rows[0], edge_column + 1, rows[1]),
         scaled(edge_share * radiance)),
        ("past_edge", (edge_column + 1, rows[0], edge_column + 2, rows[1]), scaled(radiance)),
        ("lit", (edge_column + 8, rows[0], EXTENT - 4, rows[1]), scaled(radiance)),
    ]
    write("sun", "C01",
          "Calibration: a Lambert plane under a 5-degree sun, its edge a quarter of the way "
          "into a pixel column.",
          body, regions)


def rect_irradiance(radiance, x1, x2, z1, z2, d):
    """Irradiance at a point d m below a parallel rectangle [x1, x2] x [z1, z2] (relative to the
    point) of uniform radiance: the corner form factor's odd extension, summed by
    inclusion-exclusion."""

    def corner(a, b):
        a, b = a / d, b / d
        ra, rb = math.sqrt(1 + a * a), math.sqrt(1 + b * b)
        return a / ra * math.atan(b / ra) + b / rb * math.atan(a / rb)

    s = corner(x2, z2) - corner(x1, z2) - corner(x2, z1) + corner(x1, z1)
    return radiance / 2.0 * s


def rect():
    height, light_height = 2.5, 1.0
    width, depth = 1.0, 0.5
    radiance = 10.0
    body = (
        camera((0, height, 0), (-90, 0, 0))
        + plane("Plane", [(-50, 0, 50), (50, 0, 50), (50, 0, -50), (-50, 0, -50)])
        + f"""    def RectLight "Panel"
    {{
        float inputs:width = {fmt(width)}
        float inputs:height = {fmt(depth)}
        float inputs:intensity = {fmt(radiance)}
        bool inputs:normalize = 0
        double3 xformOp:translate = (0, {fmt(light_height)}, 0)
        float3 xformOp:rotateXYZ = (-90, 0, 0)
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateXYZ"]
    }}
"""
    )

    def region_mean(rect_px):
        # The box filter makes each pixel the mean over its footprint, so a region's mean is the
        # irradiance averaged over its footprint on the plane.
        x0, y0, x1, y1 = rect_px
        n = 8
        total, count = 0.0, 0
        for v in range(y0, y1):
            for u in range(x0, x1):
                for j in range(n):
                    for i in range(n):
                        su = u + (i + 0.5) / n
                        sv = v + (j + 0.5) / n
                        px = height * (2.0 * su / EXTENT - 1.0)
                        # Image up is world -z.
                        pz = height * (2.0 * sv / EXTENT - 1.0)
                        total += rect_irradiance(
                            radiance,
                            -width / 2 - px, width / 2 - px,
                            -depth / 2 - pz, depth / 2 - pz,
                            light_height,
                        )
                        count += 1
        return scaled(total / count / math.pi)

    regions = []
    for region_name, r in [
        ("under_center", (30, 30, 34, 34)),
        ("under_corner", (36, 33, 40, 37)),
        ("off_light", (50, 8, 56, 14)),
    ]:
        regions.append((region_name, r, region_mean(r)))
    write("rect", "C02",
          "Calibration: a Lambert plane under a rect light, seen through the light.",
          body, regions)


DOME_W, DOME_H = 512, 256
DOME_COLS, DOME_ROWS = 8, 4
DOME_INTENSITY = 2.0


def dome_block(row, col):
    """Each block's color differs from every other's, so a turn or mirror shows."""
    return ((col + 1) / DOME_COLS, (row + 1) / DOME_ROWS, 0.5)


def exr(width, height, pixel):
    """The bytes of a float RGB scanline OpenEXR, ZIP-compressed, with Rec.709 chromaticities:
    `pixel(x, y)` gives row y from the top."""

    def attr(name, ty, data):
        return name.encode() + b"\0" + ty.encode() + b"\0" + struct.pack("<i", len(data)) + data

    channels = b"".join(c.encode() + b"\0" + struct.pack("<iBBBBii", 2, 0, 0, 0, 0, 1, 1)
                        for c in "BGR") + b"\0"
    box = struct.pack("<iiii", 0, 0, width - 1, height - 1)
    header = (
        struct.pack("<ii", 20000630, 2)
        + attr("channels", "chlist", channels)
        + attr("chromaticities", "chromaticities",
               struct.pack("<8f", 0.64, 0.33, 0.30, 0.60, 0.15, 0.06, 0.3127, 0.3290))
        + attr("compression", "compression", bytes([3]))
        + attr("dataWindow", "box2i", box)
        + attr("displayWindow", "box2i", box)
        + attr("lineOrder", "lineOrder", bytes([0]))
        + attr("pixelAspectRatio", "float", struct.pack("<f", 1.0))
        + attr("screenWindowCenter", "v2f", struct.pack("<ff", 0.0, 0.0))
        + attr("screenWindowWidth", "float", struct.pack("<f", 1.0))
        + b"\0"
    )
    lines_per_chunk = 16
    chunks = []
    for y0 in range(0, height, lines_per_chunk):
        raw = bytearray()
        for y in range(y0, min(y0 + lines_per_chunk, height)):
            row = [pixel(x, y) for x in range(width)]
            for c in (2, 1, 0):
                raw += struct.pack(f"<{width}f", *(p[c] for p in row))
        # OpenEXR's ZIP: even bytes then odd bytes, then a byte delta, then zlib.
        split = raw[0::2] + raw[1::2]
        delta = bytearray(split)
        for i in range(len(split) - 1, 0, -1):
            delta[i] = (split[i] - split[i - 1] + 128) & 0xFF
        packed = zlib.compress(bytes(delta), 9)
        data = packed if len(packed) < len(raw) else bytes(raw)
        chunks.append(struct.pack("<ii", y0, len(data)) + data)
    offset = len(header) + 8 * len(chunks)
    table = b""
    for chunk in chunks:
        table += struct.pack("<Q", offset)
        offset += len(chunk)
    return header + table + b"".join(chunks)


def pixel_direction(cu, cv):
    """The unit direction through image point (cu, cv) in pixels, top-left origin, of a camera at
    the origin looking along -Z with +Y up."""
    x, y = 2.0 * cu / EXTENT - 1.0, 1.0 - 2.0 * cv / EXTENT
    n = math.sqrt(x * x + y * y + 1.0)
    return (x / n, y / n, -1.0 / n)


def region_corners(rect_px):
    x0, y0, x1, y1 = rect_px
    return [pixel_direction(u, v) for u in (x0, x1) for v in (y0, y1)]


def dome():
    # The UsdLux latlong: column u at longitude π - 2πu, row v at latitude π/2 - πv, longitude 0
    # looking along +Z and π/2 along +X. Blocks are 45 degrees square.
    bw, bh = DOME_W // DOME_COLS, DOME_H // DOME_ROWS
    texture = exr(DOME_W, DOME_H, lambda x, y: dome_block(y // bh, x // bw))
    # Named by its hash, as scenes name what they reference, so the scene's bytes pin it.
    texture_name = hashlib.sha256(texture).hexdigest() + ".exr"
    for old in OUT.glob("*.exr"):
        old.unlink()
    (OUT / texture_name).write_bytes(texture)

    # A sun in view, at the pixel point below, proves that the script shows a distant light's
    # disc to the camera, as orr does, on top of the dome behind it.
    sun_angle = f32(10.0)
    sun_radiance = f32(50.0)
    sun_pixel = (20.5, 16.5)
    d = pixel_direction(*sun_pixel)
    # rotateXYZ (a, b, 0) turns the light's +Z, away from where it shines, to
    # (cos a sin b, -sin a, cos a cos b).
    a = f32(math.degrees(-math.asin(d[1])))
    b = f32(math.degrees(math.atan2(d[0], d[2])))
    ra, rb = math.radians(a), math.radians(b)
    to_sun = (math.cos(ra) * math.sin(rb), -math.sin(ra), math.cos(ra) * math.cos(rb))
    sun_cap = math.radians(sun_angle / 2.0)

    body = (
        camera((0, 0, 0), (0, 0, 0))
        + plane("Floor", [(-1000, -1, 1000), (1000, -1, 1000), (1000, -1, -1000),
                          (-1000, -1, -1000)])
        + f"""    def DomeLight "Sky"
    {{
        asset inputs:texture:file = @{texture_name}@
        token inputs:texture:format = "latlong"
        float inputs:intensity = {fmt(DOME_INTENSITY)}
    }}

    def DistantLight "Sun"
    {{
        float inputs:angle = {fmt(sun_angle)}
        float inputs:intensity = {fmt(sun_radiance)}
        bool inputs:normalize = 0
        float3 xformOp:rotateXYZ = {vec((a, b, 0))}
        uniform token[] xformOpOrder = ["xformOp:rotateXYZ"]
    }}
"""
    )

    def angle_to_sun(w):
        return math.acos(max(-1.0, min(1.0, sum(p * q for p, q in zip(w, to_sun)))))

    def block(rect_px):
        # The image's right half is longitude just under π (column 0), its left half just over
        # -π (column 7). The region must sit inside one block, clear of its edges, since the
        # texture filter blends across them.
        margin = math.radians(2.5)
        col_step, row_step = 2 * math.pi / DOME_COLS, math.pi / DOME_ROWS
        blocks = set()
        for x, y, z in region_corners(rect_px):
            lon = math.atan2(x, z)
            lat = math.asin(y)
            s = (math.pi - lon) % (2 * math.pi) / col_step
            t = (math.pi / 2 - lat) / row_step
            for w, step in ((s, col_step), (t, row_step)):
                assert min(w - math.floor(w), math.ceil(w) - w) * step > margin, rect_px
            blocks.add((math.floor(t), math.floor(s) % DOME_COLS))
        assert len(blocks) == 1, (rect_px, blocks)
        (row, col), = blocks
        return tuple(DOME_INTENSITY * c for c in dome_block(row, col))

    def sky(rect_px):
        for w in region_corners(rect_px):
            assert angle_to_sun(w) > sun_cap + math.radians(2.5), rect_px
        return block(rect_px)

    def disc(rect_px):
        for w in region_corners(rect_px):
            assert angle_to_sun(w) < sun_cap - math.radians(1.0), rect_px
        return tuple(e + sun_radiance for e in block(rect_px))

    # An upward plane sees rows 0 and 1, each block π/4 wide in longitude, with
    # ∫ sin φ cos φ dφ = (sin²φ1 - sin²φ0) / 2 = 1/4 over each row's 45 degrees of latitude.
    # The sun's disc, wholly above the horizon, adds L π sin²θmax times the cosine to its center.
    irradiance = [0.0, 0.0, 0.0]
    for row in (0, 1):
        for col in range(DOME_COLS):
            for c, value in enumerate(dome_block(row, col)):
                irradiance[c] += DOME_INTENSITY * value * (math.pi / 4) * 0.25
    assert math.asin(to_sun[1]) > sun_cap
    sun_irradiance = sun_radiance * math.pi * math.sin(sun_cap) ** 2 * to_sun[1]
    # Colored light on a colored floor: the product is taken where orr takes it.
    floor = product(tuple(f32(al) for al in ALBEDO),
                    tuple((e + sun_irradiance) / math.pi for e in irradiance))
    regions = [
        ("sky_left", (4, 4, 12, 26), sky),
        ("sky_right", (38, 6, 58, 26), sky),
        ("sun_disc", (19, 15, 22, 18), disc),
    ]
    regions = [(n, r, f(r)) for n, r, f in regions] + [("floor", (8, 40, 56, 60), floor)]
    write("dome", "C03",
          "Calibration: a latlong dome of 8 x 4 constant blocks and a sun over a Lambert "
          "plane.",
          body, regions)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    sun()
    rect()
    dome()
