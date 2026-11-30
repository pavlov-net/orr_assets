"""Writes the playlists orr's render tests run for this checkout: `build/playlists/quick.toml`,
the scenes tagged `quick`, and `build/playlists/complete.toml`, every scene. Run it with
hython, as tools/render_karma.py, after rendering:

    hython tools/write_playlists.py

and point orr at them with `ORR_PLAYLISTS=<this checkout>/build/playlists`.

A playlist lists each scene under its path below `scenes/` without `.usda`, with its stage and,
once render_karma.py has rendered them, its Karma replicas and sidecar. Every path is relative
to the playlist, so orr needs to know nothing of where this checkout keeps its files:

    [[scene]]
    name = "lights/rect"
    stage = "../../scenes/lights/rect.usda"
    replicas = ["../karma/lights/rect.ref/0.exr", "../karma/lights/rect.ref/1.exr"]
    sidecar = "../karma/lights/rect.ref/sidecar.json"

A Karma scene with no reference yet is listed without one, and orr reports it as not assessed.
A layer under `scenes/` with no `orr` test data in its header isn't a scene and isn't listed.
"""

import json
import os
import sys
from pathlib import Path

from pxr import Sdf, Tf

from render_karma import REPO, reference_dir

OUT = REPO / "build" / "playlists"


def relative(path):
    return Path(os.path.relpath(path, OUT)).as_posix()


def string(text):
    """`text` as a TOML basic string, whose escapes are JSON's."""
    return json.dumps(text, ensure_ascii=False)


def strings(value):
    """The strings of `value`, a USD string[], which Sdf returns as a Vt.StringArray."""
    if isinstance(value, (str, dict)):
        return []
    try:
        return [v for v in value if isinstance(v, str)]
    except TypeError:
        return []


def entry(scene):
    """The scene's tags and its playlist entry; None for a layer with no `orr` test data. A
    layer that won't open, or whose `orr` isn't a dictionary, is in every playlist, for orr to
    report it."""
    name = scene.relative_to(REPO / "scenes").with_suffix("").as_posix()
    try:
        layer = Sdf.Layer.FindOrOpen(str(scene))
    except Tf.ErrorException:
        layer = None
    if layer and "orr" not in layer.customLayerData:
        return None
    header = layer.customLayerData["orr"] if layer else None
    if not isinstance(header, dict):
        header = {"tags": ["quick"]}
    tags = header.get("tags")
    lines = ["[[scene]]", f"name = {string(name)}", f"stage = {string(relative(scene))}"]
    sidecar = reference_dir(scene) / "sidecar.json"
    if "karma" in header and sidecar.is_file():
        try:
            replicas = json.loads(sidecar.read_text(encoding="utf-8"))["replicas"]
            paths = ", ".join(string(relative(sidecar.parent / r)) for r in replicas)
            lines.append(f"replicas = [{paths}]")
        except (ValueError, KeyError, TypeError):
            pass  # The sidecar alone, which orr reports as broken.
        lines.append(f"sidecar = {string(relative(sidecar))}")
    return strings(tags), "\n".join(lines) + "\n"


def main():
    scenes = sorted((REPO / "scenes").rglob("*.usda"))
    entries = [e for e in map(entry, scenes) if e is not None]
    OUT.mkdir(parents=True, exist_ok=True)
    playlists = {
        "quick": [text for tags, text in entries if "quick" in tags],
        "complete": [text for _, text in entries],
    }
    for name, texts in playlists.items():
        if not texts:
            sys.exit(f"no scene for {name}.toml, which orr refuses")
        (OUT / f"{name}.toml").write_text("\n".join(texts), encoding="utf-8")
        print(f"{OUT / name}.toml: {len(texts)} scenes")


if __name__ == "__main__":
    main()
