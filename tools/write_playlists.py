"""Writes the playlists orr's render tests run for this checkout: `build/playlists/quick.toml`,
the scenes tagged `quick`, and `build/playlists/complete.toml`, every scene. Run it with
hython, as tools/render_karma.py, after rendering:

    hython tools/write_playlists.py [--renderer blender]

and point orr at them with `ORR_PLAYLISTS=<this checkout>/build/playlists`. `--renderer blender`
lists tools/render_blender.py's references, under `build/blender/`, in place of Karma's.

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
tools/release.py picks the same scenes and writes them in the same format.
"""

import argparse
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

from pxr import Sdf, Tf
from render_karma import REPO, reference_dir

OUT = REPO / "build" / "playlists"


@dataclass
class Entry:
    """A scene of a playlist: its name and the files the playlist lists for it."""

    name: str
    stage: Path
    replicas: list = field(default_factory=list)
    sidecar: Path | None = None

    def toml(self, path):
        """The entry in a playlist, with `path` giving each file's path in it."""
        lines = ["[[scene]]", f"name = {string(self.name)}", f"stage = {string(path(self.stage))}"]
        if self.replicas:
            lines.append(f"replicas = [{', '.join(string(path(r)) for r in self.replicas)}]")
        if self.sidecar:
            lines.append(f"sidecar = {string(path(self.sidecar))}")
        return "\n".join(lines) + "\n"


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


def entry(scene, renderer="karma"):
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
    result = Entry(name, scene)
    sidecar = reference_dir(scene, renderer) / "sidecar.json"
    if "karma" in header and sidecar.is_file():
        try:
            replicas = json.loads(sidecar.read_text(encoding="utf-8"))["replicas"]
            result.replicas = [sidecar.parent / r for r in replicas]
        except (ValueError, KeyError, TypeError):
            pass  # The sidecar alone, which orr reports as broken.
        result.sidecar = sidecar
    return strings(header.get("tags")), result


def playlists(renderer="karma"):
    """Each playlist's name and its entries, with `renderer`'s references."""
    scenes = sorted((REPO / "scenes").rglob("*.usda"))
    entries = [e for e in (entry(s, renderer) for s in scenes) if e is not None]
    lists = {
        "quick": [e for tags, e in entries if "quick" in tags],
        "complete": [e for _, e in entries],
    }
    for name, scenes in lists.items():
        if not scenes:
            sys.exit(f"no scene for {name}.toml, which orr refuses")
    return lists


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--renderer", choices=("karma", "blender"), default="karma")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    def relative(path):
        return Path(os.path.relpath(path, OUT)).as_posix()

    for name, entries in playlists(args.renderer).items():
        (OUT / f"{name}.toml").write_text(
            "\n".join(e.toml(relative) for e in entries), encoding="utf-8"
        )
        print(f"{OUT / name}.toml: {len(entries)} scenes")


if __name__ == "__main__":
    main()
