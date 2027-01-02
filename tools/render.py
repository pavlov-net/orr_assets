"""Renders the references of scenes that are missing or stale, each with its renderer: Blender
Cycles, through tools/render_blender.py, except where RENDERERS below names another. Run it
with any Python that has pxr and numpy, such as hython:

    hython tools/render.py                       # every scene under scenes/tests/
    hython tools/render.py --stale               # list what needs rendering, render nothing
    hython tools/render.py --device CUDA scenes/tests/glass/*.usda

It runs each renderer's script over that renderer's scenes: Blender from `BLENDER`, or
`blender` on the path, and hython from `HYTHON`, or `hython` on the path. A renderer whose
scenes are all current isn't started. tools/write_playlists.py and tools/release.py take each
scene's reference from its renderer's directory under `build/`.
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lint_scenes import SCENES, is_scene

DEFAULT = "blender"
TOOLS = Path(__file__).resolve().parent
# Scenes another renderer makes the reference of, by their name below scenes/tests/, each with why.
RENDERERS = {
    "glass/nested": "karma",  # Cycles has no dielectric priority, so takes each IOR against air.
    "glass/overlaps": "karma",  # As above, and Cycles would also draw the faces a priority hides.
}


def fail(msg):
    sys.exit(f"render.py: {msg}")


def name(scene):
    """The scene's name, its path below `scenes/tests/` without `.usda`, as playlists list it."""
    try:
        return Path(scene).resolve().relative_to(SCENES).with_suffix("").as_posix()
    except ValueError:
        fail(f"{scene} isn't under {SCENES}")


def renderer(scene):
    """The renderer that makes `scene`'s reference."""
    return RENDERERS.get(name(scene), DEFAULT)


def check_renderers():
    """Fails where RENDERERS names a scene that doesn't exist or a renderer there is no script
    for."""
    for scene, r in RENDERERS.items():
        if r not in ("blender", "karma"):
            fail(f"RENDERERS gives {scene} renderer {r!r}, which has no script")
        if not (SCENES / f"{scene}.usda").is_file():
            fail(f"RENDERERS names {scene}, which isn't a scene")


def command(r, scenes, stale, device):
    """The command that runs renderer `r`'s script over `scenes`."""
    flags = ["--stale"] if stale else []
    if r == "blender":
        blender = os.environ.get("BLENDER", "blender")
        script = str(TOOLS / "render_blender.py")
        python = ["-b", "--factory-startup", "--python-exit-code", "1", "--python", script, "--"]
        return [blender, *python, *flags, "--device", device, *map(str, scenes)]
    hython = os.environ.get("HYTHON", "hython")
    return [hython, str(TOOLS / "render_karma.py"), *flags, *map(str, scenes)]


def run(r, scenes, stale, device, **kwargs):
    """Runs renderer `r`'s script over `scenes`."""
    cmd = command(r, scenes, stale, device)
    env = dict(os.environ)
    if r == "blender":
        # Blender renders in its own color configuration, not one hython sets.
        env.pop("OCIO", None)
    try:
        return subprocess.run(cmd, check=False, env=env, **kwargs)
    except FileNotFoundError:
        variable = "BLENDER" if r == "blender" else "HYTHON"
        fail(f"no {cmd[0]} to render with; put it on the path or set {variable}")


def by_renderer(scenes):
    """`scenes`, resolved, grouped by the renderer that makes their reference."""
    groups = {}
    for scene in scenes:
        groups.setdefault(renderer(scene), []).append(Path(scene).resolve())
    return groups


def stale(scenes, device="OPTIX"):
    """Those of `scenes` whose reference is missing or stale, by renderer, as each renderer's
    script finds them."""
    result = {}
    for r, group in by_renderer(scenes).items():
        checked = run(r, group, True, device, capture_output=True, text=True)
        if checked.returncode != 0:
            fail(f"{r} couldn't check its scenes:\n{checked.stdout}{checked.stderr}")
        # Not by line, as what the renderer logs may run into the script's lines, and it names
        # current scenes too.
        if old := [s for s in group if f"stale: {s}" in checked.stdout]:
            result[r] = old
    return result


def main():
    parser = argparse.ArgumentParser(prog="render.py", description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--stale",
        action="store_true",
        help="list the scenes whose reference needs rendering, and render none",
    )
    parser.add_argument("--device", default="OPTIX", help="Blender's Cycles device")
    parser.add_argument("scenes", nargs="*", type=Path)
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    args = parser.parse_args(argv)
    check_renderers()
    scenes = args.scenes or [p for p in sorted(SCENES.rglob("*.usda")) if is_scene(p)]
    old = stale(scenes, args.device)
    for r, group in old.items():
        for scene in group:
            print(f"{name(scene)}: {r}")
    if args.stale or not old:
        return
    failed = [r for r, group in old.items() if run(r, group, False, args.device).returncode != 0]
    if failed:
        fail(f"{', '.join(failed)} failed to render some scenes")


if __name__ == "__main__":
    main()
