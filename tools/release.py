"""Publishes the scenes and their references as a GitHub release that orr's render tests
pin. Run it with hython, as tools/render.py, from a clean checkout of a commit that is on
GitHub, once tools/render.py has rendered every scene's reference with its renderer:

    hython tools/release.py              # tag render-YYYY.MM.DD, or .1, .2... if taken today
    hython tools/release.py --tag render-2026.12.01.1
    hython tools/release.py --dry-run    # lay the release out under build/release/ only

It checks each reference current with its renderer's script, as `tools/render.py --stale`
does, which needs Blender and, for a scene tools/render.py gives Karma, hython. It picks the
scenes and references tools/write_playlists.py does and lays the release out as the playlists'
own tree in `build/release/<tag>/`: `quick.toml` and `complete.toml` at its root, and each
scene's files under its name, so `lights/rect` has `lights/rect/rect.usda`, `0.exr`, `1.exr`
and `sidecar.json`. A file the stage reads (a texture, a sublayer) keeps its path relative to
the stage. `ORR_PLAYLISTS=build/release/<tag>` runs orr's tests against that tree before
anything is published.

Each released playlist adds a `[sha256]` table, every file of its scenes by its path in the
tree, those the stages read included:

    [sha256]
    "lights/rect/rect.usda" = "<sha256>"

The release's assets are the two playlists, under those names; `SHA256SUMS`, their sha256s,
uploaded first; and every other file once, named by its sha256. To bump orr's pins, Renovate
finds a pinned sha256 in `SHA256SUMS` and reads the new release's line for the same playlist,
so it needn't download the release to hash its assets. A release is
made as a draft, filled, then published, so nobody sees one half uploaded. Needs `gh`, signed
in to an account that can write releases here.
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import OpenImageIO as oiio
from pxr import Sdf, UsdUtils

sys.path.insert(0, str(Path(__file__).resolve().parent))

import render
from render_karma import EXR_ATTRIBUTES, REPO, git
from write_playlists import playlists, string

GITHUB = "pavlov-net/orr_assets"
# A release's tag, which Renovate reads as a version when it bumps orr's pins.
TAG = re.compile(r"render-\d{4}\.\d{2}\.\d{2}(\.\d+)?")
# How many files one `gh release upload` takes, which keeps its command line short on Windows.
UPLOAD_BATCH = 50


def fail(msg):
    sys.exit(f"release.py: {msg}")


def inside(path):
    """Whether `path`, a relative POSIX path, stays inside the tree."""
    parts = Path(path).parts
    return bool(parts) and ".." not in parts and not Path(path).is_absolute()


def dependencies(stage):
    """The files the stage reads, besides itself."""
    layers, assets, unresolved = UsdUtils.ComputeAllDependencies(Sdf.AssetPath(str(stage)))
    if unresolved:
        fail(f"{stage}: unresolved {list(unresolved)}")
    # Paths as the stage reaches them, not through links, which the release doesn't keep.
    files = {Path(os.path.abspath(f)) for f in [layer.realPath for layer in layers] + assets}
    files.discard(Path(os.path.abspath(stage)))
    return sorted(files)


def layout(entries):
    """Each scene's files by their path in the release tree, and every path's source."""
    sources, scenes = {}, {}
    for e in entries:
        stage = f"{e.name}/{e.stage.name}"
        paths = {e.stage: stage}
        for file in dependencies(e.stage):
            try:
                rel = os.path.relpath(file, e.stage.parent)
            except ValueError:  # on another drive
                fail(f"{e.stage} reads {file}, on another drive")
            paths[file] = Path(os.path.normpath(os.path.join(e.name, rel))).as_posix()
        for file in [*e.replicas, *filter(None, [e.sidecar])]:
            paths[file] = f"{e.name}/{file.name}"
        for file, path in paths.items():
            if not inside(path):
                fail(f"{e.stage} reads {file}, which lands outside the release, at {path}")
            other = sources.setdefault(path, file)
            if other.resolve() != file.resolve():
                fail(f"{other} and {file} both land at {path}")
        scenes[e.name] = paths
    return scenes, sources


def extra_exr_attributes(path):
    """The header attributes of the EXR at `path` beyond those the render scripts keep, other than
    those OpenImageIO makes up as it reads: a renderer's record of the time, the host, the user
    or local paths, if a script didn't strip it."""
    image = oiio.ImageBuf(str(path))
    found = set()
    for part in range(max(image.nsubimages, 1)):
        image.reset(str(path), subimage=part, miplevel=0)
        image.init_spec(str(path), part, 0)
        if image.has_error:
            fail(f"{path} part {part}: {image.geterror()}")
        names = {a.name for a in image.spec().extra_attribs}
        found |= {n for n in names - EXR_ATTRIBUTES if not n.startswith(("oiio:", "openexr:"))}
    return found


def renderers(entries):
    """What rendered the references of `entries`, from their sidecars, such as `Blender 5.4.0
    (a1b2c3d4e5f6) Cycles`."""
    found = set()
    for e in entries:
        if e.sidecar is None:
            continue
        sidecar = json.loads(e.sidecar.read_text(encoding="utf-8"))
        if "blender_version" in sidecar:
            found.add(f"Blender {sidecar['blender_version']} ({sidecar['blender_build']}) Cycles")
        elif "karma_version" in sidecar:
            found.add(f"Karma {sidecar['karma_version']}")
        else:
            fail(f"{e.sidecar} doesn't say what rendered it")
    return sorted(found)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def release(*args, check=True, quiet=False):
    """Runs `gh release` on this repository; returns whether it succeeded. `quiet` keeps its
    output, such as "release not found", off the console."""
    run = subprocess.run(
        ["gh", "release", *args, "--repo", GITHUB], check=check, capture_output=quiet
    )
    return run.returncode == 0


def found(api_path):
    """Whether GitHub's API has `api_path` in this repository."""
    run = subprocess.run(
        ["gh", "api", f"repos/{GITHUB}/{api_path}", "--silent"], capture_output=True, check=False
    )
    return run.returncode == 0


def taken(tag):
    """Whether `tag` names a release, a draft or a tag left from a deleted release: a new
    release would get its commit, or gh would act on the old draft."""
    return found(f"git/ref/tags/{tag}") or release("view", tag, check=False, quiet=True)


def free_tag(day, check):
    """`day`'s first tag no release has taken, `day` then `day.1`, `day.2`...; `day` itself
    where `check` is off."""
    tag, n = day, 0
    while check and taken(tag):
        n += 1
        tag = f"{day}.{n}"
    return tag


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--tag", help="the release's tag; by default today's first free one")
    parser.add_argument("--dry-run", action="store_true", help="lay the release out, publish none")
    args = parser.parse_args()

    if not args.dry_run and git("status", "--porcelain", "--", "scenes", "tools"):
        fail("scenes/ or tools/ has changes that aren't committed, which the release wouldn't name")
    if args.tag is None:
        args.tag = free_tag(time.strftime("render-%Y.%m.%d"), check=not args.dry_run)
    if not TAG.fullmatch(args.tag):
        fail(f"tag {args.tag} isn't render-YYYY.MM.DD or render-YYYY.MM.DD.N")
    commit = git("rev-parse", "HEAD")
    if not args.dry_run:
        if not found(f"commits/{commit}"):
            fail(f"{commit} isn't on GitHub; push it first")
        if taken(args.tag):
            fail(f"{args.tag} is taken; pass another --tag")
    lists = playlists()

    # Every scene must pass the linter, and every rendered scene's reference must be current.
    old = render.stale([e.stage for e in lists["complete"]])
    if old:
        names = " ".join(render.name(s) for group in old.values() for s in group)
        fail(f"these references are missing or stale; render them with render.py first: {names}")

    scenes, sources = layout(lists["complete"])
    for path, source in sources.items():
        if source.suffix.lower() == ".exr" and (extra := extra_exr_attributes(source)):
            fail(f"{source}'s header holds {sorted(extra)}, which no release may hold")
    out = REPO / "build" / "release" / args.tag
    assets = out.with_name(f"{args.tag}.assets")
    shutil.rmtree(out, ignore_errors=True)
    shutil.rmtree(assets, ignore_errors=True)
    assets.mkdir(parents=True)
    hashes = {}
    for path, source in sources.items():
        (out / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, out / path)
        hashes[path] = sha256(out / path)
        shutil.copyfile(source, assets / hashes[path])
    sums = ""
    for name, entries in lists.items():
        text = "\n".join(e.toml(lambda f, e=e: scenes[e.name][f]) for e in entries)
        files = sorted({p for e in entries for p in scenes[e.name].values()})
        text += "\n[sha256]\n" + "".join(f"{string(p)} = {string(hashes[p])}\n" for p in files)
        (out / f"{name}.toml").write_text(text, encoding="utf-8", newline="\n")
        shutil.copyfile(out / f"{name}.toml", assets / f"{name}.toml")
        sums += f"{sha256(out / f'{name}.toml')}  {name}.toml\n"
        print(f"{name}.toml: {len(entries)} scenes, {len(files)} files")
    (assets / "SHA256SUMS").write_text(sums, encoding="utf-8", newline="\n")
    if args.dry_run:
        print(f"laid out in {out}; ORR_PLAYLISTS={out} runs orr's tests against it")
        return

    notes = (
        f"Scenes and references from {GITHUB}@{commit}, rendered by "
        f"{', '.join(renderers(lists['complete']))}. "
        f"quick.toml lists {len(lists['quick'])} scenes and complete.toml "
        f"{len(lists['complete'])}; every other asset is named by its sha256."
    )
    release(
        "create", args.tag, "--draft", "--target", commit, "--title", args.tag, "--notes", notes
    )
    files = sorted(str(f) for f in assets.iterdir() if f.name != "SHA256SUMS")
    try:
        # First, so that Renovate reaches it before the other small assets.
        release("upload", args.tag, str(assets / "SHA256SUMS"))
        for i in range(0, len(files), UPLOAD_BATCH):
            release("upload", args.tag, *files[i : i + UPLOAD_BATCH])
        release("edit", args.tag, "--draft=false")
    except subprocess.CalledProcessError:
        # The draft goes, so that the same tag can be tried again.
        release("delete", args.tag, "--yes", check=False)
        fail(f"publishing {args.tag} failed; its draft is deleted")
    print(f"published https://github.com/{GITHUB}/releases/tag/{args.tag}")


if __name__ == "__main__":
    main()
