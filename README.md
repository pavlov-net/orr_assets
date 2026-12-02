# orr_assets

Test scenes for [orr](https://github.com/pavlov-net/orr). The scenes are CC0 1.0
([scenes/LICENSE](scenes/LICENSE)); the code is MIT OR Apache-2.0.

Each scene is a `.usda` under `scenes/` whose layer header carries its test data. With prek and
typos installed, `prek install` makes each commit run ruff, typos and `tools/lint_scenes.py`, as
CI does. Render scenes' Blender Cycles references with `tools/render_blender.py`, and publish
them as a release that orr pins with `tools/release.py`. orr reads only the renders its playlists
list, so a release can change renderers without orr changing. `tools/render_karma.py` renders and
checks Karma references the same way, to compare with.
