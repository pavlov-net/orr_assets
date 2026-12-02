# orr_assets

Test scenes for [orr](https://github.com/pavlov-net/orr). The scenes are CC0 1.0
([scenes/LICENSE](scenes/LICENSE)); the code is MIT OR Apache-2.0.

Each scene is a `.usda` under `scenes/` whose layer header carries its test data. With prek and
typos installed, `prek install` makes each commit run ruff, typos and `tools/lint_scenes.py`, as
CI does. Render scenes' Karma references with `tools/render_karma.py`, and publish them as a
release that orr pins with `tools/release.py`. `tools/render_blender.py` renders and checks Blender
Cycles references the same way, which releases don't carry.
