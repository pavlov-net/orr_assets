# orr_assets

Test scenes for [orr](https://github.com/pavlov-net/orr). The scenes are CC0 1.0
([scenes/LICENSE](scenes/LICENSE)); the code is MIT OR Apache-2.0.

Each scene is a `.usda` under `scenes/` whose layer header carries its test data. Check scenes
with `python tools/lint_scenes.py` (pxr and numpy) before rendering their Karma references with
`hython tools/render_karma.py`.
