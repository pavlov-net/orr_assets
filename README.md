# orr_assets

Test scenes for [orr](https://github.com/pavlov-net/orr). The scenes are CC0 1.0
([scenes/LICENSE](scenes/LICENSE)), as are the stages ([stages/LICENSE](stages/LICENSE)); the
code is MIT OR Apache-2.0.

Each scene is a `.usda` under `scenes/` whose layer header carries its test data. With prek and
typos installed, `prek install` makes each commit run ruff, typos and `tools/lint_scenes.py`, as
CI does. Render the scenes' references with `tools/render.py`, and publish them as a release
that orr pins with `tools/release.py`. A scene's reference comes from Blender Cycles
(`tools/render_blender.py`) unless `tools/render.py` gives it another renderer, such as Karma
(`tools/render_karma.py`), with the reason. orr reads only the renders its playlists list, so
renderers can change without orr changing.

Stages under `stages/` are not tests: they carry no test data, no references and no playlist
entries, and the lint skips them. orr's `usd-viewer` example renders them, such as orr's logo,
`stages/logo.usda`.
