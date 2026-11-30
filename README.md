# orr_assets

Test scenes and their reference renders for [orr](https://github.com/pavlov-net/orr).

- `scenes/`: the test scenes, one `.usda` each, with the test data in its layer header.
- `tools/`: the scripts that write the generated scenes (`make_*.py`) and render their Karma
  references (`render_karma.py`, run with Houdini's hython). References go to `build/karma/`.

## License

The code in `tools/` is licensed under either of [Apache License, Version 2.0](LICENSE-APACHE)
or [MIT license](LICENSE-MIT) at your option, as orr is.

The scenes in `scenes/` and the reference renders made from them are dedicated to the public
domain under [CC0 1.0](scenes/LICENSE).
