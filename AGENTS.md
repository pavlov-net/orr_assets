# orr_assets

Test scenes for [orr](https://github.com/pavlov-net/orr) and the tools that render and publish
their references. `README.md` covers the layout and the tools. To add or edit a scene, follow
`.claude/skills/test-scenes/SKILL.md`.

## Rules

- orr depends on orr_assets, never the reverse. Adding a scene, or changing which renderer makes
  its reference, never needs a change in orr.
- Keep the tools simple. A render script works around only what its renderer must; put what a
  renderer can read in the scene instead.
- Validating scenes belongs in tools/lint_scenes.py, and only where it's really needed, never in
  a render script.
- Published files (scenes, references, sidecars, release notes) and commits hold no machine
  names, user names or local paths. Record a tool's version, not its path.
- Before adding code to handle a case, show the case is real: check what the spec, the scenes
  and the renderer say it can be. A guard written from a guess hides mistakes; if the case can't
  happen, add nothing.

## Writing

- Plain words: no mannered prose and no invented jargon. Call a thing what the spec or the code
  calls it.
- American English: typos fails on British spellings.
- Comments are rare: only a reason, constraint or surprise the code can't show, in the present
  tense, with no history.
- Don't write into code, docs or scenes what another change can make wrong without touching them,
  such as render times, sample output or a function's current callers.

## Checks

- Keep checks few and sharp. Add a lint check or test only if it can catch a real mistake in a
  scene or a reference.
- Don't add checks that only repeat the code's logic, test trivial construction or show the
  language works. If a check's value is in doubt, leave it out.

## Commits

- Commit titles are one line saying what the change does. No body, no attribution lines and no
  issue ids.
- After `prek install`, `git commit` runs the hooks `README.md` describes. If one fails, fix the
  cause; never skip it.
