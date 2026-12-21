# Working on Lumen

- Use `pn.ui.X` or `from panel.ui import X` for layouts, widgets and panes. Never import `panel_material_ui` directly. If `dir(pn.ui)` has no equivalent, explain why next to the import and update the allowlist in `lumen/tests/test_panel_ui.py`.
- The build hook compiles JavaScript bundles. Never commit `*.bundle.js`.
- Run unit tests with `pixi run -e test-314 pytest --timeout=90 lumen/tests tests/evals`. For UI changes, add a Playwright test and run `pixi run -e test-ui pytest --ui --timeout=90 --browser chromium lumen/tests/flowdash/test_ui_*.py`.
- Run `pre-commit run --files <changed files>` before committing.
- Write concise PR descriptions in the first person singular. Explain the problem, the net change against the base branch and how you tested it. Skip the development history.
