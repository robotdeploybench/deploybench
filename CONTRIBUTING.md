# Contributing to DeployBench

A change to a contact, event or clock can change a benchmark result. Explain
which behavior you intend to change and show how someone else can check it.

## Merging into main

Use a pull request for substantial or high-risk changes, including new tasks,
cross-module refactors and changes to scoring, physics, observations, public
APIs or release workflows. Even a one-line change can affect comparability.
Group related edits and their tests in one focused PR.

Maintainers with write access may commit small, low-risk changes directly to
`main` after running the relevant local checks. Examples include fixing a typo,
repairing a link or adding a test for existing behavior.

Authors with write access can merge their own PRs once checks pass on the
latest revision and review comments are resolved. After updating `main`, verify
the [YAM-5 checks](docs/evaluation.md#offline-validation).

## Develop locally

For simulation, follow the [Linux installation guide](docs/index.md#quickstart).
Run these checks from the checkout. Include the developer and visualization tools.

```bash
uv sync --locked --python 3.12 --extra mujoco --extra experiments --extra gym --extra viz --extra dev
source .venv/bin/activate
python .github/scripts/check-tree.py
ruff check .
ruff format --check .
pytest -m "not mujoco"
deploybench assets --check
```

Keep the registry, task definitions, parameter cards, protocols and metrics
importable without a simulator. Check the core in a separate environment when
changing an import or dependency.

```bash
uv venv runs/core-check --python 3.12
uv pip install --python runs/core-check/bin/python -e ".[dev]"
runs/core-check/bin/python -m pytest -m "not mujoco"
```

For changes to the simulator or a workcell, also run the affected integration
tests. For example, with the MuJoCo extras installed, exercise packing with
`MUJOCO_GL=egl pytest -m mujoco -k box_packing`. The first run needs GitHub
access to fetch the pinned robot model. Run the full simulator suite with
`MUJOCO_GL=egl pytest -m mujoco` before a release.

## Protect comparisons

- Include a failing case and a passing case for scoring changes. Cover release,
  subsequent disturbance, timeouts and resets where relevant. Recompute a
  development run with `deploybench verify <run-directory>`. Verification
  checks log-derived metrics. Test action replay separately for dynamics changes.
- For scene or controller changes, inspect contacts at the physics step and
  show matched views with the same seed, camera and robot. Report remaining
  overlaps, fallback actions and privileged inputs. Identify each tested solver.
- For performance work, compare the same actions, environment, machine and
  clock settings. Report initialization and steady-state timings separately.
  Keep the physics, control rate, scoring rules and visuals fixed.
- Keep test and tuning seeds in development. Keep private seeds, raw footage,
  credentials, unpublished weights and run directories out of Git. Report
  counts and reproducible commands without including private input data.
- Record the provenance and redistribution terms for any new source in
  [the source manifest](docs/source_manifest.yaml). Follow the
  [new task pipeline](docs/contributing.md#add-a-task) for new workcells.

## Version and review

If a change affects scores, timing semantics, physics or observations, state
which previous results remain comparable. Preserve released task versions
for replay. For an unreleased task, document the validation revision and
review the definition change before refreshing its fingerprint. Check
`deploybench fingerprint <task-id>` and `deploybench check <task-id>`.
Regenerate affected assets from their generators, check the SHA-256 manifest,
and confirm that unrelated assets have not changed.

When a PR is required, include the motivation, affected task versions,
commands, observed results and remaining limitations. Link the relevant task
page. List checks that could not run and the reason. Do not include claims
of hardware transfer based solely on simulated trials.

## Build the community documentation

Run the same strict build locally before sharing documentation changes.

```bash
uvx --from 'mkdocs==1.6.1' --with 'mkdocs-material==9.7.6' --with 'mkdocs-redirects==1.2.2' mkdocs build --strict
```

For a local preview, replace `build --strict` with `serve --strict` and open
[the local documentation](http://127.0.0.1:8000/). Edit the guides in `docs/`
and the navigation in `mkdocs.yml`.

Only the generated `site/` directory is suitable for Pages. Keep recordings,
model outputs and logs in the ignored `runs/` directory. The public benchmark
report and videos are maintained separately at [robotdeploybench.org](https://robotdeploybench.org).
