# DeployBench (Factory) experiment

**YAM-5 · Zero-shot preview.** The [configuration](../configs/benchmark.yaml)
supports dry runs and offline controls. Live inference requires verified model
access, pinned revisions, licenses and approved budgets. Report each protocol revision separately.

[Readiness](#before-live-inference) · [Seeds](#calibration-and-scored-seeds) · [Tasks](#work-orders) · [Scoring](#metrics) · [Models](#selected-systems)

## Calibration and scored seeds

| Phase | Environment seeds | Systems | Episodes | Use |
|---|---|---|---:|---|
| Calibration | 8, 9 | GPT-6.3 Astra, Dream-1, MolmoAct2 | 30 | Two runs per task per system across five tasks. Exclude from ranking. |
| Scored preview | 0, 1, 3 | All eleven systems and the shared expert | 180 | Freeze settings first. Publish per-seed results. |
| Reserve | 2 and 4 through 7 | None scheduled | 0 | Future validation only. These are public seeds. |

Each system runs once per task and seed. Calibration yields ten episodes per
system. Use them to check cameras, actions, videos, latency, costs, stalls and
scoring. Confirm the same deadline and stopping rule for every system on each task. Exclude
calibration, negative controls and invalidated technical attempts from scoring.

The full scored preview schedules 15 episodes per system plus 15 shared scripted
expert episodes. These public development seeds include expert tuning cases.
Report per-seed results as exploratory and reserve fresh seeds for a held-out study.

For a preliminary evaluation, set `preview_seed: 0` in a copy of the preview
settings and select the model with `--model`. This schedules all five work
orders and five matched expert references on one seed. The available seeds
are 0, 1 and 3. Choose the seed before inference. The report marks a complete
one-seed result as `preliminary`. Omit this setting for the full three-seed
evaluation. Keep the protocol fixed across seeds.

Compare the [scene hash](../deploybench/evaluation/scene.py) for each task
and seed before the first decision. It covers MuJoCo integration state, physical
parameters, robot targets, random generator state and workcell mechanisms.
Steel also includes Newton coordinates, collision groups, gravity flags and joint limits.
A mismatch with the reference or another system stops the batch. Reset memory each episode.
Record sampling settings and model seeds when available. Environment seeds
alone cannot guarantee deterministic inference. Zero-shot excludes DeployBench
training, demonstrations, expert guidance and privileged state. Disclose prior
robot training. Freeze prompts, tools and adapters before scoring. Do not tune them on scored seeds.

## Work orders

All systems in a cohort share one solver, bimanual YAM (`i2rt_yam_bimanual`),
actuator limits and a 20 Hz control loop. The reference configuration uses MuJoCo.

| Workcell | Full order | What earns one unit |
|---|---|---|
| [Artichoke Loading](tasks/artichoke-loading.md) | 10 heads | One distinct head seated in the departing funnel, stem down, within the tolerances below |
| [Box Packing](tasks/box-packing.md) | 12 boxes in one bottom layer | One correctly packed, retained box |
| [Screw Sorting](tasks/screw-sorting.md) | 9 screws, three each of M3 × 10, 20 and 40 mm | One screw retained in its correct bin |
| [Camshaft Tending](tasks/camshaft-tending.md) | 10 shafts, five from each side on the moving line | One released shaft supported at both journals and accepted by the carrier. Cap credit at five per side. |
| [Box Folding](tasks/box-folding.md) | One box using the folding jig | One stable box after seating, extraction, release and the retention check. |

### Shared acceptance rules for YAM-5

For `deploybench.yam/9`, every LLM, generalist, vision-language-action model,
served policy, local policy and scripted reference faces the same simulator
judge. Use the same work order, quantities, initial scene, tolerances, scoring
and task clocks for every scored system. Calibration uses the same physical
tests with its own time budget. The expert has privileged observations and
serves only as the reference. Only the judge reads the milestone evidence.
Record adapter-specific action frequencies and input formats separately.

At each Artichoke Loading sector exit, **one and the same head** must satisfy
all of the following conditions for credit.

- Its centre lies within 30 mm horizontally of the opening centre and strictly
  between 75 mm below and 50 mm above the plate surface.
- Its stem points down with the head axis within 30° of vertical.
- It has active physical contact with a collision facet of that specific funnel
  at exit. Contact with the adjacent plate or another funnel is insufficient.
- It has had no robot contact in the last 0.25 s, including the exit instant.

Each exit pays at most once. Each head can count only once. Occupancy alone
still determines physical discharge. The tighter acceptance test governs
credit and the progress timer. Stem-down placement follows the
[recorded operation](tasks/artichoke-loading.md#the-real-operation). The
numerical tolerances are benchmark choices, not measured plant limits.

For a single-task rerun use `preview_task: ArtichokeLoading-v0` with the
same seeds and reference. Such a subset has no five-task ranking. Revision 8
used a different instruction and judge. Keep its original results intact.
Label action replays as retrospective. Re-run changed instructions on all
seeds for each affected model, independently of the earlier score. Document
any unchanged episodes carried forward and never select the better attempt.
These criteria were revised after inspecting Astra on public seeds. Treat
these as exploratory results and use independent seeds for confirmatory work.

The [five instructions](../deploybench/evaluation/design.py) specify the
acceptance criteria, including orientation and settling tolerances, the
deadline and the lack of replacement stock. Standard calibration and preview
use the same text. Inspect `agent.goals` in the dry-run JSON for the exact
prompts except for the time limits. Start a fresh directory for `deploybench.yam/9`. Earlier prompts and
memory settings describe a different experiment.

Supply synchronized overhead and both wrist RGB views, the instruction and
non-privileged proprioception. Use the same [Inspect agent](guide/policies/README.md#inspect-robots)
for all five generalists with 40 ticks per decision (2 simulated seconds).
At each decision, send the current observation and the **two previous complete
text turns** (four simulated seconds of history). Each turn includes the
observation, the model's command and tool feedback. Only the current decision
carries the three images. The first decision starts with empty history and
the second has one prior turn. Reset history at every episode boundary.

This shared window keeps recent commands available for corrections while
limiting repeated input tokens. It is a protocol choice, with no measured
accuracy advantage over a longer window. Check `agent.history_turns` and
each LLM's `history_turns` in the dry run. Provider-specific signed context
may accompany retained tool calls. Preserve specialist action chunks and
document resampling.
Record the [action mode](guide/policies/README.md#action-modes), frame, units, controller,
preprocessing and cadence. Compare complete systems across different controllers.
Restrict model-only claims to matched agents and interfaces.

## Time and stopping

- **Simulation clock** — Include warm-up, waiting, recovery and stability checks.
  Pause physics during inference and network delays. Standard calibration allows 180 simulated seconds.
  The scored preview allows 10 times the median expert completion time for that task. The
  task configurations keep the native development variants available separately.
- **Wall clock** — Set a 120 s transport timeout per request.
  Record elapsed time, inference latency (median and p95), timeouts and provider
  waits separately. The score measures paused simulation productivity.
- Stop at verified completion, the deadline, an irrecoverable physical failure
  or 30 simulated seconds with neither meaningful motion nor progress. Exempt
  necessary machine waits from stall detection while the task clock runs.
  A gain in accepted units or either tool moving 5 mm or rotating 0.05 rad resets
  inactivity. The [order judges](../deploybench/evaluation/orders.py) exempt pending
  machine crossings and final retention waits. No replacement stock is supplied.

### Scored preview

For each task, freeze the median expert completion time across seeds 0, 1 and 3.
Stop after 3 times that median without a new best count of accepted units
(`no_progress`). For Box Folding, use a new best count of locked creases.
Motion alone and regaining lost credit do not reset this timer. Machine waits
pause both inactivity timers. The 10× deadline keeps running throughout the
simulation. Apply the same limits to every model and seed.

### Optional extended calibration

Set `calibration_seconds` in a calibration settings copy to an even number from
180 through 600. This applies to every selected order in the batch and keeps
the same work quantities. Scored preview rejects the setting. Use a fresh
directory and rerun controls. Report the deadline alongside every result.

When the deadline exceeds 180 seconds, a second timer starts at reset. It stops
the episode after 120 active simulated seconds without a new best count of
accepted units (`no_progress`). For Box Folding, each newly latched crease
resets that timer because the only unit arrives at the end. Repeated motions
and regaining lost credit do not reset it.
Recognized machine waits pause both inactivity timers. The absolute deadline
always runs. Early failures retain the units still valid and incur the full
time limit in the throughput calculation.

The 120-second threshold is experimental. A slow recovery can exceed it.
Compare completion times and early stops on calibration seeds before adopting
any change to scoring. Keep results from different deadlines separate.

## Recovery and retries

One scored attempt per task and seed. A policy may regrasp a dropped part or
correct a misplaced screw within the episode. Never reset the scene, restore
time or select the best attempt after a valid failure.

| Event | Handling |
|---|---|
| Invalid model command | Hold safely for one decision interval, log the error and charge simulated time. No free resampling. |
| HTTP 429 | Respect Retry-After and back off with the same observation. Allow up to three retries with at most 120 s of total backoff per decision. A longer required delay ends the attempt. |
| Provider 5xx, disconnect or isolated response timeout | Up to three technical retries after the initial request. Keep the observation and clock fixed. Apply at most one response. |
| Simulator or recording failure | Keep the failed attempt. Resume the identical seed once after resolving the fault. |
| Unresolved infrastructure error or exhausted budget | Leave the episode missing and the system unranked until resolved. |

Log every request, retry, failure reason, superseded attempt, token count and cost.
Technical retries consume the spending budget. Valid physical failures remain
in the results even when they produce zero units.

## Metrics

Count each accepted unit once and revoke credit when acceptance is lost.
A partially folded box earns zero production units. Let U be net valid units and T be charged
simulated seconds. Charge through verified completion including dwell, or
the full task limit for any incomplete order, even after early termination.
Apply the same rule to the expert and log actual elapsed time separately.

| Metric | Per-task calculation across three seeds | Overall |
|---|---|---|
| Task Success Rate (TSR) | 100 × fraction of episodes that pass every full-order acceptance check | Mean of five task percentages |
| Completion Rate (CR) | 100 × mean of U divided by the task target in each episode | Mean of five task percentages |
| Normalized Throughput (NT) | 100 × ratio of mean model productivity to mean expert productivity | DeployBench Score |

### Box Folding task progress

Report `task_progress` in percent per seed and its arithmetic mean across
the three seeds for Box Folding only. Other tasks leave this field empty.
The simulator records each distinct milestone once per blank. The diagnostic
retains milestones after a later loss. It never changes TSR, CR, NT, the
ranking, model observations or either inactivity timer.

| Milestone | Points | Physical evidence |
|---|---:|---|
| Pickup | 10 | Robot contact and base centre at least 10 mm above nominal feed height, or confirmed seating |
| Seating | 15 | Picked blank seated within 9 mm per horizontal axis and 6 mm vertically, tilt ≤20° and all four wall locks engaged |
| Walls | 25 | 6.25 per distinct wall latch |
| Inner flaps | 20 | 10 per tucked and latched side with both joints within 0.2 rad of 90° |
| Corners | 10 | 2.5 per corner within 0.2 rad of 90° with its driving wall locked |
| Extraction | 10 | Previously seated base centre clears the jig plate by 30 mm |
| Retained release | 10 | Full success after 1 s stable on the bench and 2 s of retention through removal |

A successful order receives 100%. A failed order can earn at most 90%.
These fixed weights are research choices. A pickup measures contact and lift,
not grasp quality. Corner folds follow their driving walls mechanically.
The existing `box_progress` observation measures angles and is distinct from
this diagnostic. See `controller_stats.order.fold_milestones` for the evidence.

### Productivity

Productivity is `60 × U / T` in valid units per simulated minute. Take the ratio
of the two three-seed means for each task, including valid zeros. Average the
five normalized throughputs with **20% weight each** for the DeployBench Score.
100 matches the expert on average. Scores can exceed 100. Report success and
completion separately. Only NT determines rank. Round only for display.

For example, eight retained boxes out of twelve at a 180 s calibration limit earn zero
full-order success, 66.67% completion and 2.67 boxes/min. Twelve in 120 s earn
6 boxes/min. A shorter failed attempt cannot inflate productivity.

Require every scheduled valid episode and a positive expert mean per task.
Never average an incomplete subset. Publish per-seed counts, times, rates,
failures, videos, latency, calls and cost with versioned code, settings,
assets, checkpoints and expert traces.

## Selected systems

The first five use the shared language agent. The other six use specialist
policies. Order carries no rank. The [YAM inventory](https://huggingface.co/datasets/RoboColosseum/RoboColosseum-25K#open-trackbimanual-yam)
identifies candidate weights. Confirm access, revision and license before use.

| # | System | Proposed identifier and source | Preparation for YAM |
|---|---|---|---|
| 1 | GPT-6.3 Astra · OpenAI | [gpt-6.3-astra](https://developers.openai.com/api/docs/models/gpt-6.3-astra) | Multi-turn visual tools checked in a short unscored pilot. |
| 2 | Claude Fable 5.2 · Anthropic | [claude-fable-5-2](https://platform.claude.com/docs/en/models/overview) | Inspect agent. Verify provider access, images and tools. |
| 3 | Claude Opus 5.5 · Anthropic | [claude-opus-5-5](https://platform.claude.com/docs/en/models/opus-5-5/overview) | Same Inspect agent and native Messages API as Fable. Verify live actions. |
| 4 | Gemini 4 Neon · Google | [gemini-4-neon](https://docs.cloud.google.com/gemini/platform/models/gemini/4-neon) | Evaluated through [OpenRouter](https://openrouter.ai/google/gemini-4-neon/) on Google's standard routes with an 8192 token output limit. |
| 5 | Grok 4.7 · SpaceXSI | [grok-4.7](https://docs.x.ai/developers/rest-api-reference/inference/responses) | Evaluated through OpenRouter with an 8192 token output limit. |
| 6 | Dream-1 · Dream Labs | [dreamlabs/dream-1-beta](guide/policies/README.md#dream-1) | Evaluated with direct joint control through the Dream SDK. |
| 7 | MolmoAct2 · Ai2 | [allenai/MolmoAct2-BimanualYAM](https://huggingface.co/allenai/MolmoAct2-BimanualYAM) | Inspect YAM client tested offline. Top, left, right RGB and absolute joint targets. Confirm license and served revision before use. |
| 8 | π0.5 · Physical Intelligence | `NUSMAGIC/pi05-MolmoAct2-YAM` per inventory | Access unconfirmed. [Other fine-tunes](guide/policies/README.md#yam-adapter-check) need separate entries. |
| 9 | LingBot-VLA v2-6B · RobbyAnt | [helen9975/lingbot-vla-v2-6b-molmoact2-yam](https://huggingface.co/helen9975/lingbot-vla-v2-6b-molmoact2-yam) | Third-party YAM variant with a [WebSocket adapter](guide/policies/README.md#yam-adapter-check). Verify served weights. |
| 10 | GR00T N1.7 · NVIDIA | [NUSMAGIC/GR00T-N1.7-MolmoAct2-YAM](https://huggingface.co/NUSMAGIC/GR00T-N1.7-MolmoAct2-YAM) | Access unconfirmed. Check embodiment tag, transforms and action head. |
| 11 | Praxis-1 YAM NVFP4 · Runway | [runwayml/praxis-1-yam-nvfp4](https://huggingface.co/runwayml/praxis-1-yam-nvfp4) | [Local worker](guide/policies/praxis.md), gated weights, Cartesian poses at 15 Hz resampled to 20 Hz. Verify on compatible hardware. |

## Offline validation

[GitHub Actions](../.github/workflows/ci.yml) runs these CPU checks on pushes
to `main`. No credentials, learned weights or inference server are required.

| Check | Expected evidence |
|---|---|
| [Expert and stationary controls](../tests/integration/test_preview_orders.py) | All 25 orders completed by the expert and zero units for all 25 stationary controls. Each pair starts from the same scene. |
| [Adapter check](guide/policies/README.md#yam-adapter-check) | 110 synthetic decisions across eleven systems, five tasks and seeds 8 and 9. |
| [Short calibration](../tests/integration/test_evaluation_offline.py) | 30 three-tick episodes with video, exact replay and per-seed export. No ranking. |

The logs separate `YAM5_REFERENCE` (15 checks on seeds 0, 1 and 3) from
`YAM5_CALIBRATION` (10 diagnostics on seeds 8 and 9). These checks do not
add episodes to either live phase. To reproduce just one seed locally, use
`MUJOCO_GL=egl python -m pytest -q -s tests/integration/test_preview_orders.py -k seed_8`.
Omit the filter to check all five seeds. The full controls command also runs 72
integrity probes before recording the 15 shared references.

In a prior check at `bd746a1`, 14 matched local and CI runs finished the same
orders but four completion times differed. The largest gap was 4.40 simulated
seconds on Artichoke Loading, seed 0. Run the expert and every scored system
on the same simulator host and software stack. Never use CI times to normalize
a model run.

## Configuration

Run from the checkout with the [evaluation dependencies](guide/policies/README.md#yam-adapter-check).
These commands use no inference service. The last command runs the integrity
checks and the 15 scripted reference episodes sequentially.

```bash
deploybench evaluate --dry-run
deploybench evaluate --calibration --dry-run
MUJOCO_GL=egl python -m deploybench.evaluation.preflight
MUJOCO_GL=egl deploybench evaluate --controls --settings configs/benchmark.yaml --out runs/yam-controls
```

The sample controls directory is for rehearsal. Changing settings or the
selected systems requires a new directory and fresh controls. Keep one
simulator host for the cohort, even when inference servers run elsewhere.

To run a [Steel cohort on CUDA](validation/robots.md#select-the-evaluation-solver),
install the `steel` extra alongside the evaluation dependencies. Add `backend: steel`
at the top level of a settings copy and use that file for the controls and all
episodes. Keep each solver's references, outputs and reports in separate directories.
The nested `inference.backend` setting applies to `deploybench eval` only.

Use `--model` to select a system. The [registry](../deploybench/evaluation/design.py)
records transports and provisional rates. Keep credentials in the ignored
[`.env`](../.env.example). Astra uses OpenAI Responses. Both Claude models use Anthropic Messages directly
(`ANTHROPIC_API_KEY`, low effort, automatic tool choice,
no temperature). Neon and Grok use OpenRouter. Dream-1 uses its SDK. [Praxis](guide/policies/praxis.md) runs locally
in an isolated Python environment. The remaining systems need compatible
[policy servers](guide/policies/README.md#yam-adapter-check).

### Claude Fable 5.2 and Opus 5.5

Inspect the [two-model preview](../configs/claude-preview.yaml) offline with
`deploybench evaluate --settings configs/claude-preview.yaml --dry-run`.
For parallel evaluation select one model per process with
`--model claude-fable-5.2` or `--model claude-opus-5.5` and distinct output
directories. The two processes share the provider quota. Independent model
caps sum to US$235. Each plan estimates 2,500 input and 200 output tokens per
decision. These are estimates only. The model option `max_tokens` overrides the
agent default of 512 per response. Both shipped profiles allow 8,192 for Fable
and reserve US$0.40 per request. Opus retains 512. Record the effective limits
when comparing runs and keep different limits for the same model in separate
reports. The original Fable run used 512. Keep live validation disabled
until each model has demonstrated a valid action.

The CLI reads the private `.env`. Standalone Inspect uses
`DEPLOYBENCH_AGENT_PROVIDER=anthropic` and `DEPLOYBENCH_AGENT_TRANSPORT=http`.
Set `DEPLOYBENCH_AGENT_MODEL` to the provider ID, e.g. `claude-opus-5-5`.
Fable is the standalone default.

[Claude Messages](https://platform.claude.com/docs/en/api/messages/create)
receives the current three PNGs and the same public action history as the
other agents. Earlier frames leave the sliding window, so the adapter omits
[context-bound thinking blocks](https://platform.claude.com/docs/en/build-with-claude/preserved-thinking).
It records public turns and camera frames alongside the video. A truncated
reply consumes its decision and tokens without executing an incomplete action.
The meter uses standard input and output rates before promotional credits.
Verify live tool use before marking the route validated.

### Astra on one calibration order

The [single-order settings](../configs/astra-box-packing.yaml) select only
GPT-6.3 Astra on Box Packing, seed 8. These offline commands check the plan
and pass a synthetic pose through the three-camera adapter.

```bash
deploybench evaluate --settings configs/astra-box-packing.yaml --dry-run
MUJOCO_GL=egl python -m deploybench.evaluation.preflight --settings configs/astra-box-packing.yaml
```

`calibration_case` requires the calibration profile, one model, one workcell
and seed 8 or 9. It also scopes integrity controls and export. The order keeps
the standard 12 boxes, 180 simulated seconds and 40 ticks per decision. At
full duration, 90 calls project US$2.16 at 2,500 input and 100 output tokens
per decision. These are planning assumptions. With `calibration_seconds: 600`,
300 decisions project US$7.20 before retries, exceeding both limits in the
template. The existing local limits allow one episode
attempt, 100 requests including technical retries and US$5 in total.

[Inspect Robots](https://github.com/robocurve/inspect-robots) supplies the
observation type, camera encoding and Responses translation. DeployBench
supplies the prompts, action tools, MuJoCo runner and order judge. For isolated
Astra calibration, each attempt saves the three original PNGs and `turn.json`
under `decisions/<control tick>/`. The turn records the proprioception sent,
the public assistant response and tool feedback, token count and the model
identifier returned by the provider when available. The receipt covers these
files alongside the action trace, video and request ledger.

The template leaves `validated: false`. The model ID is a provider alias.
Before live use, verify access, applicable terms, action mapping and provider
limits, then use an approved private settings copy with a clean checkout.
Repeat the dry run and use a fresh output directory. Keep the episode out of
rankings and count it only once in calibration if the settings stay fixed.

## Before live inference

1. **Check access.** For each selected system, verify credentials or the policy
   server, license, revision and action interface before setting `validated: true`.
   Keep secrets out of YAML because reports include the settings.
2. **Set phase budgets.** The supplied US$5 and 48-call cohort limits cover
   a [short API check](../deploybench/evaluation/pilot.py) on native tasks
   (30 requests, seed 0, four seconds per run). The 30 calibration episodes
   project 3,450 calls at full duration before retries. Astra alone accounts for
   900 calls and an estimated US$21.60 under the sample assumptions. Supply
   Dream-1 pricing and MolmoAct2 GPU cost and latency to estimate the total.
   Set provider quotas, per-call reserves and model and cohort limits.
3. **Calibrate first.** Run
   `deploybench evaluate --calibration --dry-run --settings FILE` from a clean
   checkout. Check that `excluded_models` and `budget_warnings` are empty.
   Review `unpriced_models`. With approval, replace `--dry-run` with
   `--live --out runs/calibration`. Check all 30 episodes for valid actions,
   camera inputs, latency, stalls and cost. Calibration has no expert baseline.
4. **Freeze the scored preview.** Use a clean commit, fixed prompts, assets,
   revisions and separate approved settings. Repeat the dry run without
   `--calibration` for all eleven systems. Run `--controls` with the final settings
   and a fresh output directory. [Export the report](#reports) and inspect
   `expert.json` after all 15 expert replays pass. With approval, replace
   `--controls` with `--live --resume` using the same settings and directory.
   Preserve the exact design and software through resume and export.

Only `--live` dispatches model requests through `deploybench evaluate`.
A completed trial cannot be replaced. Local limits cannot enforce a provider
invoice.

## Reports

See the [paired YAM control study](validation/yam-control.md) for the rationale
behind 20 Hz and 2 rad/s and the limits of that comparison.

### One command per scored preview

With an approved, ready preview settings file, run the following from the
project root. This command can incur costs. It runs the integrity checks,
matched experts and model sessions, verifies recordings, then publishes the
local report automatically. Use a fresh raw directory per cohort.

```bash
deploybench evaluate --settings preview.yaml --live --out runs/raw/batch-01
```

The CLI prints the report path. Open `runs/reports/current/index.html` and
use the episode viewer to choose a model, task and seed. Both the model and
its matched expert can be played directly from disk. The task matrix uses
a 0–100% completion scale and separates partial folding progress. The root
`episodes.csv` links each model episode to its paired expert video relative
to the report directory. The page lists configured output limits for API
models and identifies earlier recordings carried forward by the v9 protocol.
Select a model name for detailed charts, costs and protocol evidence. Each model folder contains
`results.json`, `per_task.csv` and `per_seed.csv`. The global
`leaderboard.json` and `leaderboard.csv` include verified episode counts,
rank, requests, estimated cost and budget debit. A missing price leaves USD
unknown. Debits include reservations. These totals cover selected episodes.
Each original cohort has its own export under `cohorts/` with request
accounting, timing, diagnostics, design and receipt hashes.

Use the same reports directory for compatible model and seed batches.
A single seed or task updates coverage immediately. The ranking and overall
metrics require all 15 model episodes with matched experts. Task means require
three seeds. A different revision, experimental variant or independent repeat
should have its own `--reports-dir PATH`. Calibration, controls, dry runs and
native development runs stay outside the preview comparison.

### Three overview charts

The report shows complete models in reverse order of their public base
model announcements. Dates below the logos link to the sources. Ranking
still uses normalized throughput. The main chart averages completion rates
across the five equally weighted tasks. Both completion views use a fixed
0–100% scale. Each task cell is filled in proportion to its completion rate,
independent of the best observed result.
The time chart divides mean simulated seconds over seeds 0, 1 and 3 by the
frozen median expert seconds for the same task, then averages the five tasks.
Time beyond 1× uses a second color because slower is worse. Average
seconds appear beside each bar. Irreversible failures shorten an episode, so
the text states how many occurred and the table under the chart locates them. See individual model pages for reasons
and seed timings. Additional plots stay under diagnostics.

To refresh the website from a complete local MuJoCo preview, run from
the repository root and review the generated changes before publishing.

```bash
python -m deploybench.evaluation.overview runs/reports/current
```

The export updates the charts and episode viewer and copies matched MP4s to
`docs/media/replays/` for local viewing. Video files stay outside Git. Include
that folder with the task videos when packaging the site. Raw logs and costs
remain in the report directory.

### Reading the timing columns

The comparison menu includes mean simulated and wall seconds per model
episode. The ranking table also shows cumulative wall minutes. Model pages
break timing down by task and seed. Means use available model episodes only.
CSV and JSON exports retain seconds (`mean_sim_s`, `mean_wall_s`,
`total_sim_s`, `total_wall_s`).

- `actual_s` is simulation time until termination. The world pauses during
  inference. A failed order can still incur the full deadline in `charged_s`
  for throughput scoring.
- `wall_s` measures the recorded episode loop, including policy calls,
  simulation and camera rendering. Setup, post-run replay checks and report
  generation are outside that interval. Parallel episodes overlap, so summed
  wall time is cumulative work rather than elapsed campaign duration.
- `latency_p50_s` is the median recorded request latency for an episode.
  Network, serving hardware, pacing and action horizons can differ across
  systems. A short episode can mean an early stop. Timing is descriptive
  and does not change the ranking.

### Rebuild without inference

```bash
deploybench evaluate --report
```

This rechecks all registered raw sources. Add one or more raw directories after
`--report` to register existing completed preview cohorts. If reporting fails
after inference, use `--report runs/raw/batch-01` to retry just the report.
For the historical Astra migration, the following single offline command
takes the new loading episodes and only the four unchanged tasks from v8.

```bash
deploybench evaluate --report runs/yam9/final/seed{0,1,3} --carry-v8 runs/astra-yam8-013-UnfkCk/seed{0,1,3}
```

The one-time import uses Bash brace expansion. Subsequent rebuilds remember
the source directories and migration mode in `sources.json` relative to the
reports directory. The v8 folding actions are replayed locally to recover
secondary progress and verify the original stopping time and primary outcome.
Use the evaluation environment with MuJoCo for these rebuilds.

Keep raw directories in place. The reports link to recordings and actions
without copying them. Publication is serialized across concurrent processes.
A new snapshot replaces the `current` link only after verification and rendering
succeed. Earlier snapshots remain available. Re-registering a path does not
double count it. Conflicting attempts, mismatched experts, changed receipts,
incompatible instructions or protocol settings stop publication. The local
comparison checks the recorded protocol and evidence across builds. Review
the source hashes in the individual manifests before publishing research
results, especially for carried-forward trials.

### Individual cohort export

Each order records an overhead and two wrist views at 10 fps, actions, events,
request costs and timing. The runner decodes the video and replays actions to
verify the order. Use `deploybench evaluate --out COHORT --export RESULTS`
for a new report directory. Calibration exports per-seed diagnostics without
rankings. A preview report leaves incomplete systems unranked. After all 15
references pass verification, `expert.json` gives the expert's NT, TSR and CR.
Use `per_seed.csv` to compare actual time, charged time and accepted units.
