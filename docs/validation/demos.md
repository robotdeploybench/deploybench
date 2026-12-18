# Demonstrations and visual checks

The [gallery](../index.html) shows scripted controllers with privileged
state on development seeds. Video playback requires separate media. The
overview combines independent replays and shows ALOHA using the [folding
jig](../tasks/box-folding.md#tool-assisted-setup-level-jig). The reference
clip uses the bare bench. The recordings predate the [current mounts](robots.md#current-mounts).

## Individual recordings

The five MuJoCo recordings start at reset on seed 0, with 5 ms physics
steps. Each link opens the corresponding archived contact measurements.
Times are simulated. The machine pauses while the controller plans.

| Task | Observation | Views |
|---|---|---|
| [Peeler](../evidence/artichoke-loading/mujoco-0/stats.json) | 10 upright and discharged | [Preview](../site/artichoke-loading.webp) · [Comparison](../img/artichoke-loading.webp) |
| [Mailer](../evidence/box-folding/mujoco-0/stats.json) | Open box folded at 32.65 s | [Preview](../site/box-folding.webp) · [Comparison](../img/box-folding.webp) |
| [Carton](../evidence/box-packing/mujoco-0/stats.json) | 48 boxes retained through 139.30 s without rework | [Preview](../site/box-packing.webp) · [Comparison](../img/box-packing.webp) |
| [Line](../evidence/camshaft-tending/mujoco-0/stats.json) | 5/5 scored pockets loaded after three warm-up misses | [Preview](../site/camshaft-tending.webp) · [Comparison](../img/camshaft-tending.webp) |
| [Sorting](../evidence/screw-sorting/mujoco-0/stats.json) | 15 correct at 103.25 s in a 180 s session | [Preview](../site/screw-sorting.webp) · [Comparison](../img/screw-sorting.webp) |

The archive also covers [sorting on seed 101](../evidence/screw-sorting/mujoco-101/stats.json)
and [two folds with the jig in 55 s](../evidence/folding-jig/mujoco-0/stats.json).
[Alternate mounts](robots.md#two-additional-mounts) have separate cycle checks.

## Rotary peeler verification

The [six L2 runs](../evidence/artichoke-loading/) each loaded ten distinct
heads in 55 opportunities over 120 s. All 60 were upright at judgement
and discharge. The simulated plate moves continuously at 2.20 s per hole.
The plant reference indexes intermittently at 1.10 s per hole.

The [53 mm seat](../img/artichoke-seat.webp) held a median 59.1% of head
length below the rim at judgement (37.7–84.8%). Maximum tilt reached 24.79°
at judgement and 26.07° at discharge. The judge records orientation separately
from release. Peak frame overlap reached 1.1974 mm and peak single-contact
forces ranged from 72.05 to 179.53 N across the six runs.

## What the audits cover

All 12 archived MuJoCo sessions and eight Steel sessions reproduced their
events and arrays from saved actions on the original installation. This
includes failed episodes. Check the [manifest and logs](../evidence/) for each
controller and source revision. Only compact evidence ships here.

Body-pair counts include intentional grasps. The peeler reached a signed
joint margin near −0.53% of joint travel. A gripper housing touched the lid
in the jig example. See [contact review](robots.md#review-a-saved-cycle),
[negative controls](robots.md#negative-controls-and-thin-surfaces) and
[friction sensitivity](robots.md#development-sensitivity-checks) before
interpreting counts. The forces have no hardware calibration.

## Steel development checks

MuJoCo is the reference backend. These archived Steel runs logged body pairs without force or
penetration estimates. These seed 0 checks use the archived controller
versions and the same budgets as the MuJoCo recordings.

| Steel record | Observed result | Contact or interpretation |
|---|---|---|
| [Peeler](../evidence/artichoke-loading/steel-0/stats.json) | 9 of 10 loaded and discharged, 3 upright at judgement | The reactive controller recovered from two jams. The frame contacted arm links and the right wrist camera. The MuJoCo batch planner uses lookahead, which makes this an unmatched controller comparison. |
| [Bare mailer](../evidence/box-folding/steel-0/stats.json) | 0 folds, 3 locks at 36 s | The left wrist mount brushed the bench for 42 steps. The holder lost its grip and the second pinch missed. |
| [Mailer with jig](../evidence/folding-jig/steel-0/stats.json) | 0 folds, 2 locks at 55 s | Contact between the left gripper base and bench occurred on 94 substeps. Both gripper housings also touched the blank. |
| [Carton](../evidence/box-packing/steel-0/stats.json) | 48 retained at 139.90 s | 50 placement events and two withdrawn credits. Only fingers or pads appear in the contact log. |
| [Camshaft](../evidence/camshaft-tending/steel-0/stats.json) | 4 of 5 scored pockets loaded, one scored spill | The right wrist camera contacted two shafts after stalled lifts. |
| [Fasteners](../evidence/screw-sorting/steel-0/stats.json) | 7 correct, 8 left over at 180 s | Screws drifted during descent. The left wrist camera contacted the carton over 954 substeps. |

The [revised withdrawal](../evidence/camshaft-tending/steel-0-v2.2/stats.json)
and [revised screw descent](../evidence/screw-sorting/steel-0-v0.5/stats.json)
removed wrist-camera contact but left the counts at 4/5 and 7/15. These
reruns share the original seed. An exploratory folding variant earned credit
with up to 5.85 mm geometric overlap on a 2.5 mm board. It was rejected and
excluded from replay totals.

## Reproduce

Use the archived fingerprints only to check historical evidence. To record
new actions, follow the [cycle audit](robots.md#inspect-a-development-cycle)
and use installed fingerprints. Rebuilding the original runs requires the
source revisions in their manifests.

```bash
deploybench verify --archive-fingerprints docs/evidence/fingerprints.json docs/evidence/box-packing/mujoco-0
python -m deploybench.evaluation.review_contacts --archive-fingerprints docs/evidence/fingerprints.json docs/evidence/*/*-0
python -m pytest -q tests/unit/test_development_archive.py
```

## Compare industrial scenes across a reset

```bash
MUJOCO_GL=egl python -m deploybench.analysis.visual_qa --out runs/visual-qa --seed 0
```

Open `sheet.png` and inspect the reset columns. The left image in each
pair can show parked parts before reset. The workspace camera uses 0°
azimuth, −66° elevation and a 1.28 m distance. The blue corners frame
the middle 480 × 360 pixels. The overhead camera varies by task.

Compare `exposure.json` across revisions with matched seeds and renderer.
On seed 0, red-channel saturation in the central crop fell from 53.90%
to 4.69% for folding and 29.80% to 1.31% for packing. These [visual
comparisons](../img/asset-look-comparison.webp) cannot measure occlusion
during manipulation. The reset check takes no actions.

### Appearance conditions

Use `Appearance` on BoxPacking, CamshaftTending, ScrewSorting or BoxFolding. Omit it for the original view. The styles are `original`, `modern`, `heavy`, `clean`, `workshop` and `dark`. Lighting is `neutral`, `warm` or `cool`. The appearance seed controls small finish variations independently of the task seed.

```python
from contextlib import closing
from dataclasses import asdict
import deploybench
from deploybench.appearance import Appearance

look = Appearance("modern", "cool", seed=7, jitter_cameras=True, tint_objects=True)
with closing(
    deploybench.make("BoxPacking-v0", robot="ur5e_pair_robotiq2f85", allow_development=True, appearance=look)
) as env:
    obs, info = env.reset(seed=0)
    rgb = env.render(camera="top")
    print(asdict(look), rgb.shape)
```

World cameras can move up to 8 mm per axis. Wrist and free cameras stay
fixed. Save the appearance settings, simulator, robot and task seed with
each image. Recreate the environment to change settings. The [appearance
tests](../../tests/integration/test_appearance.py) compare states and events
under fixed actions. Image-based policies may react to visual changes.
