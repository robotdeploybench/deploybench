# YAM command frequency and speed · paired study v1

DeployBench (Factory) · YAM-5 preview v9 · MuJoCo · 16 December 2026

**Keep 20 Hz and 2 rad/s for the current comparison.** A 50 ms control
period spans exactly ten 5 ms physics steps. The controller can change each
joint target by at most 0.10 rad per period. These settings preserve the
existing expert reference and paired episodes. The speed cap is a conservative
[benchmark choice](../../deploybench/embodiments/catalog.py), borrowed from
the Franka configuration. It is not a measured YAM hardware rating.

## Design

We paired π0.5 and LingBot-VLA v2 6B on Box Packing and Box Folding using
seeds 0, 1 and 3. We selected these policies after observing partial folding
progress and different command limiting rates. The [pinned Open Track
checkpoints](../guide/yam-open.md) use revisions
`ffa15ff8fafc77e03d462eb9f6fcb5196437a54c` and
`70dfa1bb2bd4f55017c8532fd271f097dfa14e4a`, respectively.

Each condition has 12 policy episodes. The baseline reuses 12 original
episodes. Three new conditions add 36 episodes, each with the same initial
scene as its baseline. All 24 expert references completed their orders.
The three new batches each passed 27 integrity probes.
The remote job ran for **41 min 28 s** on Hormoz (RTX A6000), from
04:49:48 to 05:31:16 UTC on 16 December 2026. This includes the checks,
repeated experts, 36 new policy episodes, recording, verification and
summary generation. It excludes the 12 reused policy episodes. The
`seconds` column in the evidence file measures simulated duration. The scripted expert
stayed at 20 Hz and 2 rad/s. Only the policy command schedule and limit varied.
The official leaderboard includes the baseline once and excludes all variants.

- Every inference predicts 30 absolute targets over one simulated second.
  Inference pauses simulation. Cameras, prompts, model resets and the
  [order criteria](../experiment.md#work-orders) stay fixed.
- At 20 Hz the [adapter](../../deploybench/embodiments/yam.py) interpolates
  targets at native indices 1.5, 3, 4.5, …, 30 (one-based).
- At 30 Hz all native targets are retained. In each 100 ms block they begin
  at physics steps 0, 7 and 13. Intervals are 35, 30 and 35 ms with at most
  1.67 ms timestamp error. The 20 Hz trace stores two 14-element targets in
  even frames and one followed by zero padding in odd frames, starting at 0.
- Apply position bounds first, then limit each joint relative to its previous
  commanded target by speed divided by nominal Hz. The step limits for 2 and
  4 rad/s are 0.10 and 0.20 rad at 20 Hz, or 0.0667 and 0.1333 rad at 30 Hz.
  Actual shaft speed was not measured. Grippers use the same conversion throughout.
- Judging remains at 20 Hz. No-progress windows are 138.9 s for packing and
  97.65 s for folding (3× expert median). Deadlines are 463 s and 325.5 s
  (10×). An irreversible state can end a run earlier.

## Results

Means of three seeds, in percent. Packing measures credited boxes out of 12.
Folding progress is a secondary milestone measure. No policy finished an
order or earned a folded unit. Limited commands count a change to any arm
joint after either range or step limiting, divided by commands per episode,
then averaged over seeds. This diagnostic does not isolate speed saturation.

| Model | Hz | rad/s | Packing completion | Folding progress | Limited, packing | Limited, folding |
|---|---:|---:|---:|---:|---:|---:|
| π0.5 | 20 | 2 | 0 | 10 | 25.37 | 32.90 |
| π0.5 | 30 | 2 | 0 | 10 | 25.28 | 35.40 |
| π0.5 | 20 | 4 | 0 | 10 | 23.59 | 27.48 |
| π0.5 | 30 | 4 | 0 | 10 | 23.30 | 27.22 |
| LingBot | 20 | 2 | 0 | 10 | 4.00 | 8.75 |
| LingBot | 30 | 2 | 0 | 6.67 | 7.30 | 15.62 |
| LingBot | 20 | 4 | 0 | 10 | 0.66 | 2.81 |
| LingBot | 30 | 4 | 2.78 | 6.67 | 1.00 | 1.73 |

LingBot packed one box at 81.85 s on seed 3 at 30 Hz and 4 rad/s
(run `54389bddb121`). This gives 1/12 in that episode and 1/36 across
the three seeds. The remaining 47 policy episodes earned zero units.
There were 38 no-progress stops and 10 irreversible stops.

Raising the command limit reduced clipping in all eight matched model,
task and frequency comparisons. That reduction did not translate into
consistent improvements in task outcomes. A single credited box in the
combined condition cannot establish which factor helped. The small selected
sample, floor effects, and uneven 30 Hz command spacing preclude claims of
equivalence, optimality or generalization to the other tasks and policies.

## Audit

The [48 policy rows](../evidence/yam-control.csv) include run identifiers,
scene and video SHA-256 digests, raw counts and stop reasons. The [offline
extractor](yam_control.py) checks the raw files against their receipts,
replay status, expert success, matching scenes and expected command counts.
From the repository root with Python 3.11+ and the archived data, run

```bash
python docs/validation/yam_control.py runs/yam5-013-zRp3C2er/cohort \
  runs/ablations/yam-frequency-speed-013-cq4Si8 > /tmp/yam-control.csv
diff -u docs/evidence/yam-control.csv /tmp/yam-control.csv
```

For the exact historical execution, retain the experiment archive with its
frozen evaluator, scheduler, per-condition designs and worker locks alongside
the phase 5 reference archive. The extractor does not start model inference.
