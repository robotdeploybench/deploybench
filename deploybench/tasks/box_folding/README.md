# BoxFolding-v0

**Bimanual folding of a die-cut mailer.** ALOHA and YAM both support the bare bench and the [folding jig](#tool-assisted-setup-level-jig). ALOHA is the default robot.
The FEFCO 0427 task is in development. The ALOHA expert erected an open box on all ten development seeds. Box dimensions are estimates and protocol results are pending.

The [YAM-5 order](../../evaluation/PROTOCOL.md#work-orders) uses YAM with the jig and one
blank. The robot must seat the box, extract it, release it on the bench and
pass the retention check. A partial fold earns zero units. All YAM-5 systems also receive a separate
[task progress percentage](../../evaluation/PROTOCOL.md#box-folding-task-progress) for
verified milestones. This diagnostic has no effect on ranking or termination.

Watch the expert: `python -m deploybench.sim.watch --task BoxFolding-v0`. Do not set `MUJOCO_GL=glfw`: the camera insets
then render so slowly that the window runs about 5 times slower than real time (measured on one laptop).

## YAM bare bench

```bash
python -m deploybench.sim.watch --task BoxFolding-v0 --robot i2rt_yam_bimanual
```

The narrower YAM pads can lose the suspended blank. After the first side locks, the
scripted expert rests the blank on the bench so the other gripper can take the front
wall before the second fold. The ALOHA sequence below uses a suspended handover.
Adding the YAM mount to the scene JSON changed the unreleased task fingerprint.

In 180 s MuJoCo diagnostics the YAM expert retained three boxes on each of seeds
0, 1 and 2. These seeds informed development. On seed 0, `idle`, `random`, `thrash`
and `collide` produced no fold credits. These checks are separate from protocol results.

## Source and licence

The operation comes from one video, `datasets/aloha_box_folding/reference.mp4` (960x540, 24 fps, 48.4 s; git-ignored).
Its provenance and licence are not known to this repository. What is stored here is numbers and prose measured from it
(`STUDY.md` next to it, also not committed: a 0.5 s time grid, a pinhole fit to the frame and the arm bases); no frame,
crop or texture derived from its pixels is stored and no text, logo or person is reproduced. The robot model is
MuJoCo Menagerie's `aloha/` (Trossen Robotics, BSD-3-Clause) at the pinned commit, fetched as data and never committed;
the T-slot frame of the same folder is added to the scene by reference, as visual geometry.
Evidence level of every number: `python -m deploybench.tasks.box_folding.params --markdown`.

## The real operation

The video below set the cell, camera and timing. Since 2026-12-07 the simulated **box** is instead the FEFCO 0427 mailer
and folding order given by the user (a dieline and photos of a person folding it; not committed).

The robot folds a mailer-type blank lying flat on the bench (the grey-white face is the outside of the box; the two
side walls stand at 80-90 degrees from the start, the back wall slightly raised). Measured in the clip (0.5 s grid): first
motion at 2.3 s; a failed bimanual pinch of the front corners (3.5-9.3 s); the left gripper lifts the lid and back wall
(11-13 s); the right gripper pushes the front and side walls up (14-17.5 s) and presses the corner so the tabs seat
(17.5-20.5 s): **about 18-22 s from first motion to an erected open box**. The lid is never closed. After 30 s the run
produces no further fold and the box is knocked over (38.5 s); a person removes it. The step counts are about 13 primitives
(grasp, pinch, push, press), one clear retry. A person would fold such a blank in about 8-15 s (assumed, no human data).

## What is simulated

| Element | Model |
|---|---|
| Blank | a FEFCO 0427 self-locking mailer (`assets/folding_box.py`), the user's dieline at 75 %: 16.5 x 12 x 4.5 cm, board 2.5 mm, kraft on both faces (the clip's box was white outside; `box.outer = "white"` gives that). Six creases the robot folds (side walls, front, back, lid, front flap), each with cardboard memory and a snap lock that stands in for tabs and slots. Each side wall carries a solid ridge and inner leaf that the gripper must push over. The four corner flaps are solid hinged followers. The rigid lid wings and rounded ears collide along their convex outlines. The blank weighs 51.38 g including the secondary leaves and wings. Layers are spaced wider than the dieline (ridge 0.87 cm, lid 14.2 cm instead of 16.0) so they do not coincide |
| Start | one pre-creased blank per `reset(seed)` at (0, -0.17) with seeded jitter of position (2 cm), yaw (10 deg) and crease angles: with `blank.video_start` (default) the back wall stands (locked), the front wall is at 60-80 degrees, the side walls lie flat and the lid slopes down to the bench behind. The back wall starts up because the lid hangs on its top edge, too low for the grippers to bring it up |
| Bench and frame | the 1.21 x 0.76 m butcher-block top of Menagerie's ALOHA table (code-drawn texture, artistic) and its T-slot frame (visual only). Floor 0.9 m below the top, like the other tasks |
| Robot | The reference ALOHA arms face each other at x = ±0.469 m. YAM faces inward at x = ±0.45 m, y = −0.22 m on the bare bench or x = ±0.51 m, y = 0.10 m with the jig. Only ALOHA supports `expert_video`. |
| Cameras | `cam_front` as in the clip (960x540, fovy 64, at (0, -0.51, 0.27), 22 deg down; low evidence), `top`, `overview`, and the two ALOHA D405 wrist cameras `robot/wrist_cam_left` / `robot/wrist_cam_right`. The YAM viewer uses `top`, `robot/left/wrist_cam` and `robot/right/wrist_cam` |
| Physics | 5 ms step (needed for the lid), implicitfast, elliptic cones, impratio 10, noslip, island sleeping; the ALOHA fingers and YAM pads get the shared hard, overdamped pad contact so a 15 g floor does not slide under a push |

**Judging** uses privileged simulator state. All four walls must latch. Both inner leaves must roll over
their ridges (ridge passes 1.35 rad, event `tucked`) and remain locked. The four walls, four corner flaps,
two ridges and two inner leaves must each stay within 0.2 rad of a right angle. The floor centre must
remain inside the work area, within 1 cm of its bench-rest height and within 20 degrees of level.
The optional `judge.target = "closed"` also requires both lid and tuck latched and within tolerance.

The box must maintain this pose without any robot contact for 1 s to earn a `folded` event. The process
checks release and retention every 5 ms. Any contact with the robot or loss of the pose before the
operator removes the box 2 s later emits `fold_lost`, withdraws the point and restarts the hold.
The next blank arrives after 8 s on the bare bench. A blank on the floor for 1 s (`dropped`), outside
the work area (|x| > 0.40 m or |y| > 0.34 m) for 3 s (`strayed`), or unfinished after 90 s (`timeout`)
requires operator intervention.

Events include `blank_new`, `touch` (new robot contact episode), `fold_started`, `side_up` / `side_down`
per wall, `locked`, `tucked`, `folded`, `closed`, `fold_lost`, `dropped`, `strayed`, `timeout` and `blank_removed`.

## Robot card and reach

`aloha_bimanual` (`embodiments/catalog.py`, data only at the pinned commit) is catalogued apart from `embodiments.ids()`
because it brings its own table; `embodiments.get("aloha_bimanual")` returns it. Tool frame: z approach, y closing axis, the
left finger on -y, TCP 0.1438 m ahead of `gripper_link` between the finger tip spheres; fingers open 58.6 mm (ctrl 0.037) and
close to a 12.8 N squeeze per finger (ctrl 0.002); speed caps 3 rad/s (waist, shoulder, elbow) and 4 rad/s (wrist joints) are
an assumption from the Dynamixel no-load speeds. TCP-pose actions drive both arms to targets within 2-3 mm and 3 degrees
(`tests/integration/test_aloha_card.py`). IK success map over x +/-0.24 m and y -0.36..0.08 m around the blank (72 points per
arm, tool 90/70/50 degrees below horizontal, either roll, 5 mm and 3 degrees): 0.94 of the points at z = 0.02 and 0.08 m;
straight down only 0.71, tool 60 degrees 0.92 (`tests/integration/test_box_folding_reach.py`).

## RL environment

`reset(seed) -> obs, info` and `step(action) -> obs, reward, terminated, truncated, info` of `deploybench.tasks.box_folding.env:make_env(robot=None, task_cfg=None)`. The block below is generated from the code (`python -m deploybench.tasks.common.envspec BoxFolding-v0`) and a test keeps it equal. Crease and panel order: floor, end_pos, end_neg, front, back, lid, tuck (panels); end_pos, end_neg, front, back, lid, tuck (creases).

| Observation | Shape | Type | Unit | Meaning |
|---|---|---|---|---|
| `time` | `()` | float | s | simulated time since reset |
| `robot_qpos` | `(n_joints,)` | float | rad or m | measured joint positions of the robot |
| `robot_qpos_cmd` | `(n_joints,)` | float | rad or m | joint targets the IK last commanded |
| `tcp_pos` | `(n_arms, 3)` | float | m | tool-centre-point position of each arm (world frame) |
| `tcp_quat` | `(n_arms, 4)` | float | - | tool orientation of each arm (world frame, wxyz) |
| `gripper_cmd` | `(n_arms,)` | float | - | last gripper command of each arm (-1 open, +1 closed) |
| `blank_xy` | `(2,)` | float | m | world (x, y) of the spot where a new flat blank is put down |
| `box_present` | `()` | bool | - | True while a blank is on the bench (False while the operator brings the next) (privileged) |
| `box_pos` | `(3,)` | float | m | world position of the floor panel's centre (privileged) |
| `box_quat` | `(4,)` | float | - | orientation (wxyz) of the floor panel; its z axis is the inside face (privileged) |
| `panel_pos` | `(7, 3)` | float | m | world centre of every panel, order floor, end_pos, end_neg, front, back, lid, tuck (privileged) |
| `panel_quat` | `(7, 4)` | float | - | orientation (wxyz) of every panel, same order (privileged) |
| `crease_angle` | `(6,)` | float | rad | angle of each crease (0 flat, pi/2 standing), order end_pos, end_neg, front, back, lid, tuck (privileged) |
| `crease_locked` | `(6,)` | bool | - | snap lock of each crease engaged (same order) (privileged) |
| `box_progress` | `()` | float | - | mean of the six crease angles clipped to 0..pi/2, over pi/2 (privileged) |

- **Action:** a flat float array of `8 * n_arms` numbers at 20 Hz; per arm in card order: target TCP position (3, world frame, m), orientation (4, wxyz), gripper (1). Gripper: -1 = open, +1 = closed; values in between set the opening. None keeps the current joint targets (env.hold_action() returns the current pose as an action).
- **Reward:** +1 per locked, tucked box released on the bench for 1 s. Lose that point if disturbed before removal. Counts events `folded` and subtracts `fold_lost`.
- **Termination:** never: a session has no horizon and no implicit reset (terminated is always False).
- **Truncation:** never by the environment (a session is one unbroken stretch of machine time); the Gymnasium adapter's `episode_s=<seconds>` or `episode_s="protocol"` (the protocol's session_s) sets a fixed-length episode (truncated=True, `info["TimeLimit.truncated"]`), default never.
- **Determinism:** all randomness comes from reset(seed): the same seed and actions give the same events.
- **Latency:** paused_world: the world waits while the controller computes.

## Native metrics and protocol

`deploybench protocol BoxFolding-v0` prints the frozen protocol (10 public sessions of 300 s, `paused_world`). Metrics
(`tasks/box_folding/metrics.py`, `box_folding.metrics/3`). The prerelease revision `solid-flaps-retained-folds-v2` changes
the task fingerprint. Keep earlier results and physics replays with their original revision.
The count and time metrics use the latest unrevoked fold of each blank, including a retained box
awaiting pickup at session end. Fold rate counts only boxes the operator has removed.

| Metric | Key | Definition | Across sessions |
|---|---|---|---|
| Fold rate | `fold_rate` | folded blanks / blanks that ended (folded or failed); a blank still on the bench at the end is not counted | pooled over blanks, Wilson 95 % |
| Boxes folded per minute | `folded_per_min` | folded blanks over session time; `throughput_vs_human` divides it by the human rate | mean, 95 % bootstrap over sessions |
| Time to fold | `time_to_fold_s` | seconds from the blank being put down to `folded` (mean, median, every value; `vs_human` is the median over the human time) | median over all folded blanks |

Assists per hour and regrasps are deliberately not reported (decided 2026-12-06). A dropped, strayed or timed-out blank still
counts against the fold rate, and its event and count stay in the log and summary. Human reference **11.5 s per fold (8-15),
assumed** (no human in the video); the rate reference adds the same 8 s turnover.

## Scripted expert

`deploybench.tasks.box_folding.expert:make_expert` (`deploybench run BoxFolding-v0 --development --controller deploybench.tasks.box_folding.expert:make_expert --out ...`). A code-as-policy controller on privileged state that acts only through the 16-number TCP-pose action. It erects the 0427 in the order a person does, up to the open box:

1. **Front wall.** The left gripper pinches its top, tips it upright (its corner flaps go inside) and keeps hold of it.
2. **First side wall.** The left hand lifts and tilts the box; the right gripper takes the side wall by the **tip** of its still flat inner leaf and turns the wall up about its crease while the left hand levels the box.
3. **Tuck.** The right gripper lets go, goes back, closes its jaws and pushes the inner leaf over the ridge and down inside the box with its tips; the leaf's lock (the tab in the floor slot, simulated) engages.
4. **Hand over, second side.** The right gripper takes the front wall, the left lets go and does steps 2-3 on the other side.
5. **Put down.** The holder lowers the open box, opens, both hands go up and away.

The expert waits up to another 0.5 s for the measured box floor to approach within 2 mm of
its bench height before opening the jaws. This prevents dropping a box while the arm is still
catching up with its command.

**MuJoCo development check.** On the reference robot, ten 150 s sessions with seeds 0–9
produced 30 retained boxes in 30 completed cycles. First folds took 32.65–32.85 s.
The previous visual-only front corner allowed up to 22 mm of overlap. The new corners made
physical contact with the fingers. Across 300,000 physics steps, no other robot parts touched
the blank or station and the arms never touched one another. The largest negative contact
distance between a finger and a corner was 1.58 mm. Contacts are compliant in this model.
These seeds informed development and the protocol uses longer sessions.

### Video-faithful expert (`expert_video`, development)

**Written and measured on the previous box; not ported to the FEFCO 0427 blank, and its recipe test is skipped.** The text below is the record of that earlier box.

`deploybench run BoxFolding-v0 --development --controller expert_video --out ...` (also `make_controller("expert_video")`; code `tasks/box_folding/expert_video.py`, deviations listed in its docstring). It follows the real run's recipe (STUDY2, local) step by step instead of pinch-carrying the blank: both arms hover over the ears (steps 1-3), the left arm hooks the raised back wall from the side with vertical jaws (tool 55 degrees below horizontal) and lifts it, the right arm pins the floor with a closed prod, then straddles the wall's free edge and pushes it over (the video's end-wall push), the left hand sets the locked body down and repeats the hook on the front wall. It acts only through the 16-number action, friction grasps only. No change to the blank, pads, judge or metrics.

Measured (60 s sessions, `run_session`, reference robot, not the protocol): sessions with a fold, first fold at 34-36 s. Tuning seeds 200-215 and 400-407: 2/24. Unseen: 100-111 0/12, 300-311 1/12, 500-523 0/24, together 1/48 (Wilson 0.00-0.11). **It plateaus far below the 0.5 bar; the baseline `expert` stays the reliable expert.** Why: the hook only gets a pad under the wall on some blanks (the finger plates are 12-23 mm thick, the wall stands 1-2 cm), the arm cannot turn the wall past about 70 degrees alone (the hand meets the standing end wall), and the front wall lies at the reach limit of the arms (about 0.5 m).

Fidelity on seed 202 (the run that folds at 35.2 s), sim time against the video:

| Recipe step | Video t (s) | Sim t (s) | Arm | Real pinch-lift (panel > 5 cm, both fingers) |
|---|---|---|---|---|
| 1-2 reach, hover over back ears | 2.3-5.5 | 2.3-6.0 | both | no |
| 3 front ears | 6.0-9.3 | 6.2-9.5 | both | no |
| 4 reach, hook under the wall | 9.5-11.1 | 11.6 (retry at 17.3) | L | no |
| 5 close and lift | 11.1-11.8 | 14.1 (retry 19.8) | L | yes, from 19.7 s (wall and lid, up to 8.5 cm; the clip: 6-10 cm) |
| 6 hold up | 11.8-21.5 | 22.4 | L | held |
| 7-8 pin the floor | 13.2-15.6 | 13.2-15.6 (before the lift, deviation 3) | R | no (closed prod) |
| 9-10 end-wall push | 15.7-19.7 | not needed on this seed (the lock engaged from the hook) | R | no |
| 11 press the corner | 19.7-21.5 | 22.4 | R | no |
| 12-16 box flip, carry, pushes | 21.5-38.5 | not performed (judge removes the box) | - | - |

The first hook attempt misses on most blanks (the pad lands on top of the wall); the retry succeeded here. A pinch sample with both fingers of the right closed prod on a panel above 5 cm also occurs at 33 s, when the finished box is lifted by the prod after the fold; this is not a recipe step.

## Tool-assisted setup (level `jig`)

A second setup of the same task, to compare folding by dexterity on a bare bench with simple motions plus a fixture
(the maintainer's proposal, 2026-12-07). Same blank, same seeds, same session length, same judge with one addition;
**its results are never pooled with the bare bench.** Select it with `--level jig`
(`deploybench run BoxFolding-v0 --level jig ...`, `python -m deploybench.sim.watch --task BoxFolding-v0 --level jig`).

| Element | Model (`assets/box_folding_jig.py`) |
|---|---|
| Jig | a base (3 cm) with eight short rollers, two beside each edge of an opening the size of the box's floor plus 3 mm all round; the front and back rollers reach one wall height above the base. The side rollers sit 12 mm lower to turn the corner flaps inward before the side walls rise. A bracket behind each roller keeps the wall upright; the middle of every side is open for a gripper; two rails behind carry the lid. Centre at (0, -0.10). **Every dimension is derived from the box or assumed; no real jig was measured** |
| Feeder | a tray on four feet (it bridges the frame rail along the bench's back edge) with a pile of flat blanks and two fork bars that present one blank 4 cm above the pile, floor centre at (0, 0.29, 0.136). The pile is solid as one block. **How the feeder separates a blank from the pile is not simulated**: the process puts the next blank on the forks |
| Look | collision and look are separate: hidden boxes and capsules collide; what is drawn (`tasks/common/assets/geometry.py`, by code, no Blender) is a plate with rounded corners on a 20 mm T-slot frame, white rollers on steel axles between the cheeks of black brackets, profile rails, turned feet, and the pile as its single blanks. No drawn part is more than 5 mm from a collision shape (tested). Artistic, not measured |
| Start | one flat blank on the forks per `reset(seed)`: every wall flat (no pre-creased start), scatter 3 mm and 2 degrees. The next one appears 0.5 s after the finished box was taken away (not when the robot could already take it: there is one blank body) |
| Judge | the same release and retention checks apply after the blank leaves the feeder, seats on the jig with all four walls locked and exits it, in order. The seated floor must be within 9 mm of the jig centre on both axes and within 6 mm of its rest height. The floor centre must remain more than 3 cm beyond the base and on the bench. A direct transfer from feeder to bench cannot score |
| Events | also `picked` (the blank left the forks), `seated` (its floor lies on the base), `extracted` (a seated box left the jig), each once per blank with `after_s` |

What the jig does and does not do: pressing the floor down turns the four walls up and their snap locks engage
(`tests/integration/test_box_folding_jig.py` shows it with a force-limited flat press and no robot). The inner leaves
of the side walls are still pushed over by the robot, and the robot still fetches the blank and takes the box out.

**YAM.** Run the same fixture with the YAM mount and the registered jig expert.

```bash
python -m deploybench.sim.watch --task BoxFolding-v0 --robot i2rt_yam_bimanual --level jig
```

The YAM bases sit closer to the feeder than on the bare bench. The overhead
camera is centred at y = 0.09 m to include the rear edge of the blank. Both hands
carry the blank with symmetric targets. To clear the wrist cameras the right
hand presses the floor alone and the hands tuck the leaves in turn. The left
hand grips the front wall and sets the box down at (−0.235, −0.195) m.
The [preview](../../evaluation/PROTOCOL.md) counts one box only after removal, including
the release check and the two seconds when a fold can still lose credit.

On development seeds 0, 1 and 2 the YAM expert retained the first box after
32.75, 32.45 and 32.40 simulated seconds in MuJoCo. The arms did not collide
with each other, the feeder, the jig or the bench in these cycles. The right
gripper housing brushed the lid and an inner leaf during pressing. These
seeds informed tuning. The measurements are scripted checks, outside the ranking.

**ALOHA.** `deploybench.tasks.box_folding.expert_jig:make_expert` (the viewer picks it for `--level jig`): both grippers
take the blank by its two side leaves and carry it flat onto the jig; both grippers, closed, press the floor down on a
diagonal (left toward the back-left corner, right toward the front-right; fast to half depth, then slowly); both then push the inner leaves of their sides over at the same time, each
off the middle of its leaf so that the wrist cameras do not meet; the left gripper takes the box by its front wall and puts it down in front of the jig, at (0, -0.29). Friction pinches only, privileged state, the same
16-number action. Its docstring lists what keeps the arms on one joint branch from blank to blank.

**MuJoCo development check.** The same ten 150 s sessions with seeds 0–9 on the reference
robot produced 60 retained boxes in 60 completed cycles. The first box took 21.0–21.1 s.
The expert lowers the blank to a nominal 0.5 mm gap above the rollers. Its press points are
37 mm either side of centre and offset +26 and −50 mm along the depth of the floor. Each
tuck starts 30 mm from the middle of the leaf.

Across 300,000 physics steps there were no robot contacts with the jig, feeder or bench,
and no collisions between arms. During the press the left gripper housing brushed the lid
and the right housing occasionally touched an inner leaf. The peak housing contact depth
was 2.20 mm. No housing touched the box during the subsequent tuck. The regression in
`tests/integration/test_box_folding_contacts.py` checks the contact pairs at every 5 ms
physics step through removal of the first box for both setups on seed 0.

Interpret the two development checks separately. Both experts use privileged state and their
settings were selected using these seeds.

- The throughput figures of the two setups are not comparable as they stand: the bare bench waits 8 s for the operator
  to bring a blank, the feeder 0.5 s, and the bare-bench blank arrives pre-creased with its back wall standing.
- `throughput_vs_human` still uses the bare-bench human reference; there is no human reference with a jig.
- Commanded hand speeds are up to 0.6 m/s; the arm's joint speed caps (assumed, see the robot card) decide what it does.

## Appearance

The local ALOHA footage (`datasets/aloha_box_folding/reference.mp4`, 0 s and 12 s) shows the maple strips, orange
base brackets, dark frame, parts bins and the bench visible through the floor slots. The local
`mailer_0427/caja_0427.png` dieline guides the paired roll scores, side tabs and sloping cuts under the rounded ears.
The clip and the simulated mailer have different starting folds. The simulated blank keeps its kraft exterior and
the pre-creased pose described above. No reference pixels are included.

The two 3.3 × 41 mm slots pass through the visual mesh. Their edges use the corrugation strip from the Blender-baked
board master. The panels have recessed score lines, and the dust flaps and locking tabs have clipped corners.
The contact floor remains solid across each slot. The existing snap rules approximate engagement.
The build records the original hinge sleep lengths in `physics.json` because MuJoCo uses visual geometry when
computing these values. The scene restores them after compilation.

Only the ALOHA frame receives the brackets, cable runs and mount screws. The steel bench, drawer fronts, rack labels,
roller hardware and registration marks are illustrative details. The jig still uses fixed capsule contacts.
`tests/integration/test_box_folding_visual_independence.py` checks both setups with the fixture and blank visuals
removed, and replays a fixed reach and drag on the bare bench. All textures are local and deterministic.
The reference camera fit has low confidence.

## Known limitations and open questions

- Robot and station contacts include the corners, wings and ears. Collisions between panels of the same blank are excluded. The corners follow their parent walls by a joint constraint. The lock tabs and slots use snap constraints and do not interlock mechanically.
- The back wall starts standing on the bare bench. The jig starts with a flat blank. Closing the lid is optional.
- The task is `in-development`: its fingerprint is recorded and re-recorded in place until a release.
- The frozen protocol has not been run with the current box and expert.
- The expert reads privileged state, so its results are a scripted reference, not what a camera-based policy would reach.
- The bench, camera and station sizes are fits to the video with 15-30 % uncertainty.

### Steel contact validity

For the development task on Steel, a robot contact with a panel at or
beyond the full board thickness invalidates that blank. The first such
substep emits `board_penetration` with the body pair and solver depth in
meters. Opening the gripper cannot restore eligibility. Supplying a fresh
blank clears the flag. This applies to both bench and jig sessions.
Archived Steel attempts without this check must be rerun before comparison.
The MuJoCo judge is unchanged.

Steel uses 24 iterations and solves drives as constraint rows for models with
switchable joint latches. This couples jaw closure and contact resolution within
the same solve. Earlier Steel runs used 12 iterations and augmented drives.
Regenerate earlier Steel folding trajectories before comparing results.
