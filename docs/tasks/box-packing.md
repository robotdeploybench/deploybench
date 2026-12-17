# BoxPacking-v0

**Robot packing of retail product boxes into a corrugated shipping carton at a packing bench.** One station, one
robot. The native batch has 48 boxes, 24 beside each arm. The task ends with a full carton. The worker in
the source clips goes on carton after carton; the single batch is a benchmark choice. Status: `in-development`
(dimensions are assumptions, the oracle policy is a first version).

The [YAM-5 order](../experiment.md#work-orders) supplies six boxes on each side. All 12 must rest in one bottom layer. Each earns credit after 0.5 s at rest. A regrasp or displacement revokes credit, and the full carton must remain stable for 2 s. No operator removes misplaced boxes or replaces losses during the order.

## Source and licence

The operation comes from the Hugging Face dataset
[`arete-robotics/egocentric-10k-actions-sample`](https://huggingface.co/datasets/arete-robotics/egocentric-10k-actions-sample)
(LeRobot v3), pinned at revision `e251c42f13086b9eb3b42e412974d2e87adf25b9`. It holds 211 clips (15 fps, 640x360
fisheye ego video, 21-keypoint hands in 2D and 3D, wrist pose, grasp, a language instruction per clip). The video is
from **Egocentric-10K by Build AI** (Apache-2.0); the labels were added automatically by Arete Robotics
(Apache-2.0, "not checked by people" per the dataset card). If you use it, cite Build AI's Egocentric-10K as the
dataset card asks.

**The reference clip is episode 164**, "place product boxes into cardboard shipping box" (200 frames in the label
table, 13.3 s; the viewer shows 199). Episodes 160 and 163 (the same worker and station) help cross-check
the cycle time and show the empty carton, initial pile and packing materials. The task follows E164. Every
parameter in `deploybench card BoxPacking-v0` names its episode (`E164`, `E160`, `E163`, labels `DS164`/`DS`).

What is in this repository: numbers and prose measured from the clips, and nothing else. No frame, crop or texture
derived from the video pixels is stored (the footage lives in the git-ignored `datasets/` folder, see
`datasets/arete_egocentric_sample/REVISION`), no factory, brand, text or person is reproduced, and the worker's hands
are not modelled. The hand statistics are reproduced with
`uv run --with pyarrow --with numpy python -m deploybench.scripts.egocentric_hands --episodes 164 160 163`
(pyarrow is not a dependency of DeployBench).

## The real operation (episode 164)

A worker stands at a dark green packing table. An open corrugated carton stands in front of them; to their left,
a pile of retail product boxes (flat charcoal printed sleeves with white labels on a green plastic tray) lies on the table in rows side by
side, several layers high. The boxes lie flat with their length pointing away from the worker and the green tray
ends on the worker's side. The worker takes a row of five with both hands (the first 3 s), puts it in the carton, then
adds single boxes one at a time with one or both hands (about five in the last 6 s) and presses them into place
("adjust boxes inside box"). The carton fills in layers; in episode 163 the same worker starts from an empty carton.
Nothing paces the work: there is no machine or conveyor in view. Between cartons the worker turns away from the
carton (about 1.5 s in the clip); sealing and removing the carton are not shown.

## What is simulated

| Element | Model |
|---|---|
| Product box | one free rigid body, 0.045 x 0.185 x 0.028 m, 100 g, friction 0.5; collides as a box; sleeve, tray and abstract artwork are visual only (see *Appearance*) |
| Supplies | one block of 4 across x 1 long x 6 high per arm (24 boxes, the whole batch), boxes lengthwise along x with the green tray end towards the operator, 25 mm gaps for the fingers (the footage shows touching boxes), seed-dependent scatter of 3 mm and 2 degrees; nothing new arrives, except boxes a human removed, put back once their block is empty for 4 s |
| Carton | open corrugated carton, inner 0.44 x 0.41 m, walls 0.12 m; collides with base and walls (4 mm). It is drawn as 7 mm double-wall board: the collision walls are hidden and the drawn walls share their inner faces and tops, growing outwards only. The flaps are visual only and kept out of the robot's way: the far one stands almost upright, the near one and the two side ones (the arms carry boxes over the side walls) are folded down onto the bench; the side flaps are drawn 0.133 m long so that they rest 73 mm out from the wall (75 mm is the limit), clear of the fingers going down beside the supply boxes. Full at 48 packed boxes: 4 layers x 6 across (60 mm pitch, 15 mm gaps) x 2 end to end |
| Physics | 5 ms step (implicitfast, elliptic cones, impratio 10, noslip, island sleeping); the gripper pads have a hard contact (shared gripper finish) |
| Packed box | rests inside the carton, flat (thin axis within 12 degrees of vertical), long axis within 12 degrees of the carton's long axis, within the carton's four layers, free of gripper contact for 0.5 s |
| End of the task | one batch, one carton: `terminated` 2 s after the 48 boxes are packed; a session or the viewer stops there |
| Assists | a box at rest in the carton but not valid for 4 s (*rework*), a box resting loose on the bench or station for 3 s (*spilled*), a box on the floor for 1 s (*dropped*): a human would have to fix each |
| Bench and station | The 1.30 × 0.70 m laminate bench stays fixed. The YAM deck sits flush with the bench. The FR3 Duo stands on the floor on its Spine. |
| Robot | Two I2RT YAM arms (reference, 95 mm grippers, 0.61 m apart) or a Franka FR3 Duo with Robotiq 2F-85 grippers. Both cards support the scripted expert. |
| Scene | floor, bench, carton, station, robot and the box pool; around them, visual only, what the cameras see at the station in the clips: a tape gun, a sheet of labels, a label roll, a desk fan, printed sheets, spare cartons, a shelf frame with totes and a fluorescent tube, and the hall. The worker and other stations are not modelled |

**Granularity.** The worker moves rows of five and single boxes. A parallel-jaw robot takes one box per pick, so the
unit of work is one box packed into the carton. This is a modelling decision, listed in the card.

**Departures from the footage, chosen for a parallel-jaw robot.** Boxes are spaced (pitch 70 mm, a 25 mm gap) so
fingers can go down beside a box; the 6 boxes across the carton have 15 mm gaps instead of touching; carton walls are
0.12 m so the arms reach over them; each arm gets its own supply. All are in the evidence card with label *decision*. With 15 mm gaps the expert usually cannot
re-grasp a skewed box that sits between neighbours (the rework assist takes it out). The two arms do not enter the two
middle columns at the same time, and an arm without work waits beside the carton.

## Dimensions and evidence

Nothing in the footage has a metric scale (fisheye, no ruler), so **no parameter is labelled measured**. The
only metric hints are the dataset's hand keypoints, scaled by an assumed average hand size (wrist to knuckle 8 cm; episode
164's labels give 7.2 cm, so the scale may be about 10 % off). The box width (0.045 m) is derived from the wrists of a
row of five held in both hands (0.28 m apart, median). The box length (0.185 m) and thickness (0.028 m), the carton and
the bench height are assumptions with plausible industrial values. Run `deploybench card BoxPacking-v0` for the
full table with sources and labels.

## RL environment

`reset(seed) -> obs, info` and `step(action) -> obs, reward, terminated, truncated, info` of `deploybench.tasks.box_packing.env:make_env(robot=None, task_cfg=None)`. With the optional Gymnasium extra (`pip install "deploybench[gym]"`), `deploybench.gym.make("BoxPacking-v0", robot=None)` gives the same environment with `observation_space` and `action_space`. Shapes use `n_arms` and `n_joints` of the robot card and the task's own sizes; the block below is generated from the code (`python -m deploybench.tasks._envspec BoxPacking-v0`) and a test keeps it equal.

| Observation | Shape | Type | Unit | Meaning |
|---|---|---|---|---|
| `time` | `()` | float | s | simulated time since reset |
| `robot_qpos` | `(n_joints,)` | float | rad or m | measured joint positions of the robot |
| `robot_qpos_cmd` | `(n_joints,)` | float | rad or m | joint targets the IK last commanded |
| `tcp_pos` | `(n_arms, 3)` | float | m | tool-centre-point position of each arm (world frame) |
| `tcp_quat` | `(n_arms, 4)` | float | - | tool orientation of each arm (world frame, wxyz) |
| `gripper_cmd` | `(n_arms,)` | float | - | last gripper command of each arm (-1 open, +1 closed) |
| `carton_present` | `()` | bool | - | True: the one carton of the episode stays in the packing spot |
| `carton_count` | `()` | int | - | boxes counted as packed in the present carton |
| `box_pos` | `(pool, 3)` | float | m | position of every pool box (privileged) |
| `box_quat` | `(pool, 4)` | float | - | orientation (wxyz) of every pool box (privileged) |
| `box_active` | `(pool,)` | bool | - | True for boxes in play (not parked) (privileged) |

- **Action:** a flat float array of `8 * n_arms` numbers at 20 Hz; per arm in card order: target TCP position (3, world frame, m), orientation (4, wxyz), gripper (1). Gripper: -1 = open, +1 = closed; values in between set the opening. None keeps the current joint targets (env.hold_action() returns the current pose as an action).
- **Reward:** Boxes newly packed minus boxes that lose their released, stable placement during the step. Counts events `packed` and subtracts `unpacked`.
- **Termination:** 2 s after the carton holds the 48 boxes of the batch.
- **Truncation:** never by the environment (a session is one unbroken stretch of machine time); the Gymnasium adapter's `episode_s=<seconds>` or `episode_s="protocol"` (the protocol's session_s) sets a fixed-length episode (truncated=True, `info["TimeLimit.truncated"]`), default never.
- **Determinism:** all randomness comes from reset(seed): the same seed and actions give the same events.
- **Latency:** paused_world: the world waits while the controller computes.

Events (`docs/guide/development.md`): `packed`, `unpacked`, `picked`, `carton_complete`, `rework`, `spilled`,
`dropped`, `supplied`, `controller`, `session_end`.

The current controller slows withdrawal beside the carton walls until the wrist housing clears the rim.
In validation revision `released-carton-retention-v2`, all 48 packed boxes must remain at rest for two
continuous seconds. A shift within a slot restarts the finish timer. Robot contact or loss of placement
withdraws the individual credit, so the box needs another 0.5 s of released rest. A held box cannot
accrue assist time. Checks run at 20 Hz.
The [seed 0 contact audit](../validation/demos.md) includes every physics step through completion.

## Native metrics and protocol

`deploybench protocol BoxPacking-v0` prints the frozen protocol: 10 public sessions (seeds 0-9), `paused_world`
latency, the session is the unit of analysis. A session ends when the task does; 600 s is its time limit. Rates are
over the time reached. Metrics (`tasks/box_packing/metrics.py`): boxes per minute, packing
yield (packed over packed plus reworked, Wilson interval), cartons per hour, assists per hour, and the rate relative to
the human reference. `deploybench aggregate` is artichoke-specific; use `metrics.aggregate_sessions` for this task.

## Human reference

**About 40 boxes/min (25-50), low evidence.** Episode 164: about five single boxes in the last 6 s (roughly 1.2 s
each), after a row of five in the first 3 s; the whole clip averages about 0.8 boxes/s. Cross-check: the automatic
thumb-index grasp-onset intervals have a median of 3.3 s in episode 164 (five onsets), 1.4 s in episode 160 and
1.1 s in episode 163; these labels are noisy, so the number is a range, not a measurement.

## Oracle policy and the reference controllers

The [UR5e pair](../validation/robots.md#two-additional-mounts) uses the same fixed-base packing layout and a Robotiq gripper on each arm. The Steel expert approaches more slowly and closes from a narrower gap.

`deploybench.tasks.box_packing.expert` is the task's **oracle policy**: a hand-written (scripted) controller for the
YAM pair and the FR3 Duo that reads privileged simulator state, here the exact pose of every box and hence which carton slots are
taken. It uses no camera and no learning, and it acts only through the environment's action space. It is a reference and
a source of demonstrations (a teacher), not a result a camera-based policy can be compared with on equal terms, and not
a proven upper bound.

The FR3 Duo uses vertical picks and opposite wrist rolls. The target at pickup puts the TCP 26 mm above the box centre
to account for pad travel as the linkage closes. Grasp loss is measured from this offset.
The controller raises the outer releases to clear the carton rim and skips deep recovery
picks within 60 mm of the side wall where the linkage cannot fit. The [Franka cycle audits](../validation/robots.md#franka-development-cycles) report observed outcomes. The following
motion details describe the YAM reference.

Each arm
works its own supply and half of the carton: it hovers over the top box, waits for the measured tool to be over it,
goes down the finger gaps, pinches at mid-thickness (the jaw target closes at 4 cm/s to 4 mm inside each face; the
gripper is a position servo, so the pad force is its stiffness times that shortfall), lifts straight up, carries the
box over the carton rim, lowers it onto the next free slot and opens 3 mm per side, so the backs of the fingers stay
clear of the neighbouring boxes. The arms never work in the same row of the carton at once, nor both in the two middle columns; an arm fills its half strictly
layer by layer, and waits beside the carton when it has no work. Both arms hold the closing axis along -y with the
tool leaning 25 degrees towards +x: this is the only roll both YAM wrists reach everywhere on the bench (found by
mapping the commanded pose over the bench; the other roll leaves the left arm 20-150 mm short near the carton).
A box that lands flat but misaligned or off the pattern (the process would take it out as a rework after 4 s) is picked up and
placed again when the arm is free in time (test: a box yawed 25 degrees right after a release is packed instead of reworked);
boxes on their edge or leaning are left to the human. `controllers:make_random` is a seeded random-target controller and
`"hold"` keeps the rest pose; both run and verify.

**Expert 0.5 development checks.** The arm aims 4.5 mm above its slot at release to clear the layer
underneath. When recovering a misplaced box it treats the source slot as vacant, even for the last
placement. If a timed assist takes the box away before pickup, the arm aborts and retreats. On MuJoCo
with YAM, seeds 0, 1, 100 and 101 each finished with 48 retained boxes and zero assists. Seeds 1 and
101 each lost one temporary credit before the box qualified again. These seeds informed development.

**Earlier development result (not the protocol).** These are **not held-out seeds**: the policy was developed and debugged on
seeds 0, 1, 100-103 and 300-302, among others it is reported on. Seeds 0, 1 and 300-305, one episode each,
`MUJOCO_GL=egl python -m deploybench.scripts.box_packing_eval --seeds 0 1 300 301 302 303 304 305 --seconds 300`:

| | |
|---|---|
| Boxes packed | 48 of 48 in each episode (seeds 0, 1 and 300-305), 20.9 boxes/min, 0.52 of the human reference |
| Episode length | about 138 s (the task ends 2 s after the 48th box) |
| Packing yield | 1.00 (384 of 384); no rework, spills or drops |
| Grasp failures | 0 |
| Deepest robot-box contact | 2.5 mm (seed 100, whole episode, every physics step); more than the 1.1-1.3 mm below, which was measured on the earlier 16-box layout |
| Real-time factor | about 12-13 with other work running on the laptop (no rendering); a hold session that sleeps runs much faster |
| Verification | every run passes `deploybench verify`; the same seed and actions give identical events (tested) |

**Grip contact.** The user saw a finger go into a part, so the deepest contact between any robot geom and a box was
measured over 120 s expert runs (scanning `d.contact` after every physics step). It was 4.9-5.0 mm (seeds 100 and
101), from three causes: the jaw target stepped from open to closed, so the driven finger hit the box at speed; at a
10 ms step the contact time constant cannot go below 20 ms, so a held box rang between the pads at every 20 Hz
command; and the opening jaws pushed the finger backs into the neighbouring boxes. Now the jaw target closes at a
limited speed, the step is 5 ms, the pads have a hard contact and the jaws open 3 mm per side: the deepest contact is
1.1-1.3 mm on seeds 100-103 and 300-305, single 5 ms steps while lowering or lifting; 99 % of the held steps stay below
0.9 mm. A faster carry brings the ringing back (0.5 m/s: about 2 mm), which is why the carry speed is 0.4 m/s.

These sessions pack the same count because the work is deterministic once the scatter of the blocks
(3 mm, 2 degrees) is absorbed by the grasp; the seed changes poses, not the count. The human reference is 40 boxes/min;
the expert reaches 19. A shorter cycle (diagonal lift and carry, parallel arms without the one-row rule) is future work.
The task was not changed to obtain these numbers.


## Appearance

The look is **artistic, not measured**: textures, lights, floor, backdrop, clutter and the printed sleeve artwork are
written in code, judged by eye side by side with frames of the clips (episode 164 and its neighbours, including three
frames the maintainer picked), and contain no pixel of them. No brand, text, logo or character is drawn. Appearance is
visual only: `tests/integration/test_visual_independence_box.py` replays the expert's actions on a copy of the library
with every visual-only geom of the box, the bench and the carton removed and no hall, and requires identical events and
states; the same file checks over an expert run that no finger and no box comes within 2 mm of a flap or of the
clutter, which do not collide, nor within 1 mm of the folds of the carton.

Nothing is drawn as a bare box or cylinder any more (2026-12-07). What collides is unchanged and, where a drawn part
replaces it, hidden (geom group 3); what is seen is a drawn layer of meshes written by code
(`models/fixtures/packing_mesh.py`: rounded boxes, chamfered cylinders, hollow rings, plates and prisms with their own
normals, and texture coordinates either cut from an atlas or repeated per metre). Two tests keep the look honest:
`tests/unit/test_box_packing_look.py` (the drawn box fills its collision box and no more; the drawn bench frame and the
carton's corner folds stay within 5 mm of what collides) and `tests/integration/test_box_packing_layout.py` (in the
compiled scene no thing runs through another: props, shelf, totes, racks, their goods, the pallet, the walls, the
carton, the station, the robot at rest and the boxes; drawn things may touch, not overlap by more than 0.5 mm).

The first seconds of E163 show the backs of the packages, the hanger openings, the slotted basket, rolls and
flat kraft stock. E164 shows the stacks beside the carton and the exposed corrugated edges. These are visual
references. The connector diagram, synthetic barcode patterns, handling symbols and exact placement of supplies
are design choices. The local VIGA and Blender review used three views of the compiled scene to check silhouettes
and shelf contents. MuJoCo renders from the same seed and cameras before and after the changes were used to
check the final materials, shadows and print at working distance.

- **Product box** — One mesh inside each collision box (`models/objects/product_box.py`). The charcoal sleeve
  has rounded 1.2 mm folds and a pale cut edge. Its information panel faces up, with a white barcode sticker,
  a connector diagram, small symbols and rows of abstract print. The green end cap sits 1 mm inside the sleeve
  profile. A thin tab projects towards the operator, with a tapered opening that shows the layer below.
  The tab and opening are visual details. Contact still uses the full rectangular box, including the space
  under the tab. The six faces share a single atlas at 8 pixels per millimetre, and the sleep length stays
  pinned to the bare box value in `physics.json`.
- **Carton:** large double-wall kraft carton (`models/fixtures/shipping_carton.py`), drawn as one folded sheet: walls
  and flaps 7 mm thick; the four vertical corners are folds, rounded outside to the board's thickness; each flap is
  joined to its wall by a scored fold that lies against the wall's outer face, so no flap floats beside its wall, and
  the wall tops wear the stretched liner of the fold. Only the free edges and the ends of the flaps are cut: they carry
  a strip with the board's section (three liners, two wavy mediums, dark flute openings) repeated along the edge, so
  the flutes stay sharp in close-ups. Light kraft with faint flute lines, compressed scores, painted
  ambient occlusion on the inner walls and floor, the seam of the bottom flaps along the floor, the bottom tape running
  up both end walls and a glued joint at one corner. The far and right flaps carry a maker's stamp and three
  handling symbols for upright, keep dry and fragile. The operator-side wall carries an abstract shipping label.
  The flaps are folded out of the arms' way (see *What is simulated*): with all four raised, every carried box and both
  grippers passed through the side flaps in the wrist cameras. The far flap starts 1.7 boards out from the wall's inner
  face: in expert runs the end of a box being lowered into the far row rides over the far wall top (seed 0 at 15.1 s),
  and a flap rooted on the wall top would be cut by it.
- **Gripper:** the shared finish of `workcell_common.dress_grippers` (graphite body, brushed-aluminium fingers; nothing is
  drawn on the fingertips).
- **Bench:** a dark teal rubber mat, well used: chalky white scuffs wiped along the bench and heaviest at the near edge,
  fine scratches, specks of glue, dusty residue of clear tape and a torn strip of yellow tape beside each supply, a
  contact shadow under the carton and the supplies; rounded edges all round (visual only, flush with the top). The blue
  painted steel frame, as the bench in the clips, is drawn on the places of its collision boxes: square tube with
  rounded corners, each leg on a levelling foot (a threaded stud, a lock nut and a black pad), a bolt head where each
  rail and apron meets a leg.
- **Clutter** (`models/fixtures/packing_props.py`, part of the bench model, visual only): a hand tape dispenser lying
  on its side (a steel side plate, a roll of tape on an orange hub, a blue handle and blade guard), a sheet of red
  labels (generic emblems), a red and white label roll on its cardboard core, a blue desk fan near the right edge (base,
  neck, motor shell, white guard rim, the blades painted behind the guard), a taped-down pictorial guide to stacking,
  packing and sealing, an instruction sheet and taped, labelled cartons stacked behind the right end of the bench.
  An aluminium shelf frame bolts to the far edge. It holds slotted blue baskets, stock labels, refill rolls on cores,
  stacked kraft blanks and a fluorescent tube in its fitting. The props sit along the far edge and outer corners,
  away from the supplies and carton. A test checks clearance during an expert run. Other controllers can still
  reach some props, which have no collision geometry. Moved on 2026-12-07 so that nothing runs through anything: the sheet of labels
  lay under a shelf post, the label roll dipped through the instruction sheet, the tape roll's hub reached 2 mm into
  the bench top, the shelf board ran through both posts and the lamp through the top rail, and the tape gun's handle
  ran through its roll.
- **Light** — A diffuse overhead light, reduced key (0.65×) and side fill (1.08×) preserve detail in the white
  labels and the gripper shadows on the carton (`packing_workcell.brighten`). The shadow map covers one cell extent
  to keep the edges of finger shadows sharp in the wrist cameras at 10–15 cm.
- **Floor and backdrop:** bright blue epoxy with tyre marks, stains and yellow lane lines with a dark joint beside them;
  the hall (`models/fixtures/packing_hall.py`) adds panel walls with seams and grime, steel racking in blue and orange
  drawn as racking is built (posts on anchored base plates, a pair of beams per bay with connector plates, a deck per
  bay between the posts), labelled kraft cartons, open blue baskets from a short list of sizes, and a pallet made
  of boards and blocks with four cartons. All backdrop geoms are visual only and at least 1.4 m from the arms.
- **Not modelled:** the worker, the fisheye distortion, the long curved counter of the plant (the bench is the task's
  rectangle; widening it with visual-only surface within the arms' reach would show boxes falling through it), and true
  reflections (MuJoCo has none; shadows and creases are painted in).
- Cameras: `ego` (a head view at standing height looking at the carton, like the source), `top`, `carton` (close
  view), `overview`, and the robot's two wrist cameras. Before and after renders were compared by eye with the
  reference frames; no vision policy has been tested on them.

## Assets and scene configuration

`deploybench/models/assets/` gains `fixtures/packing_bench/v0`, `fixtures/shipping_carton/v0`, `fixtures/packing_hall/v0`,
`objects/product_box/v0` (with `physics.json`) and `scenes/box_packing/v0/scene.json` (layout, cameras, robot rest poses); the YAM station is the shared
`fixtures/robot_table/v0`. They are reproduced by `models/fixtures/packing_bench.py` (with the clutter of `packing_props.py`),
`shipping_carton.py`, `packing_hall.py`, `packing_paint.py` (shared painting
helpers), `packing_mesh.py` (the drawn shapes) and `models/objects/product_box.py` through `scripts/build_assets.py` (byte-identical rebuilds were checked). The physical model is
composed in `models/scenes/packing_workcell.py`; `tasks/box_packing/scene.py` only adds parking slots and bindings.

## Cost

Free bodies: 50 boxes in the pool (at most 48 in play); the model has 55 bodies without the robot. Real-time factor of
the expert sessions at the 5 ms step: about 27 on a quiet laptop (two sessions in parallel, CPU, no rendering; it was
31-33 at the former 10 ms step); resting boxes sleep, so an idle station is cheaper than a working one.
Rendering (GPU, EGL, the reference robot, 10 s into an expert run): 2.0 ms per `ego` frame (640 x 360), 2.8 ms per `top`
frame (960 x 720) and 2.2 ms per wrist frame (640 x 480); the reference-frame pass (479 geoms instead of 417, 58
textures instead of 49, one more light) raised these from 1.6, 2.3 and 1.8 ms; building the environment took 0.5 s
and the box-packing assets 4.3 MB on disk (were 0.45 s and 2.6 MB). The drawn layer of 2026-12-07 (582 geoms and 147
meshes with 126 000 vertices in the compiled scene, were 507 and 39 with 99 000; 8.9 MB of box-packing assets on disk,
were 7.0 MB): 2.2 ms per `ego` frame and 2.9 ms per `top` frame on a busy laptop, 0.8 s to build the environment;
the wrist cameras were not timed again. Physics is unchanged.

## Known limitations and open questions

- Dimensions are assumptions; the footage has no scale.
- The human reference is low evidence; the worker also moves rows of five, which a parallel-jaw robot cannot.
- Contact friction, squeeze and the 25 mm finger gap are modelling choices; the carton flaps do not collide (they are
  folded out of the robot's way instead).
- Before the slower wrist withdrawal, housing contact with the side walls reached 0.41 mm on seed 0 and 0.37 mm on seed 1. The seed 0 regression checks clearance every physics step.
- The expert is a first version: it re-grasps only flat strays within the 4 s rework window on both cards.
- The viewer window (`python -m deploybench.scripts.watch --task BoxPacking-v0`) was not opened in the test
  environment (headless runs and the camera insets' code path were).
- The standard protocol pauses the simulation during inference.
