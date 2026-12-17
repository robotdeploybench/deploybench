# ScrewSorting-v0

**Robot sorting of loose screws into three compartments by length.** The native batch holds 15 screws. One station, one robot. In development.

The [YAM-5 order](../experiment.md#work-orders) uses nine screws, three per length. A screw must rest for 0.30 s in its own bin. Regrasping it revokes credit. Misplacements can be corrected even after the last screw leaves the box. Loose screws remain available on the bench. A screw lost off the bench is never replaced.

## Source and licence

The operation is rebuilt from the Hugging Face dataset **`aprilrobotics/sample`** (LeRobot v3.0), pinned at revision
`73574b7088753572a29a7886efd603299daa209a`, licence **CC-BY-4.0** (dataset card). Attribution: *April Robotics, "April
Robotics Data Sample", Hugging Face, `aprilrobotics/sample`, CC-BY-4.0.* The dataset has six episodes recorded with a
sensorised glove, a head camera (960 × 720) and a wrist camera (640 × 480) at 30 fps. Episodes 0-2 are the task
"Sort the screws" (37.0 s, 49.3 s, 46.7 s). Episodes 3-5 are a drilling task ("Tighten the screws with the drill"): they
are **out of scope and not modelled (future work)**.

Footage and anything cropped or derived from its pixels stays in the git-ignored `datasets/` folder and is never
committed. The repository holds only numbers measured from the hand-tracking data (reproduce them with
`uv run --extra datasets python -m deploybench.scripts.screw_study`; `pyarrow` and `pandas` are an optional extra, not
core dependencies) and code-drawn models. No brand, lettering, person or workplace is reproduced; the worker and the glove
are not modelled.

## The real operation

A worker with a glove stands at a bare wooden bench. In front of them is a grey storage bin with three compartments, each
holding one type of fastener, and a cardboard box with loose fasteners. They take one part with a pinch grip, carry it over
the bin, drop it into the compartment of its type and return to the box.

| Question | Answer | Evidence |
|---|---|---|
| What is picked, from where, to where? | one fastener at a time, from the box into the compartment of its type | **assumed** (the hand leaves the box with a part pinched in the fingers and returns without one; the opposite direction was not ruled out by the data) |
| How many types? | three: short round-head screws (left), dark pins (middle), long screws (right) | read by eye from the frames |
| Mix of types | equal: 14 / 15 / 14 placements per compartment | **measured** |
| Cycle | **2.93 s** mean between placements (median 2.67, p10-p90 2.36-3.75; n = 40 intervals, 43 placements) | **measured** (wrist tracking) |
| Human rate | **20.5 parts/min** (per episode 21.0, 16.6, 24.3) | **measured** |
| Hand dwell over the bin | 0.74 s mean | **measured** |
| Compartment pitch | 0.090 m (wrist x clusters 0.882, 0.974, 1.061 m) | **measured** |
| Hand position in the box | mean 0.21 m beside the bin's line, spread 0.11 × 0.15 m | **measured** |
| Does it end? | the clips end after 13-17 placements; here one episode is a closed batch of 15 | decision |

**Modelling granularity** (decided from the data): one pick-and-place of one small part is the unit of work, because the
glove data shows one placement per excursion and a pinch aperture of 1.2-2.7 cm. The episode is one batch: the
headline is the fraction of it that ends in the right compartment; the rate against the human's 20.5 per minute is secondary.

## What is simulated

| Element | Model |
|---|---|
| Parts | three lengths of one steel screw, DIN 912 M3 x 10, 20 and 40 (head 5.5 x 3 mm; 1.0, 1.6, 2.7 g), from a pool of 24 free bodies (8 per type), 15 in play. Collision is two cylinders per part; the visual mesh has the socket and thread ridges. The source holds screws and pins: using three lengths of one screw is a decision |
| Box | open cardboard box, inside 0.20 × 0.22 m, walls 85 mm; the wall on the robot's side is cut to 45 mm (an access notch, a decision) |
| Bin | dark-grey bin, empty at reset, three compartments 87 mm wide at the measured 90 mm pitch, back wall 115 mm, sloping side walls, 50 mm front lip; the compartment floor is 40 mm above the bench. From -y: long, medium, short |
| Bench | wooden top 0.80 × 1.30 m flush with the YAM deck (the bench's real size is not known) |
| Robot station | YAM uses the peeler’s T-slot frame (deck 0.92 × 0.36 m at 0.90 m). |
| Robot | Two I2RT YAM arms with 95 mm grippers, mounted 0.61 m apart |
| Scene | floor, station, bench, box, bin, parts, robot and an illustrative workshop. The worker and glove are omitted |

Every parameter with its source and label: `deploybench card ScrewSorting-v0`. Layout (world frame: origin on the station
top, +x away from the robot): box centre (0.46, 0), bin centre (0.68, 0), 0.22 m apart (the hand's box and bin positions
are 0.21 m apart). The distance was set by reach: the YAM pair reaches the box and all three compartments at about 0.4 m
from each arm's base, no farther (a vertical tool at deck level cannot reach beyond that).

Steel integrates the 3 mm shanks at 400 Hz with 24 solver iterations and free-body rolling resistance. Both backends use the same 20 Hz control and judging intervals. Earlier Steel recordings at 200 Hz require the earlier build for exact replay.

MuJoCo uses `dt = 0.005 s`, implicitfast, elliptic cones with impratio 10, 5 noslip iterations and no sleeping. On a shared laptop CPU, the real-time factor was about 50 with hold, 40 with random actions and 11–19 with the scripted expert. Its IK and collision checks cost more than the physics.

## Task rules (process and judging)

- **Batch:** at reset 15 screws, 5 of each type, lie flat in the box without overlap and the bin is empty. Nothing is added later.
  `batch_per_type` 2 (6 parts, debugging) and 8 (24 parts, dense) are diagnostic variants, declared as deviations.
- **Judging:** a part that lies still (below 0.03 m/s) in a compartment for 0.3 s, with no contact with the robot, is `correct`
  or `wrong`. In validation revision `released-compartment-retention-v2`, a screw loses credit if it
  leaves its compartment, lifts at least 16 mm above the floor (centre of mass) or touches the robot.
  The `removed` event carries the previous `result`. Only withdrawing a correct placement costs one reward.
  Requalification requires a new 0.3 s of free rest. A part at rest outside the
  box and the compartments for 1.5 s, not touched by the robot, or fallen off the bench is `dropped`: an assist, not replaced.
- **End:** once every part is judged or dropped and all judged parts are at rest (`batch_done`), or at the 180 s limit.
- **Events** (`deploybench.run/1`): `batch`, `picked`, `sorted`, `removed`, `dropped`, `batch_done`, `controller`,
  `session_end` (fields in `docs/guide/development.md`).

## RL environment

`reset(seed) -> obs, info` and `step(action) -> obs, reward, terminated, truncated, info` of `deploybench.tasks.screw_sorting.env:make_env(robot=None, task_cfg=None)`. With the optional Gymnasium extra (`pip install "deploybench[gym]"`), `deploybench.gym.make("ScrewSorting-v0", robot=None)` gives the same environment with `observation_space` and `action_space`. Shapes use `n_arms` and `n_joints` of the robot card and the task's own sizes; the block below is generated from the code (`python -m deploybench.tasks._envspec ScrewSorting-v0`) and a test keeps it equal.

| Observation | Shape | Type | Unit | Meaning |
|---|---|---|---|---|
| `time` | `()` | float | s | simulated time since reset |
| `robot_qpos` | `(n_joints,)` | float | rad or m | measured joint positions of the robot |
| `robot_qpos_cmd` | `(n_joints,)` | float | rad or m | joint targets the IK last commanded |
| `tcp_pos` | `(n_arms, 3)` | float | m | tool-centre-point position of each arm (world frame) |
| `tcp_quat` | `(n_arms, 4)` | float | - | tool orientation of each arm (world frame, wxyz) |
| `gripper_cmd` | `(n_arms,)` | float | - | last gripper command of each arm (-1 open, +1 closed) |
| `screw_pos` | `(pool, 3)` | float | m | position of every pool part (privileged) |
| `screw_quat` | `(pool, 4)` | float | - | orientation (wxyz) of every pool part (privileged) |
| `screw_kind` | `(pool,)` | int | - | type of every pool part (privileged) |
| `screw_active` | `(pool,)` | bool | - | True for parts in play (not parked) (privileged) |
| `screw_region` | `(pool,)` | int | - | 0 box, 1 compartment, 2 bench, 3 air, 4 fallen, -1 parked (privileged) |
| `compartment_xy` | `(compartments, 2)` | float | m | world (x, y) of each compartment's middle |
| `compartment_kind` | `(compartments,)` | int | - | the part type each compartment takes |
| `box_xy` | `(2,)` | float | m | world (x, y) of the supply box |

- **Action:** a flat float array of `8 * n_arms` numbers at 20 Hz; per arm in card order: target TCP position (3, world frame, m), orientation (4, wxyz), gripper (1). Gripper: -1 = open, +1 = closed; values in between set the opening. None keeps the current joint targets (env.hold_action() returns the current pose as an action).
- **Reward:** Parts judged correctly sorted during the step, minus one per correct part removed again; no shaping. Counts events `sorted:correct` and subtracts `removed:correct`.
- **Termination:** once every screw has been judged or dropped.
- **Truncation:** never by the environment (a session is one unbroken stretch of machine time); the Gymnasium adapter's `episode_s=<seconds>` or `episode_s="protocol"` (the protocol's session_s) sets a fixed-length episode (truncated=True, `info["TimeLimit.truncated"]`), default never.
- **Determinism:** all randomness comes from reset(seed): the same seed and actions give the same events.
- **Latency:** paused_world: the world waits while the controller computes.

Images come from `env.render(camera)`: `head` (960 x 720, the source's viewpoint), `top`, `bench`, `overview`, and the robot's wrist cameras.

## Native evaluation protocol

`deploybench protocol ScrewSorting-v0`: 10 public batches (seeds 0-9), at most 180 s each, `paused_world`. Headline:
correct parts / batch parts (pooled, Wilson interval); then batches completed with every part correct, completion time,
completion time with latency (completion time plus the controller's compute time up to the end of the batch; machine
dependent, hardware in the manifest; not defined for a batch that is not completed), compute time per control step
(until the batch is done, else over the session),
accuracy, sorted per minute and assists per hour. Hidden seeds are held by the maintainers.

## Scripted expert

`deploybench.tasks.screw_sorting.expert` is a code-as-policy controller for the YAM pair on privileged state; it acts only
through the action space. Each arm runs a generator: pick a part, descend with the tool vertical and the jaws across the
part, close, lift, check the part came along, carry it pitched over its compartment, lower, open, back out. Before choosing a
part it runs the robot's own IK, and a collision check of the planned poses against the box, bin, bench, floor and the
other arm, for the approach, grasp, lift and placing pose, and keeps only plans that converge. Parts the arms cannot grasp
(against a wall, out of reach) are pushed towards the middle of the box with closed jaws; parts standing up are gripped at
mid-height. The arms share the box and the bin through locks, idle arms wait at a ready pose above the outer side of the
box, and a watchdog abandons any phase that stalls for 9 s. Controllers with no task knowledge also run: `hold` and
`deploybench.tasks.screw_sorting.controllers:make_random`.

```bash
python -m deploybench.scripts.watch --task ScrewSorting-v0                  # viewer: head camera and both wrists
python -m deploybench.scripts.watch --task ScrewSorting-v0 --headless --seconds 60
```

Expert 0.8 rechecks how far the screw sits below the tool centre during transfer. A screw more than 8.5 mm below the centre is near the pad tips. The expert halves its carry and turn speeds for a shallow grip on the 10 mm screw and, on Steel, the 20 mm screw.

On Steel, the planner checks the gripper housing against the rear rim as well as both side walls. For a cross-body pick near the centre of the carton, the arm waits above the screw until the other wrist finishes its retreat from the bin. It checks the screw position again before descending. These waits count toward the order time.

## Reference result

**Development checks only.** Expert 0.4 plans with a 3.3 mm wrist margin. Near corners it tries
shallower, inward-leaning pushes and checks each candidate with IK. It uses screw contacts to avoid
picking the lower part in a stack, and slows the transfer for a short screw held near the pad tips.
The regression suite includes a separate three-part diagnostic with a crossed pair. The original
reset distribution, simulation step and release thresholds are unchanged.

On seed 300, expert 0.3 left two screws near corners and its housing touched the carton in six
physics steps. Expert 0.4 finished the same batch at 108.45 s without housing contact. The following
MuJoCo checks used the YAM pair and included tuning seeds. Times are the simulated `batch_done` events.

| Seed | Correct / batch | Wrong | Dropped | Completion (s) | Watchdog recoveries |
|---|---:|---:|---:|---:|---:|
| 0 | 15/15 | 0 | 0 | 103.25 | 0 |
| 100 | 15/15 | 0 | 0 | 123.35 | 3 |
| 101 | 15/15 | 0 | 0 | 87.90 | 0 |
| 102 | 14/15 | 1 | 0 | 98.25 | 0 |
| 300 | 15/15 | 0 | 0 | 108.45 | 0 |
| 301 | 15/15 | 0 | 0 | 85.70 | 0 |

**Historical checks of expert 0.2** with a batch of 15 and a 180 s limit per run.

| Seeds | Placed correctly | Whole batch correct | Wrong | Dropped | Left in the box |
|---|---|---|---|---|---|
| 100-103 (used to tune) | 57 / 60 | 2 / 4 | 0 | 0 | 3 |
| 300-305 (not used to tune) | 81 / 90 (90 %) | 2 / 6 | 3 | 1 | 5 |

On 300-305, four batches were resolved (every part judged or dropped) in 78-150 s. The three parts left in seeds 100 and 102 lay
in the corners of the box, where no collision-free grasp or push was found; the parts left on 300-305 were not inspected.

## Appearance (artistic, not measured)

Textures, colours and lights are drawn by code and judged by eye against the dataset's head-camera frames; no pixel from
the footage is used or committed. MuJoCo has no PBR, so detail is geometry plus painted textures. Appearance is visual only:
every decorative geom has no contact and no mass, free-body masses are unchanged, and
`tests/integration/test_screw_sorting_visual_independence.py` checks that the same seed and actions give the events and
states recorded before the upgrade (`tests/data/screw_sorting_physics_reference.json`). Sleeping is off in this scene, so the
head-geometry pinning of the artichoke task is not needed.

- **Edges and overlaps:** drawn parts have eased edges (rounded boxes, eased slabs, bevelled boxes:
  `models/fixtures/meshkit.py`, `sorting_shapes.py`, `aloha_props.Part.box(bevel=...)`), and no thing in the scene runs through
  another: `tests/integration/test_screw_sorting_layout.py` checks the compiled scene (bench, box, bin, station, robot at
  rest, parts, walls and every prop of the room; they may touch, not overlap by more than 0.5 mm) and
  `tests/unit/test_screw_sorting_look.py` checks that what is drawn stays with what collides. Two hidden collision shapes
  are sunk into another thing by construction and stay so (physics): the box's 20 mm floor slab, 16 mm into the bench, and
  the base capsule of each arm, 7 mm into the station's deck.
- **Bin:** The April Robotics head view shows adjoining charcoal bins with paired rims, slots for inclined dividers,
  clear clips and orange lids with small white tickets. Each simulated compartment retains its empty floor at the
  contact height. The guides, release tabs, three-knuckle hinges, ribs, stacking feet and ejector marks are visual.
  The label windows carry a screw pictogram and the simulated nominal size, ordered M3 × 10, 20, 40 from the
  operator’s left. The bar patterns are illustrative. The carton partially hides the labels in the head view.
- **Parts:** Each length uses one mesh (at most 3,072 vertices) inside the shank and head collision cylinders.
  A 0.5 mm pitch helix has a 0.27 mm radial relief, flat crests one eighth of a pitch wide and tapered ends.
  The root and crest follow separate rows of the zinc texture on each turn. The 40 mm variant has 18 mm of
  thread and a plain shank. The head has 24 straight knurls, two smooth lands and a chamfered hex socket with
  a recessed drill point. Highlights and occlusion are painted into the texture.
- **Box:** an open kraft box with its flaps gone, as in the source: worn top edges with a few torn notches (never above the
  collision walls) that show the board's fluting, folded outer corners rounded inside the collision corner, a darker inside
  shaded towards the floor and the corners, and a dark floor with a taped flap seam and fine fluting at the contact
  height. The hidden collision boxes are unchanged.
- **Bench:** a worn plywood top drawn once over the whole top (about 1 px per mm, no repeat): pale tan with drifting tone,
  scuffed paler areas, darker oil-soaked patches, brown stains (some with a dried rim), cup and glue rings, knife scratches,
  pencil and marker lines, specks of dirt, a few ink dots; no grain figure or knots; matt. Its upper edge and corners are
  rounded and its edge shows the plies; the drawn top lies inside the collision box (the former edge banding reached
  3.5 mm into the station's deck). A painted frame of square tube with rounded corners, aprons, two low stretchers and
  levelling feet supports the top. The through-bolts and bank of three steel parts drawers facing the aisle are
  inferred workshop details below the work surface. The frame and drawers have no collision geometry.
- **Room:** sealed-concrete floor with trowel marks, stains and a yellow safety line; four plain painted walls (the overview
  camera sees them); two runs of racking (uprights on foot plates, braced side frames, beams, decks) with taped cartons
  and a few plastic totes, and a wooden pallet with a stack of cartons, all with eased edges
  (`models/fixtures/workshop_props.py`). Nothing stands closer than 70 mm to an upright's centre line (two cartons used to
  run 3 and 14 mm into uprights).
- **Cameras:** `head` takes the source head camera's viewpoint (960 × 720): 0.78 m above the bench over the box, looking
  steeply down at the bin, which sits in the upper right of the image with the box at the bottom, tilted as in the source
  (the worker's head is about 0.70 m above the bench, nearly over the box, in the tracking data). It stays 0.11 m above the
  highest point the arms reach there; the arms come into view from the bottom, as the worker's arm does.
- **Visual review:** Local VIGA and Blender views of the compiled meshes were used to inspect the bin from both
  sides and check the fastener profiles. MuJoCo renders at reset (seed 100) were used to judge the actual
  textures, label orientation and lighting. The key light comes from behind the bin to keep the resting gripper
  shadow off the picking area. Shadow edges still show aliasing at close range. Vision policies were not evaluated.

## Known limitations and open questions

- The direction of the work (box to bin), one part per trip, the part and fixture sizes (±30 %), the bench and the box's
  walls are not measured. Part sizes were scaled from the measured glove knuckle width (0.067 m).
- The source's box is smaller and taller than the simulated one: judged by eye against the 0.090 m compartment pitch in the
  head-camera frames it is about 0.10 m across, and it stands farther from the bin. The simulated box (0.20 × 0.22 m, 85 mm
  walls, next to the bin) is task physics, kept for the two arms' access; changing it needs a new physics reference and
  expert tuning.
- The crossed-pair diagnostic covers one arrangement. Arbitrary piles and corners remain challenging.
- An earlier controller let the arms touch for long periods. The current version reserves the transfer path.
  In [two development runs](../validation/demos.md) on seeds 0 and 101, all 15 parts were sorted correctly
  without inter-arm or wrist-camera contact. Fingers and pads still touch the carton and bin.
- The expert plans inside `act()`; by the walls its search is long and repeats for parts that have not moved, which shows as
  pauses in the viewer and raises its completion time with latency.
- The viewer window itself was not exercised in a headless session (the headless path and the inset renderer are).
- The standard protocol pauses the simulation during inference. The separate diagnostic `completion_with_latency_s` adds controller compute time.
