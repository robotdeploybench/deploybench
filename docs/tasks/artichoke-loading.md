# ArtichokeLoading-v0

**Robot loading of a hand-fed rotary artichoke peeler in a canning plant.** One machine, one robot.

The [YAM-5 order](../experiment.md#work-orders) uses the closed batch of ten heads at the default pace. Under [deploybench.yam/9](../experiment.md#shared-acceptance-rules-for-yam-5), each head earns credit once at exit with ≤30 mm radial error, stem down within 30° of vertical, physical contact with the judged funnel and ≥0.25 s without robot contact. Discharge adds no second credit. An unfinished batch ends early if every remaining head has already been accepted or removed.

## The real operation

In the plant a line of identical peelers (Ferrara **TSRP 16M** class) is fed by hand, one operator per machine.

- **The heap.** A closed steel housing with a warning sign (rendered as “RISK OF ENTRAPMENT” in the simulation) holds a heap of artichokes on a fixed tray above a polished drum. In the plant an overhead conveyor feeds it through a chute; the simulation models this supply at the housing inlet.
- **The plate.** Below the drum, a plate with **16 round through-holes indexes one hole every 1.10 s**: 0.45 s of motion, then a 0.65 s dwell.
- **The operator's job.** Reach through the front window, take an artichoke and press it head-up, stem-down into the hole at the loading station. The original video-based estimate put the upper edge 0.145 m above the tray floor.
- **The pace.** The plate moves whether or not the hole is filled, so an empty hole is lost capacity.

## Controlled setup

The default task is deliberately easier and more controlled than the plant:

| | Plant | Benchmark default | Setting |
|---|---|---|---|
| Plate speed | one hole every 1.10 s (3.41 rpm, 54.5 holes/min) | official level at **50 %**: one hole every 2.20 s (1.70 rpm, 27.3 holes/min); see the levels below | `machine.index_period_s` |
| Artichokes | a heap, resupplied by a chute | **a closed batch of 10**, no resupply | `artichoke.pile_init = 10`, `artichoke.pile_target = 0` |
| Where they start | all over the tray | front sector of the tray (±55° about the loading front, radius ≥ 0.13 m), position and orientation drawn from the seed; they settle and may roll before the session starts | `artichoke.pile_sector_deg`, `artichoke.pile_r_min` |

- The result reads as **N of 10** (`batch_yield`). A head that is loaded, spilled or dropped is gone.
- The same 10 head shapes (the first 10 of the pool, diameter up to 81 mm) are used in every seed.
- **All 10 start within reach:** their head centres are at world x ≤ 0.72 m, the scripted expert's picking depth (`artichoke.pile_min_front_x = 0.13`). A head that settles deeper or leaves the tray is dropped again before t = 0. This holds at the start only: the arms can push heads deeper during a session.
- `fill_rate` and `loads_per_min` are still reported, but with 10 heads and about 55 holes per session they are capped at about 0.18 and 5/min, and are not comparable with the human reference.
- Set a positive `pile_target` to turn the chute supply back on.

**Reset revision.** The seeded slots locate head centres. Each oriented collision hull starts above the conical tray and clear of the lip and neighbouring heads. The same check applies to redrops, including neighbours that have already settled. A closed batch with the reach check enabled fails reset if the configured count cannot start within reach. This prevents a smaller denominator from improving yield. In a MuJoCo development check of seeds 0–9, 100 and 101, all 164 initial drops and redrops started without penetration, and all twelve resets produced ten reachable heads. Compare trajectories only within the same task fingerprint.

## Plate speed levels

| Level | Share of plant speed | Time per hole | Plate speed | Holes per minute | Holes judged in 120 s |
|---|---|---|---|---|---|
| L1 | 25 % | 4.40 s | 0.85 rpm | 13.6 | 27 |
| **L2** (official, default) | 50 % | 2.20 s | 1.70 rpm | 27.3 | 55 |
| L3 | 75 % | 1.47 s | 2.55 rpm | 40.8 | 82 |

- **Definition:** fixed shares of the plant speed (1.10 s per hole, measured on video, n = 8). They were not tuned to any controller. L3 is rounded to a physics step (74.8 %). The plant speed itself is not a level.
- **They are machine paces, not difficulty grades:** whether a slower plate is easier for a given controller is a result to measure.
- **Same conditions** at every level: seeds, batch of 10 and 120 s sessions. Each level is reported on its own; `aggregate` refuses to pool them.
- Run one with `--level`: `python -m deploybench.sim.watch --level L3`, or `deploybench run ... --level L3`. Every `hole` event records `period_s`.
- Because `batch_yield` is bounded by 10 heads and the session is much longer than one pass, it may not separate the levels.

## Two setups

| | Closed batch (default) | Sustained |
|---|---|---|
| Question | how well does the policy handle a controlled set? | does the rate hold up over time? |
| Heads | 10, no resupply | the chute keeps 10 **within reach** (drop point x' = 0.19 m); heads that end up deeper stay in the tray and are not counted |
| Session | 120 s | 600 s |
| Levels | `L1`, `L2`, `L3` | `L1-sustained`, `L2-sustained`, `L3-sustained` |
| Headline metrics | `batch_yield`, `time_to_load_s`, assists per hour, upright share | `loads_per_min`, `loads_per_min_by_half`, assists per hour, upright share |

- `time_to_load_s`: first load, half of the batch, whole batch (`null` if never reached) and mean time per load. `aggregate` gives each with the number of sessions that reached it.
- The two setups are never pooled.
- Reach is guaranteed only for the initial batch; resupplied heads land where the physics takes them, and the deep ones accumulate over a session.
- The sustained reactive expert can request an unreachable pose. Its watchdog opens the jaws and plans a return to the gate. Repeated jams and spills remain limitations.

**Sustained development check.** Each row is one uninterrupted 600 s MuJoCo session on the YAM pair, seed 0, with a verified event log. The first and second halves each span five minutes. Each denominator counts actual sector exits in the session. A head passing the loading check can subsequently slip, and the discharge mechanism can clear an uncredited head.

| Level | Loaded / judged | Upright loads | Loads/min, first / second half | Spills / drops | Watchdog recoveries |
|---|---:|---:|---:|---:|---:|
| L1-sustained | 84 / 136 | 33 | 8.8 / 8.0 | 36 / 0 | 9 |
| L2-sustained | 92 / 273 | 34 | 9.2 / 9.2 | 34 / 1 | 11 |
| L3-sustained | 100 / 408 | 39 | 10.6 / 9.4 | 32 / 0 | 7 |

```bash
deploybench run ArtichokeLoading-v0 --development --level L2-sustained --seconds 600 --seed 0 --controller deploybench.tasks.artichoke.expert:make_expert --out runs/l2_sustained_s0
```

## What is simulated

| Element | Model |
|---|---|
| Machine | minimal floor-standing base; deck with the plate cut-out; compact closed housing with a 0.74 m wide × 0.30 m high access window, flat lid and yellow warning sign |
| Plate | 16 openings, each 92 mm across, tapering over 53 mm to a 34 mm stem passage. The plate turns continuously at 1.70 rpm (one hole every 2.20 s). |
| Batch | 10 procedural artichokes (bracts, stem, base; caliber 55–90 mm, mass ∝ D³ at 115 g / 65 mm), settled during reset; no resupply |
| YAM station | The aluminium frame supports a 0.92 × 0.36 m deck at 0.90 m, flush with the plate. Its nearest edge sits 0.05 m from the cabinet. Three 40 × 120 mm profiles rest on 40 × 40 mm legs with rails, gussets and levelling feet. The deck has collision geometry. The two slots per wide face are a visual choice in `assets/geometry/tslot.py`. |
| Robot | Two I2RT YAM arms with 95 mm grippers, mounted 0.61 m apart |
| Judging | each hole leaving the station is `loaded` / `missed` (/ `wrong_orientation` if upright is required), under the release gate below; spills and drops are assist events |
| Scene | The scene includes the floor, machine, artichokes and selected robot with its mount. The surrounding plant is omitted. |

Every parameter, with its source and label, is listed by `deploybench card ArtichokeLoading-v0`. Continuous plate rotation and the 0.30 m window are benchmark choices that differ from the plant (indexing plate, 0.145 m window). The pile tray does not rotate.

In continuous mode the loading sector extends half a pitch either side of the frontal station. Hole 0 starts aligned at reset; it is judged when it leaves that sector at 1.10 s, then holes 15, 14, … are judged every 2.20 s. The current hole is judged before the loading target advances. `machine.plate_motion="indexed"` retains the original 0.45 s cycloidal move / 0.65 s dwell behavior for comparisons. `time_to_next_index` reports the next loading deadline in continuous mode and the remaining dwell in indexed mode.

**Release and repeat submissions.** Each head can contribute to at most one loaded hole before it leaves the machine. A body ID becomes eligible again when the chute supplies a new head. The default release gate requires 0.25 s without robot contact, checked every physics step before and including the deadline. The event field `held` counts refused heads. A hole containing only refused heads counts as missed. The summary reports `held_refused` and `held_heads`. With the gate disabled for a 30 s tilted-hold probe at seed 100, the same head earned one load despite repeated presentations. With the default gate, at least ten deadlines were refused and no load was credited.

The native development judge measures occupancy at sector exit. It does not require continuous mechanical support, upright orientation or successful downstream discharge. The scripted seating audit checks those poses separately. `make_env(release_gate_s=0)` is an audit override. The release duration is a benchmark decision.

**Seat geometry.** The 53 mm depth is an engineering assumption. Each tapered insert has ten physical facets and a matching visual surface. The lower stem passage remains open. Compared with the 45 mm insert, the steeper taper guides a tilted head farther down before its leaves rest on the sides. The judge still accepts head centres only between 75 mm below and 50 mm above the plate. The 53 mm design originally used fingerprint `ae543547`. The later reset and single-credit revision has its own fingerprint.

![Same head released at 15 degrees in the original 45 mm seat on the left and the 53 mm seat on the right](../img/artichoke-seat.webp)

*Controlled MuJoCo drop, seed 0, head 0. The head centre starts 55 mm above the opening, with the axis 15° from vertical. After one second, 24% of the head axis lies below the rim on the left and 59% on the right. The tilt falls from 29° to 2.7° across the two designs. This fixture check excludes the stem from the measurement. The [robot runs](../validation/demos.md#rotary-peeler-verification) measure the same quantity on the moving plate.*

The collision model uses a compact enclosure that blocks access through the sides and lid. The sheet-metal folds, door seams, hinges, knobs, cable and fasteners have zero density and both contact masks disabled.

The pile enclosure is a box with a front window, including a sill at tray-rim height. Side and back walls reach the deck so there are no unintended openings around the circular tray. Clearance below the sill lets loaded heads travel with the indexing plate. Housing dimensions remain assumptions pending plant measurements.

The MuJoCo scene camera catalog includes the fixed `video1`, `video2_wide`, `overview` and `top` views and any cameras attached to the selected robot. The reference YAM pair adds `robot/left/wrist_cam` and `robot/right/wrist_cam`, retaining their optical frames and native 1280 × 720 resolution. Select a view with `env.render(camera_name)`; wrist views follow their own arm. The default observation remains state-only.

## Appearance

The visual reference is the local plant clip `datasets/reference_videos/ArtichokeLoading-v0_plant.mp4`. The views around 1–4 s show the white faceplate, black adjustment knobs and left-hand cable. At 6–9 s the operator exposes the bright tray edge, banded drum, dark seats and trimmings near the corners. These cues guide the procedural geometry and colour maps. Hardware dimensions, surface wear and colours are artistic estimates. The assets contain no footage pixels or external models.

- **Heads** use cupped bracts arranged at the golden angle. Each has a raised midrib, a broad curved tip, pale fibres and a shaded seam. A separate tile shows the cut stem and its vascular ring. The shares of green, olive and browned heads are assumed. Across the 80 packaged heads, the median maximum distance of a visual vertex beyond a collision hull plane is 2.2 mm and the largest is 3.3 mm. The collision hulls, masses and pinned sleep lengths remain unchanged.
- **Station:** the 40 series profiles (8 mm slot) are drawn by code from rounded typical dimensions; no third-party CAD geometry is shipped. Slots, end bores, gussets and levelling feet are visual only; the deck is one flat collision box and legs and rails are boxes. Strength and tipping of the narrow frame under the reaching arms were not analysed (the sim station is fixed to the world).
- **Machine** details include slotted guides on the housing, a folded sill, a brushed deck and turned rings that rotate with their seats. The funnel wall darkens toward the stem passage. The metal bands, wet patches and scraps are baked into textures, so highlights in those maps do not track the viewer.
- **Visual review** used local VIGA and Blender views of the compiled machine and heads, followed by matched MuJoCo renders of the full work cell. Only MuJoCo renders show the simulation lighting and cameras. The benchmark keeps the larger access window, fixed camera framing and ten-head default batch. The external rail and worker are omitted. No vision policy was evaluated.

## Assets and scene configuration

The portable asset library is packaged under `deploybench/assets/`:

- `fixtures/artichoke_peeler/v0/`: the machine (`model.xml`, OBJ meshes and PNG signs).
- `fixtures/robot_table/v0/`: the robot station table (`assets/fixtures/robot_table/model.py`).
- `objects/artichoke/v0/`: all 80 pool shapes, each with `model.xml`, `visual.obj`, `collision.obj`, `texture.png`, `physics.json` (the pinned MuJoCo sleep length) and physical-parameter metadata; `catalog.json` maps pool names to models.
- `scenes/artichoke_loading/v0/scene.json`: layout, cameras and robot rest poses.

The default scene loads these files without procedural generation. `assets/fixtures/artichoke_peeler/model.py`,
`assets/objects/artichoke/model.py` and `assets/objects/artichoke/visual.py` reproduce them.
Custom parameters use a separate cache under
`$DEPLOYBENCH_CACHE/models/`. Robot assets remain external, from the pinned MuJoCo Menagerie.
Task process logic, initialization, supply and judging stay in `tasks/artichoke/`.
The physical model is composed in `assets/scenes/artichoke_loading/workcell.py`, using the fixture/object
directories declared by `scene.json`. `tasks/artichoke/scene.py` only supplies task parking slots
and process bindings. Blueprint loading checks model references and camera/layout values before
the simulator builds the scene.

Each session records the library version and manifest hash (run `deploybench assets --check` to verify the asset library).

## Human reference

**≈ 49 loads/min (43–55).** Method: frame-accurate study of the plant video (25 fps). Nine index events were verified frame by frame; 7–9 of the 9 holes left filled. Each seated artichoke is pressed for 0.74–1.2 s, and the plate starts moving with the hand still on it, so there is no interlock. The vendor rating for this machine class is 3,000/h (50/min) with one operator.

This reference describes intermittent plant operation. It has not been validated as a human baseline for the benchmark's continuous-rotation default, and the closed batch of 10 at 27.3 holes/min cannot reach it: `throughput_vs_human` is not meaningful for the default setup.

## RL environment

`reset(seed) -> obs, info` and `step(action) -> obs, reward, terminated, truncated, info` of `deploybench.tasks.artichoke.env:make_env(robot=None, task_cfg=None)`. With the optional Gymnasium extra (`pip install "deploybench[gym]"`), `deploybench.gym.make("ArtichokeLoading-v0", robot=None)` gives the same environment with `observation_space` and `action_space`. Shapes use `n_arms` and `n_joints` of the robot card and the task's own sizes; the block below is generated from the code (`python -m deploybench.tasks.common.envspec ArtichokeLoading-v0`) and a test keeps it equal.

| Observation | Shape | Type | Unit | Meaning |
|---|---|---|---|---|
| `time` | `()` | float | s | simulated time since reset |
| `robot_qpos` | `(n_joints,)` | float | rad or m | measured joint positions of the robot |
| `robot_qpos_cmd` | `(n_joints,)` | float | rad or m | joint targets the IK last commanded |
| `tcp_pos` | `(n_arms, 3)` | float | m | tool-centre-point position of each arm (world frame) |
| `tcp_quat` | `(n_arms, 4)` | float | - | tool orientation of each arm (world frame, wxyz) |
| `gripper_cmd` | `(n_arms,)` | float | - | last gripper command of each arm (-1 open, +1 closed) |
| `plate_angle` | `()` | float | rad | angle of the rotating plate |
| `plate_moving` | `()` | bool | - | True while the plate turns (always in continuous mode) |
| `loading_hole` | `()` | int | - | index of the hole in the loading sector |
| `time_to_next_index` | `()` | float | s | time to the next loading deadline |
| `loading_station` | `(3,)` | float | m | world centre of the loading opening |
| `hole_occupancy` | `(holes,)` | int | - | artichokes seated in each hole (privileged) |
| `artichoke_pos` | `(pool, 3)` | float | m | position of every pool artichoke (privileged) |
| `artichoke_quat` | `(pool, 4)` | float | - | orientation (wxyz) of every pool artichoke (privileged) |
| `artichoke_active` | `(pool,)` | bool | - | True for artichokes in play (not parked) (privileged) |

- **Action:** a flat float array of `8 * n_arms` numbers at 20 Hz; per arm in card order: target TCP position (3, world frame, m), orientation (4, wxyz), gripper (1). Gripper: -1 = open, +1 = closed; values in between set the opening. None keeps the current joint targets (env.hold_action() returns the current pose as an action).
- **Reward:** Number of holes loaded during the step; no shaping. Counts events `hole:loaded`.
- **Termination:** never: a session has no horizon and no implicit reset (terminated is always False).
- **Truncation:** never by the environment (a session is one unbroken stretch of machine time); the Gymnasium adapter's `episode_s=<seconds>` or `episode_s="protocol"` (the protocol's session_s) sets a fixed-length episode (truncated=True, `info["TimeLimit.truncated"]`), default never.
- **Determinism:** all randomness comes from reset(seed): the same seed and actions give the same events.
- **Latency:** paused_world: the world waits while the controller computes.

## Native evaluation protocol

`deploybench protocol ArtichokeLoading-v0` prints the frozen protocol, which is part of the task version's fingerprint:
- 10 public sessions (seeds 0-9) of 120 s machine time each;
- latency measured separately in `paused_world` mode;
- the session is the unit of analysis;
- batch yield (loaded of the 10) pooled over sessions and fill rate pooled over holes, with Wilson intervals; loads per minute and assists per hour with a bootstrap over sessions.

Hidden seeds are held by the maintainers.

## Scripted expert and demonstrations

The viewer and demo recorder use `deploybench.tasks.artichoke.planner:make_expert` on YAM. For a closed batch on MuJoCo or Steel, each arm serves its side of the tray. The arms take turns through the shared window. The controller tests each transfer in a private copy of the physical state and tracks the head axis in the gripper while carrying it. Just before descent it saves the grasp and tests small adjustments to release height and position over the moving hole.

In the batch planner, the transfer preview requires a single released head within 25° of vertical, stem down, with its centre at most 4 mm above the plate. This leaves 5° for settling before the 30° discharge audit. It checks withdrawal, rejects wrist, link and inter-arm contact and allows up to 1.2 mm of compliant finger or pad overlap with the machine. If a shallow grasp succeeds after a full lift, subsequent previews give the head time to settle in the jaws. The planner reserves the eight-hole trip to discharge and budgets roughly nine seconds per remaining head. With less than five seconds to spare it searches more grasp profiles before spending machine time repositioning a head. It can reposition pieces in the tray up to seven times.

On Steel the private world uses a separate Newton solver and copies the live poses, velocities, parked bodies and friction anchors. Grasp branches restore the same contact history before trying another release. This depends on the pinned Newton build. A CUDA regression compares the entire first planned transfer with its execution, including the final Newton state and the judge counts.

The controller sends one 16-dimensional action every 50 ms. Only the private preview rewinds. The real plate advances at the configured rate throughout the executed motion. The simulator pauses while planning, and the session logs controller time separately. This is a privileged reference for validating the task. It cannot establish plant-rate feasibility. Upright orientation is a separate quality metric. The default judge awards a single load after the 0.25 s release gate regardless of orientation.

The [development archive](../validation/demos.md) includes contact traces, timings and per-seed upright counts. A reset regression checks that re-dropping a sleeping head restores free fall. Earlier runs may have left a head suspended after re-dropping it. For YAM with sustained supply the default factory uses the reactive controller, also available directly as `deploybench.tasks.artichoke.expert:make_expert`.

```bash
deploybench run ArtichokeLoading-v0 --development --level L2 --seconds 120 --seed 0 --controller deploybench.tasks.artichoke.planner:make_expert --out runs/peeler-0
deploybench verify runs/peeler-0
```

```bash
MUJOCO_GL=egl python -m deploybench.demonstrations.record_demos ArtichokeLoading-v0 --out runs/demos/artichoke --seeds 0:2 --seconds 20
```

Each seed gives a run that `deploybench verify` checks, plus `demo.npz` and `frames/`. Arrays under `privileged/` are simulator state and are not policy inputs unless the evaluation track allows them. A session includes failed attempts; use the event log to select successful placements.

`demo.npz` keeps the actions in double precision and marks in `action_held` the steps where the controller returned `None`, so a demonstration can be replayed from its actions alone, for example to render other cameras:

```bash
MUJOCO_GL=egl python -m deploybench.demonstrations.replay_demos runs/demos/artichoke/seed00000 --out runs/demos/artichoke_top --cameras top --size 640x480
```

The replay is a run of its own, compared with its source step by step (`replay.json`). On the machine that recorded the demo it is identical. Demos recorded before 2026-12-11 hold single-precision actions and do not replay exactly; record them again.

## Reference result

None yet. It will come from a tagged release, with its exact command.

## Known limitations and open questions

- Gripper width limits the graspable heads: the YAM's 95 mm gripper takes all but ~0.3 % (above ~88 mm).
- Several dimensions are assumed and still to be measured at the plant: plate diameter, housing, seat shape, heap size and tray-floor slope.
- The upright requirement is not yet confirmed by a specification (off by default).
- The native protocol uses `paused_world`. Other clocks are available for development runs.
