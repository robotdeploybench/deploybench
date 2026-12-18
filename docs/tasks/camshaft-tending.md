# CamshaftTending-v0

**A robot tending a camshaft line in an automotive powertrain plant: take camshafts out of two steel racks, where they stand on end, and lay them across the pockets of a moving slat conveyor.** Two racks, one conveyor, two arms. The conveyor sets the pace and never waits: a pocket that leaves the robot's reach empty is lost capacity.

The [YAM-5 order](../experiment.md#work-orders) starts with five shafts per rack and disables refills. The 8 s conveyor keeps moving. At each crossing the active solver must report simultaneous contact between the same carrier and both end journals of the released, seated shaft. Steel requires a positive solved load at each end. Each shaft counts once for its original rack. The order ends after five accepted shafts from each rack.

## Source and provenance

The operation was read from **one promotional video of unknown licence** (31 s, 704 x 396, 10 fps). It is a montage of a humanoid robot doing several industrial jobs, with a speed overlay in a corner. It was used only to read the operation. **Nothing derived from its pixels (frames, textures, crops) is in this repository**, the video is not redistributed, and the brand, company, plant and any text or logo in it are deliberately not reproduced anywhere (code, assets or docs): the setting is described as "an automotive powertrain plant". Frames were extracted to a git-ignored folder; this document records only what was read and written down.

- **The scene used** is the first ~4.8 s, overlay **10X**: the clip is shown at ten times real speed, so **real time = video time x 10** and the scene lasts about 48 s.
- **Other clips are different tasks and are not modelled** (future work): a yellow safety cage with wheels and discs and orange bins (overlay 5X), bag and box handling (2X), and a mosaic of the rest.

## What the video shows

- **The direction of the work: racks to conveyor.** The humanoid stands between a slat conveyor (in the foreground) and tall blue steel cages with black liners (behind it). It pulls a camshaft upright out of a cage, carries it hanging from one hand, turns and lays it across the empty pocket next to the run of filled ones; the run of filled pockets grows by one. An earlier version of this task had the direction backwards (conveyor to racks); it was corrected after the maintainer watched the clip.
- **The conveyor:** a stainless trough on a cream housing; dark slats with notched pockets; **camshafts lying side by side across the line**, axes parallel, evenly spaced, one per pocket, **every shaft with its stepped end on the same side** (the far side, the robot's). Empty pockets at one end, filled ones beyond.
- **The racks:** tall blue steel cages with black inner liners and yellow guards at the feet of the posts; several of them behind the robot. How the shafts are held inside is not resolvable; they come out upright.
- **The shafts:** dark grey blanks with journals, cam lobes in pairs and a stepped collar at one end.
- **The setting:** a machining hall with a dark grey floor, blue-and-white dashed walkway lines, yellow bollards, tall shelving with bins on the left, white-grey machine enclosures and control cabinets on the right, pipes, cable trays and ducts overhead.
- **Timing:** only one transfer is visible (**n = 1, >= 48 s real time**): no cycle time can be read, and no human is timed. **The bed does not visibly move** over 4 s of video (40 s real): the shafts already on it stay in place while one is added. The moving line of this task is therefore a benchmark choice, not something read from the video. Frames were compared by eye; the camera also pans slightly, so a motion of less than about one pitch per 40 s cannot be excluded.

## What is simulated

| Element | Model | Evidence |
|---|---|---|
| Conveyor (the pace) | a slat chain in a stainless trough: 14 slats of 0.075 m pitch, each a body on a slide joint with two V-block pockets under the part's end journals (two more under the inner journals are drawn only); continuous motion at one slat per **8 s** by default (0.0094 m/s; protocol levels at 10, 8 and 6 s) from the racks' end towards world +y. A slat that reaches the downstream end runs under a cover, the next station takes what it carries (off-scene), and it comes back empty under the upstream cover | pitch: assumption from proportions in the video; period: decision (no motion visible); direction of the work: video |
| Racks (the supply) | two blue steel cages, one per arm, side by side at the upstream end of the line, one on each side of it. The upper bay holds **5 camshafts standing on end** (collar down in the station-side rack, collar up in the far one, so both arms lay the collar on the same side of the line), in a row along its open front: each part leans back 8 degrees on two round comb rods, its foot against a V stop (a stand for long round parts). Black liners on the back and the sides, front posts cut down to the bay floor so the arms reach in, yellow guards on the corner posts, fork pockets | stand: decision (the clip's cage interior is not resolvable); 5 sockets: limited by reach |
| Supply rule | at reset every socket is stocked. A part that leaves its socket is `picked`. A rack holding fewer than 2 standing parts is **refilled off-scene** (every empty socket) 15 s after it went low, as soon as no robot body is within 0.15 m of its footprint and the full projected bounds of every stray shaft clear it (`refill` event) | decision, like the supplies of the other tasks |
| Parts | 30 camshafts in 4 part numbers (shared model files; 0.42-0.47 m, 5 journals r = 14-15 mm, 8 lobes in pairs, collar), mass about 1.1 kg, friction 0.5; collision is a cylinder for the core from end face to end face, and a cylinder per journal, lobe and collar; the middle journal is a wide land (artistic) where a gripper takes the part. The task enables contacts between shafts as well as contacts with fixtures and the robot | dimensions: typical, assumed (the video has no scale) |
| Judging | at the **judging line** just past the arms' reach, each pocket is `loaded` (exactly one previously uncredited camshaft, released, touching this carrier, centred within 15 mm along the line and 30 mm along its axis, axis within 6 mm of its seated height and 8 degrees of the pocket axis, **collar towards the station side**), `misseated` (a camshaft on the slat that is not seated so, or two) or `missed` (empty). Parts resting outside slat, socket and gripper for 3 s are `spilled`, 1 s on the floor `dropped` | decisions; collar side: video |
| Robot | the reference robot's two i2rt YAM arms **facing each other across the line**, one on the T-slot station and one on a second identical table, not the humanoid. The alternative `--robot franka_panda_pair_robotiq2f85` mounts a separate Panda on each table. The [KUKA pair](../validation/robots.md#two-additional-mounts) also mounts on opposing plates. All three mounts support scripted control. Grippers dressed and firm (`dress_grippers(firm=True)`: hard, overdamped pads whose contact starts at the drawn rubber face, stiff finger coupling; Menagerie's collision geometry unchanged). Physics step 5 ms | decision: a hard grasp of a 1.1 kg shaft is unstable at 10 ms |
| Scene | floor, conveyor, two racks, two tables, robot, parts, and a hall drawn around them (visual only) | |

Every parameter, with its source and label, is listed by `deploybench card CamshaftTending-v0`.

### The 10X correction

The overlay says the scene is shown at ten times real speed. Real durations are therefore ten times the video's: the whole visible scene lasts ~48 s and one rack-to-bed transfer takes at least 48 s of real time. This is the only time scale in the clip. It is why the line pace is **not** taken from the video: a humanoid walking between a cage and the bed is not a line-side robot, and no repeat is visible. The 10 s period is a decision that asks two stationary arms for about one part every 20 s each.

### Geometry decisions (all assumed or decided)

- The robot reaches about 0.67 m at table height. The pockets are at world x = 0.62 m and the arm bases at x = 0.21 and 1.03 m, y = -0.305 m: both arms reach the line from y = -0.43 to +0.02 m. The chain runs from y = -0.55 (upstream cover) to +0.575 m (downstream cover); the judging line is at y = +0.06 m.
- The racks stand at (0.29, -0.88) and (0.95, -0.88) m, both open towards +y. Each arm, rack and table across the line is the former left-hand one turned half a turn about the vertical through the middle of the pockets.
- The 21.5 s warm-up excludes the first two or three pockets, depending on the pace. The scripted expert can leave additional pockets empty after warm-up.

## RL environment

`reset(seed) -> obs, info` and `step(action) -> obs, reward, terminated, truncated, info` of `deploybench.tasks.camshaft.env:make_env(robot=None, task_cfg=None)`. With the optional Gymnasium extra (`pip install "deploybench[gym]"`), `deploybench.gym.make("CamshaftTending-v0", robot=None)` gives the same environment with `observation_space` and `action_space`. Shapes use `n_arms` and `n_joints` of the robot card and the task's own sizes; the block below is generated from the code (`python -m deploybench.tasks.common.envspec CamshaftTending-v0`) and a test keeps it equal.

| Observation | Shape | Type | Unit | Meaning |
|---|---|---|---|---|
| `time` | `()` | float | s | simulated time since reset |
| `robot_qpos` | `(n_joints,)` | float | rad or m | measured joint positions of the robot |
| `robot_qpos_cmd` | `(n_joints,)` | float | rad or m | joint targets the IK last commanded |
| `tcp_pos` | `(n_arms, 3)` | float | m | tool-centre-point position of each arm (world frame) |
| `tcp_quat` | `(n_arms, 4)` | float | - | tool orientation of each arm (world frame, wxyz) |
| `gripper_cmd` | `(n_arms,)` | float | - | last gripper command of each arm (-1 open, +1 closed) |
| `carrier_xy` | `(carriers, 2)` | float | m | world (x, y) of each conveyor slat (the middle of its pockets) |
| `time_to_next_judgement` | `()` | float | s | time until the next slat reaches the judging line |
| `slat_parts` | `(carriers,)` | int | - | camshaft lying on each slat (-1 none) (privileged) |
| `rack_stock` | `(racks, slots)` | int | - | camshaft standing in each rack socket (-1 empty) (privileged) |
| `part_pos` | `(pool, 3)` | float | m | position of every pool camshaft (privileged) |
| `part_quat` | `(pool, 4)` | float | - | orientation (wxyz) of every pool camshaft (privileged) |
| `part_active` | `(pool,)` | bool | - | True for camshafts in play (not parked) (privileged) |

- **Action:** a flat float array of `8 * n_arms` numbers at 20 Hz; per arm in card order: target TCP position (3, world frame, m), orientation (4, wxyz), gripper (1). Gripper: -1 = open, +1 = closed; values in between set the opening. None keeps the current joint targets (env.hold_action() returns the current pose as an action).
- **Reward:** Slats judged loaded at the judging line during the step (one camshaft seated in the slat's pockets); no shaping. Counts events `slot:loaded`.
- **Termination:** never: a session has no horizon and no implicit reset (terminated is always False).
- **Truncation:** never by the environment (a session is one unbroken stretch of machine time); the Gymnasium adapter's `episode_s=<seconds>` or `episode_s="protocol"` (the protocol's session_s) sets a fixed-length episode (truncated=True, `info["TimeLimit.truncated"]`), default never.
- **Determinism:** all randomness comes from reset(seed): the same seed and actions give the same events.
- **Latency:** paused_world: the world waits while the controller computes.

## Metrics

From the event log only (`metrics.summarize`, re-derived by `deploybench verify`): the **fill rate** (pockets judged loaded / pockets judged, Wilson interval), **loaded per minute** of line time (useful camshafts put on the line) and the same rate against the line's (`throughput_vs_line`, 1.0 keeps up), and **assists per hour**: spilled + dropped + mis-seated (a mis-seated camshaft must be set right by hand before the next station). Counts also report picks and rack refills. Step rewards count all loaded events. The reported rate uses only the actual crossings from **21.5 s** onward and the duration remaining after this warm-up. In a 600 s session this gives a 578.5 s scored window. Each summary records its `line_period_s`, and `deploybench aggregate` refuses to pool sessions of different paces.

**Rack clearance.** The nominal 8° pose places the widest lobes tangent to the rear support rods. Symmetric lean jitter put some lobes as much as 1.04 mm inside the rods before settling. The dispenser now releases the shafts 0.1° to 1.1° forward of that tangent, preserving a full degree of variation and the 0.5 mm gap under the foot. Gravity settles them against the rods. All 100 initial shafts across development seeds 0–9 cleared the rack before the first MuJoCo step. A blocked rack waits for the robot and the full bounds of stray shafts to clear.

**Process revision.** A centred, released shaft in free fall can briefly satisfy every pose tolerance. The judge now also requires a reported contact between the shaft and the carrier at the crossing. A previously credited shaft cannot score again before being recycled. This native check does not establish simultaneous support by both journals. The YAM-5 order adds that check. The task enables shaft-to-shaft contact when constructing the scene, so a misplaced shaft can obstruct the next placement. Earlier task fingerprints and traces describe different dynamics.

## Appearance

Artistic, **not measured**. Everything is drawn by code from fixed seeds; nothing is sampled from the video, and no text, logo or brand appears.

- **Parts.** The four pairs of cams share a phase within each pair and turn through quarter turns along the shaft. The ground flanks and bearing journals share an angular finish that follows the surface normal. Concentric turning marks surround the centre holes. A relief groove distinguishes the tail from the stepped, keyed drive end. The oil ports are painted on the journals. All shafts of a part number share their meshes and maps.
- **Conveyor.** The brushed steel trough has folded lips, edge guides and bolted covers with blue retaining strips. Each moving slat carries its own chain plates, pin ends, socket screws, simulated drain slots and V-block wear strips. The cream end doors have hinges, latches and vents.
- **Racks.** The blue frames have cross braces, hollow fork sleeves and yellow corner guards. Pressed ribs and keeper strips stiffen the black liners. Bolted wear plates mark the five socket positions on each front lip.
- **Gripper:** satin graphite body, brushed-aluminium fingers. Nothing is drawn on the fingertips; the firm grip's contact starts 1.2 mm ahead of the pad box, so a held part shows that gap.
- **Hall:** white H-section columns stand on bolted base plates. Cabinet doors, the machine enclosure, shelving, bins and flanged bollards are drawn as separate pieces. The blue-and-white floor markings clear the fixtures and the columns. The open hall has no overhead equipment. All hall geometry is visual only.
- **Cameras.** `video1` looks diagonally up the line from the downstream end. `front` looks straight along the conveyor at both arms and racks. `rack_close` frames all five shafts in the station-side rack. These three views were reframed for the facing-arm layout. The corner view `overview`, pocket view `place_close` and overhead `top` retain their original poses.
- The clip at 0.1, 1.8, 3.1 and 4.5 s informed the dark shaft finish, black-lined blue cages, blue hardware on the end cover and contrast between stainless trough and dark slats. The fine machining, fasteners and internal supports are design assumptions. The visual meshes carry no mass or collision. Only the two outer pockets support a part.
- MuJoCo's renderer has no PBR, ambient occlusion or environment reflections. Broad highlight bands are fixed in the part textures. The work light on the open side of the bays adds view-dependent highlights. The key light's shadow map (8192 texels over 4 m) is centred on the cell; the floor has no mirror reflection (MuJoCo shadows the mirrored scene wrongly).
- Vision policies: whether this is realistic enough for them has not been tested.

## Assets

- `fixtures/camshaft_conveyor/v0/`, `fixtures/camshaft_rack/v0/`: generated by `assets/fixtures/camshaft_conveyor/model.py`, `camshaft_rack.py` and `cradle.py` with mesh and finish helpers in `plant_look.py`.
- `fixtures/camshaft_surround/v0/`: the hall meshes and floor map (visual only).
- `fixtures/robot_table/v0/`: the same station table as the artichoke task (identical layout numbers).
- `objects/camshaft/v0/`: the 4 part numbers (`assets/objects/camshaft/model.py`), each `model.xml`, two textured OBJ meshes and two maps; `catalog.json` maps the 30 pool names to them.
- `scenes/camshaft_tending/v0/scene.json`: layout, cameras and robot rest poses.

All come from `python -m deploybench.assets.build_assets` (MIT, reproducible bytes, no Blender at runtime).

## Native evaluation protocol

`deploybench protocol CamshaftTending-v0`: three line paces, **each run with 10 public sessions (seeds 0-9) of 600 s and reported on its own**:

| level | one pocket every | camshafts/min | line speed | pockets scored per session | question it answers |
|---|---|---|---|---|---|
| L1 | 10 s | 6 | 7.5 mm/s | 58 | does the policy do the task reliably? |
| **L2 (official, default)** | 8 s | 7.5 | 9.4 mm/s | 72 | the headline figure |
| L3 | 6 s | 10 | 12.5 mm/s | 97 | where does it break? |

The paces are a benchmark decision, not a measurement of any plant. Run a level with `deploybench run CamshaftTending-v0 --level L1 --seconds 600 --development --controller ... --out DIR` or watch it with `python -m deploybench.sim.watch --task CamshaftTending-v0 --level L3`. `paused_world`, the session is the unit; fill rate pooled over pockets with a Wilson interval, loaded per minute and assists per hour with a bootstrap over sessions. Hidden seeds are held by the maintainers. There is no human reference (see the card).

## Scripted expert

`deploybench.tasks.camshaft.expert` uses privileged state and acts through the public action space. The opposing Pandas start with separated wrists facing their racks. At oblique outer sockets the grasp height takes the comb rods and the pad width into account. They start the loaded turn 50 mm closer to the rack than the empty return waypoint to reduce slip. On the way back, shoulder lift varies with the elbow posture so repeated cycles stay within reach. When the far rack refills, its empty arm yields the line at the rack waypoint, even if the refill finished during withdrawal. It waits for the opposite arm to finish turning its shaft before reaching into the rack. The Panda rest pose changes the scene fingerprint. The [Franka cycle audits](../validation/robots.md#franka-development-cycles) cover the new mount. The motion details below describe the YAM reference. Each arm serves the rack on its side; both load the same stretch of the line, one at a time over it:

1. **Grasp in the rack:** the standing part nearest the conveyor; the tool comes in level, heading into the rack and pitched to the part's measured lean (jaws across it, half open), and closes on the middle journal with a position target 10 mm inside it at 60 mm/s (about 10 N per pad, the firm-grip standard of this task).
2. **Out of the stand:** tilt the part forward out of the comb, pivoting where its foot bears on the stop (a straight lift jammed a cam shoulder under the comb), lift it until the foot clears the stop and the lip, pull it out of the bay, rise.
3. **Turn:** spin the upright part towards the line beside the conveyor end, then turn it over above the line so that it lies across it, collar towards the station side (the place pitch and yaw follow the measured shaft axis in the jaws). These large moves are planned in joint space: the goal posture is solved with the robot's IK from a seed posture of the right family and the joints are interpolated, each step still sent as a tool pose (a straight Cartesian turn ran the YAM wrist into its joint limits, and the part's ends into the rack and the conveyor covers).
4. **Place:** pick the most downstream empty slat it can still seat before leaving its window (and the judging line), so pockets fill one after another; follow the moving slat, lower the part into the pockets with a correction from the measured part position, open gently while riding with the slat, rise, and go back.

A loaded arm sags about 5 cm (the YAM wrist servo is soft); the commanded position is corrected with the measured tool position, learnt only while the tool is at rest (a moving tool's lag is not sag). Its tool commands speed up and slow down at a bounded acceleration (0.6 m/s² with a part, 2 m/s² without).

**Development check, expert 2.1.** The controller starts with a nominal turnover pitch of 85° to clear the wrist camera. It corrects for the measured pitch and yaw of the shaft in the jaws and selects pockets in a narrower band, from y = −0.37 to −0.02 m. This leaves room for the open fingers near the upstream hood and reduces time spent near the far reach limit. The line speed, scoring window and tolerances are unchanged.

Each row comes from one verified 600 s MuJoCo run with the reference YAM pair at seed 0. This seed was used for controller development. The runs excluded 2, 3 and 3 warm-up crossings respectively, and each recorded 14 rack refills. There were no spills, drops or mis-seated shafts. L1 lost the first scored pocket and L3 outpaced the arms.

| Level | Loaded / judged | Missed | Mis-seated | Dropped | Loaded/min | Assists/h |
|---|---:|---:|---:|---:|---:|---:|
| L1 | 57 / 58 | 1 | 0 | 0 | 5.91 | 0.00 |
| L2 | 72 / 72 | 0 | 0 | 0 | 7.47 | 0.00 |
| L3 | 74 / 97 | 23 | 0 | 0 | 7.68 | 0.00 |

Repeat at each pace with a fresh output directory.

```bash
deploybench run CamshaftTending-v0 --development --level L2 --seed 0 --seconds 600 --controller deploybench.tasks.camshaft.expert:ScriptedExpert --trace --out runs/cam-l2-0
deploybench verify runs/cam-l2-0
```

**Contact.** The first-cycle regression (`test_the_expert_loads_the_line_without_sinking_into_anything`) checks 42 s at 5 ms resolution. It requires at least four placements and two loaded crossings, no lost parts, no robot contact outside the shafts and less than 1.5 mm overlap. It then continues to 120 s to check that only the pads and fingers touch the shafts through at least two refills.

Across the three full development runs, a separate audit checked 360,000 physics steps. The only reported robot contacts were between gripper fingers or pads and shafts. The largest overlap was 1.31 mm. A scratch forward pass at each refill found no penetration for any of the 199 new shafts before settling.

**Earlier layout.** In the original design, the 1.1 kg part at the end of a level tool sank the arm 5 cm, so the planned lift never cleared the socket (sag correction); a straight lift jammed a cam shoulder under flat comb plates, which pressed the part 2.7 mm into the bay floor (round comb rods, a lower foot stop, a stiff contact on the rack's surfaces, tilt-out before lifting); the turn between the level rack grasp and the steep place pose hit joint limits and swung the parts into the racks' posts and the conveyor's covers (joint-space moves through an upright pose beside the conveyor end); and the shoulder flipped for sockets behind the arm's base (the sockets moved in front of it).

Watch it with `python -m deploybench.sim.watch --task CamshaftTending-v0`.

## Known limitations and open questions

- The geometry, the part mass, the rack's stand and the moving line are assumptions; the video gives no scale, no visible line speed and no view inside the cages.
- The arms face each other and the racks stand at the upstream end, not as in the clip; each arm serves its own rack.
- The stock is replenished off-scene; the exchange of cages is not modelled.
- The shaft collision model uses round lobes. The rack refill waits for the full projected shaft bounds to clear, which can also delay a refill near a corner.
- A slat vanishes under the cover at the downstream end and comes back empty under the upstream cover (hidden from above).
- The two arms take turns over the line, which limits simultaneous placement. Its squeeze (about 10 N per pad, 20 N commanded) is chosen for a clean grip in simulation, not measured on the real gripper.
- The firm grip needs the 5 ms physics step; the gripper settings are per scene (`firm_grip`), other tasks keep theirs.
- The middle journal of every part is a 42 mm wide land (a simplification for the 14 x 16 mm gripper pads).
- The frames of the source video were inspected by eye only; no automatic measurement was made.
- Future tasks from the same clip: the yellow cage with wheels and discs, bag and box handling.
