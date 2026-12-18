"""Dream-1 control loop for DeployBench's simulated bimanual robots."""

import queue
import ssl
import time
from collections import deque

import dream
import numpy as np

from deploybench.core.observations import ALOHA_CAMERAS, render_views
from deploybench.embodiments.bimanual import GripperOpenings
from deploybench.embodiments.catalog import ALOHA_BIMANUAL, I2RT_YAM_BIMANUAL
from deploybench.policies import InvalidCommand
from deploybench.policies.dream1.codec import CAMERAS, YAM, encode_jpeg, unpack_actions


class DreamController:
    name = "dream1-yam"
    kind = "learned"
    version = dream.__version__

    def __init__(
        self,
        client,
        checkpoint,
        prompt,
        live=None,
        worker=None,
        preview=None,
        *,
        timeout_s=30,
        retries=2,
        expected_ticks=None,
    ):
        self.stop_requested = False
        self.worker = worker
        self.preview = preview
        self.client = client
        self.weights = checkpoint
        self.prompt = prompt
        self.timeout_s = timeout_s
        self.retries = retries
        self.expected_ticks = expected_ticks
        self.live = live
        self.events = queue.SimpleQueue()
        self.config = {"prompt": prompt, "live": live is not None, "checkpoint": checkpoint}
        if live is not None:
            live.register_callback(self.events.put)

    def reset(self, env, obs):
        card = env.embodiment
        if env.arm_names != ("left", "right") or not np.isclose(env.ik.dt, 0.05):
            raise ValueError("Dream-1 requires left and right arms at 20 Hz")
        yam = card.id == I2RT_YAM_BIMANUAL.id
        if self.live is not None and not yam:
            raise ValueError("Dream Live View requires the YAM joint layout")
        self.cameras = ALOHA_CAMERAS if card.id == ALOHA_BIMANUAL.id else CAMERAS
        missing = set(self.cameras.values()).difference(env.scene.cameras)
        if missing:
            raise ValueError(f"Missing Dream-1 cameras: {sorted(missing)}")
        self.env = env
        self.initial = obs["robot_qpos"].copy()
        self.name = "dream1-yam" if yam else "dream1-eef"
        self.frames = None
        embodiment = YAM
        if not yam:
            # The EEF decoder initializes JAX threads. YAM never uses it and the video recorder spawns ffmpeg.
            from deploybench.policies.dream1.eef import EEF, ToolFrames

            self.frames = ToolFrames(env)
            embodiment = EEF
        self.unpack = unpack_actions if yam else self.frames.unpack
        env.set_control_mode("joint_pos" if yam else "eef_abs_pose")
        self.config.update(cameras=self.cameras, head="joint" if yam else "eef", control_mode=env.control_mode)
        self.grippers = GripperOpenings(env)
        self.rows = deque()
        self.pending = None
        self.executed = 0
        # A 48-row chunk spans 2.4 s. Leave four rows of margin for network jitter.
        pacing = {"execution_horizon": 44, "sync_above_ms": 1300} if self.worker is not None else {}
        self.config["prefetch"] = pacing
        self.state = "idle" if self.live is not None else "running"
        self.stats = {"retries": 0, "chunks": 0, "rows": 0, "max_joint_displacement_rad": 0.0}
        self.client.policy(
            {
                "checkpoint": self.weights,
                **(
                    {"ik": {"arm": "yam", "head": "joint"}, "embodiment": YAM}
                    if yam
                    else {"robot": "other_embodiment", "embodiment": embodiment}
                ),
                "strict": True,
                # Simulated episodes are recorded locally. Disable the SDK's additional
                # asynchronous upload of every observation to its recording service.
                "_record": False,
                "timeout_ms": round(1000 * self.timeout_s),
                "action_hz": 20,
                **pacing,
            }
        )

    def _request(self):
        for attempt in range(1 + self.retries):
            try:
                return self.unpack(self.client.get_action())
            except dream.DreamActionError:
                raise InvalidCommand("Dream SDK rejected the action chunk") from None
            except dream.DreamServerError as error:
                if not error.retryable or attempt == self.retries:
                    raise
                delay = error.retry_after_s or 1.0
            except (dream.DreamProtocolError, dream.DreamTimeout) as error:
                transient = isinstance(error, dream.DreamTimeout) or isinstance(
                    error.__cause__, (ssl.SSLEOFError, ConnectionError, TimeoutError)
                )
                if not transient or attempt == self.retries:
                    raise
                delay = 0.5 * 2**attempt
            self.stats["retries"] += 1
            print(f"Dream-1: retry {attempt + 1}/{self.retries} in {delay:g}s", flush=True)
            time.sleep(delay)
            if self.stop_requested or not self.events.empty():
                return []

    def _refill(self, now):
        # While the viewer plays the old chunk, fetch the next one from the latest observation.
        if self.pending is not None:
            if self.rows and not self.pending.done():
                return
            rows = self.pending.result()
            self.pending = None
            elapsed = round((now - self.request_time) / self.env.ik.dt)
            rows = rows[elapsed:]
        elif not self.rows:
            rows = self._request()
            if self.expected_ticks is not None and len(rows) != self.expected_ticks:
                raise InvalidCommand("Dream chunk differs from pinned horizon")
        else:
            if self.worker is not None and self.client.refill_due(self.executed, len(self.rows)):
                self.request_time = now
                self.pending = self.worker.submit(self._request)
            return

        if len(rows):
            self.rows = deque(rows)
            self.executed = 0
            self.stats["chunks"] += 1
            print(f"t={now:.2f}s Dream-1: {len(rows)} playable rows", flush=True)

    def act(self, obs):
        if self.stop_requested:
            return None
        positions = obs["robot_qpos"]
        displacement = float(np.max(np.abs(positions - self.initial)))
        self.stats["max_joint_displacement_rad"] = max(self.stats["max_joint_displacement_rad"], displacement)
        openings = self.grippers.read()
        arms = {}
        if self.frames is not None:
            state = self.frames.observe(obs, openings)
        else:
            state = {}
            for i, side in enumerate(self.env.arm_names):
                joints = positions[self.env.ik.arm_slices[side]].tolist()
                state[f"state.{side}_arm"] = joints
                state[f"state.{side}_gripper"] = [float(openings[i])]
                arms[side] = (joints, float(openings[i]))

        size = (640, 360) if self.live is not None else (320, 176)
        images = render_views(self.env, self.cameras, size, self.preview)
        if self.live is not None:
            while not self.events.empty():
                event = self.events.get()
                self.state = "running" if event is dream.EventChange.start else "idle"
                self.rows.clear()
                self.client.reset_episode()
            shown = {key: encode_jpeg(image, size) for key, image in images.items()}
            self.live.stream({**shown, **state}, self.state, arms=arms)
            self.prompt = self.live.get_prompt()
            if self.state != "running" or not self.prompt:
                return None

        frames = {key: encode_jpeg(image, (320, 176)) for key, image in images.items()}
        self.client.set_observation(frames, {**state, "prompt": self.prompt}, timestamp=float(obs["time"]))
        self._refill(float(obs["time"]))
        if self.stop_requested or not self.events.empty() or not self.rows:
            return None
        self.executed += 1
        self.stats["rows"] += 1
        return self.rows.popleft()
