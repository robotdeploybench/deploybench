"""Audit local episode boundaries, numeric rows, simulator times and video clocks."""

import json
from collections import Counter

import av
import numpy as np
import pyarrow.parquet as pq

from deploybench.embodiments import get

from . import FPS, ROBOT, check_station
from .episode import verify_annotations
from .motion import transfer_motion


def require(condition, where):
    if not condition:
        raise ValueError(f"Dataset mismatch at {where}")


def verify(root, *, robot=None):
    data = root / "lerobot"
    info = json.loads((data / "meta/info.json").read_text())
    summary = json.loads((root / "summary.json").read_text())
    recorded = summary.get("robot", ROBOT)
    require(robot is None or recorded == robot, "requested robot")
    check_station(summary["task"], recorded, summary["backend"])
    card = get(recorded)
    joints = sum(len(arm.joints) for arm in card.arms)
    arms = len(card.arms)
    fps = summary.get("fps", FPS)  # Original v1 summaries always used 30 Hz.
    require(info["codebase_version"] == "v3.0" and info["fps"] == fps and info["robot_type"] == recorded, "info")
    cameras = [k for k, v in info["features"].items() if v["dtype"] == "video"]
    require(cameras and set(cameras) == set(summary["cameras"]), "cameras")
    episodes = pq.read_table(data / "meta/episodes").sort_by("episode_index").to_pylist()
    require(len(episodes) == summary["episodes"] == info["total_episodes"], "episodes")
    videos = Counter()
    successes = attempts = offset = 0
    previous = None
    with (root / "episodes.jsonl").open() as log:
        for i, (ep, line) in enumerate(zip(episodes, log, strict=True)):
            record = json.loads(line)
            n = record["frames"]
            verify_annotations(record, summary)
            if "seed_start" in summary:
                require(record["seed"] == summary["seed_start"] + i < summary["seed_stop"], (i, "seed"))
            successes += record["successes"]
            attempts += record["attempts"]
            require(
                ep["episode_index"] == record["episode_index"] == i
                and ep["length"] == n
                and ep["dataset_from_index"] == offset
                and ep["dataset_to_index"] == offset + n,
                i,
            )
            filename = data / info["data_path"].format(
                chunk_index=ep["data/chunk_index"], file_index=ep["data/file_index"]
            )
            if filename != previous:
                table = pq.read_table(filename)
                start = 0
                previous = filename
            rows = table.slice(start, n)
            start += n
            idx = np.arange(n)
            require(
                np.array_equal(rows["index"].to_numpy(), idx + offset)
                and np.array_equal(rows["frame_index"].to_numpy(), idx)
                and np.all(rows["episode_index"].to_numpy() == i),
                i,
            )
            np.testing.assert_allclose(rows["timestamp"].to_numpy(), idx / fps, atol=5e-5, rtol=0)
            with np.load(root / "privileged" / f"{i:06d}.npz") as private:
                np.testing.assert_array_equal(private["frame_index"], idx)
                np.testing.assert_allclose(private["time"], idx / fps, atol=summary["physics_dt"] / 2 + 1e-8, rtol=0)
                states = np.array(rows["observation.state"].to_pylist(), dtype=np.float32)
                require(states.shape == (n, joints + arms) and np.isfinite(states).all(), i)
                np.testing.assert_array_equal(states[:, :joints], private["robot_qpos"].astype(np.float32))
                actions = private["expert_action"]
                motion = transfer_motion(
                    summary["mode"], record["seed"], fps, summary["task"], version=summary.get("ocbench_version", 0)
                )
                if motion:
                    actions = np.stack([motion(a) for a in actions])
                require(actions.shape == (n, 8 * arms) and np.isfinite(actions).all(), (i, "action"))
                np.testing.assert_array_equal(rows["action"].to_pylist(), actions.astype(np.float32))
            for camera in cameras:
                prefix = f"videos/{camera}/"
                video = data / info["video_path"].format(
                    video_key=camera, chunk_index=ep[prefix + "chunk_index"], file_index=ep[prefix + "file_index"]
                )
                for key, count in [("from_timestamp", videos[video]), ("to_timestamp", videos[video] + n)]:
                    require(abs(ep[prefix + key] * fps - count) < 0.5, (video, i, key))
                videos[video] += n
            offset += n
    require(offset == summary["frames"] == info["total_frames"], "total")
    for video, count in videos.items():
        with av.open(str(video)) as container:
            stream = container.streams.video[0]
            require(stream.codec_context.name == "h264" and stream.average_rate == fps, (video, "format"))
            for j, frame in zip(range(count), container.decode(video=0), strict=True):
                require((frame.width, frame.height) == (320, 240) and abs(frame.time * fps - j) < 0.5, (video, j))
    hours = offset / fps / 3600
    require(summary["successes"] == successes and summary["attempts"] == attempts, "counts")
    require(summary["success_rate"] == (successes / attempts if attempts else None), "success_rate")
    require(summary["hours"] == hours and summary["target_met"] == (hours >= summary["target_hours"]), "target")
    print(f"{offset} frames, {hours:.6f} h, {len(cameras)} cameras, target_met={hours >= summary['target_hours']}")
