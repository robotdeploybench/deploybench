"""Publish only complete episodes. Never append to a half-written Parquet or MP4."""

import errno
import json
import os
import shutil
from contextlib import contextmanager
from pathlib import Path

from . import ROBOT


def _matches(path, config):
    saved = json.loads(path.read_text())
    if "robot" in config:
        saved.setdefault("robot", ROBOT)  # Original collections only supported YAM.
    return saved == config


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, default=lambda x: x.tolist()) + "\n")
    tmp.replace(path)


@contextmanager
def workspace(root, config):
    """Lock one task, then either resume a matching run or start an empty one."""
    import fcntl

    root.parent.mkdir(parents=True, exist_ok=True)
    work = root.with_name(f".{root.name}.inprogress")
    with root.with_name(f".{root.name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if root.exists():
            if not (root / "run.json").is_file() or not _matches(root / "run.json", config):
                raise FileExistsError(f"Different or unknown run at {root}")
            summary = json.loads((root / "summary.json").read_text())
            print("Already finalized", root, summary, flush=True)
            yield None
            return
        work.mkdir(exist_ok=True)
        marker = work / "run.json"
        if marker.exists():
            if not _matches(marker, config):
                raise ValueError(f"Cannot resume with different settings at {work}")
        elif any(p.name != "run.tmp" for p in work.iterdir()):
            raise FileExistsError(work)
        else:
            write_json(marker, config)
        yield work
        (work / "final").rename(root)
        shutil.rmtree(work)


@contextmanager
def staging(path, *, partial=".partial"):
    """An interrupted attempt is disposable until renamed into its numeric slot."""
    tmp = path.with_name(partial)
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir()
    yield tmp
    tmp.rename(path)


def assemble(work: Path, final: Path, records, cameras):
    """Combine one-episode v3 shards without decoding or recompressing their videos."""
    from lerobot.datasets.utils import load_stats

    info = json.loads((work / "000000/lerobot/meta/info.json").read_text())

    def checkpoints():
        for i in range(len(records)):
            part = work / f"{i:06d}"
            src = part / "lerobot"
            episodes = _episodes(src, info, cameras)
            found = next(episodes, None)
            if found is None or next(episodes, None) is not None:
                raise ValueError(f"Invalid checkpoint at {part}")
            yield (*found, load_stats(src), part / "privileged/000000.npz")

    _write(final, info, work / "000000/lerobot/meta/tasks.parquet", checkpoints(), records, cameras)


def join(roots, final: Path, records, cameras):
    """Append the episodes of finished datasets, in order, with new global indices."""
    import numpy as np

    def finished():
        for root in roots:
            src = root / "lerobot"
            info = json.loads((src / "meta/info.json").read_text())
            for j, (table, meta, videos) in enumerate(_episodes(src, info, cameras)):
                first = meta["dataset_from_index"]
                for key, shift in (("index", -first), ("episode_index", -j)):
                    table = _shift(table, key, shift)
                meta["dataset_from_index"], meta["dataset_to_index"] = 0, meta["dataset_to_index"] - first
                stats = {}
                for name, value in meta.items():
                    if name.startswith("stats/"):
                        _, key, stat = name.split("/")
                        shift = {"index": first, "episode_index": j}.get(key, 0) if stat not in ("std", "count") else 0
                        stats.setdefault(key, {})[stat] = np.array(value) - shift
                yield table, meta, videos, stats, root / "privileged" / f"{j:06d}.npz"

    meta = roots[0] / "lerobot/meta"
    _write(final, json.loads((meta / "info.json").read_text()), meta / "tasks.parquet", finished(), records, cameras)


def _episodes(src, info, cameras):
    """Read each episode table on demand, in index order, while merging a LeRobot v3 tree."""
    import pyarrow.parquet as pq

    for meta in pq.read_table(src / "meta/episodes").sort_by("episode_index").to_pylist():
        data = src / info["data_path"].format(chunk_index=meta["data/chunk_index"], file_index=meta["data/file_index"])
        videos = {}
        for key in cameras:
            place = {k: meta[f"videos/{key}/{k}"] for k in ("chunk_index", "file_index")}
            videos[key] = src / info["video_path"].format(video_key=key, **place)
        yield pq.read_table(data), meta, videos


def _place(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, target)
    except OSError as exc:
        if exc.errno != errno.EXDEV:
            raise
        shutil.copyfile(source, target)


def _write(final, info, tasks, sources, records, cameras):
    """Write zero-based episodes as one dataset. Each keeps its own Parquet and video files."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from lerobot.datasets.compute_stats import aggregate_stats
    from lerobot.datasets.utils import DEFAULT_EPISODES_PATH, write_info, write_stats

    dest = final / "lerobot"
    (dest / "meta").mkdir(parents=True)
    (final / "privileged").mkdir()
    shutil.copyfile(tasks, dest / "meta/tasks.parquet")
    stats = []
    offset = 0
    meta_file = dest / DEFAULT_EPISODES_PATH.format(chunk_index=0, file_index=0)
    meta_file.parent.mkdir(parents=True)
    episodes = []
    for i, (record, source) in enumerate(zip(records, sources, strict=True)):
        table, meta, videos, ep_stats, private = source
        n = record["frames"]
        chunk, file = divmod(i, info["chunks_size"])
        location = dict(chunk_index=chunk, file_index=file)
        if len(table) != n or meta["length"] != n:
            raise ValueError(f"Invalid episode {i} with seed {record['seed']}")
        for key, shift in (("index", offset), ("episode_index", i)):
            table = _shift(table, key, shift)
            for stat, value in ep_stats[key].items():
                if stat not in ("std", "count"):
                    ep_stats[key][stat] = value + shift
                    name = f"stats/{key}/{stat}"
                    meta[name] = ep_stats[key][stat].tolist()
        stats.append(ep_stats)
        meta["episode_index"] = i
        for key in ("dataset_from_index", "dataset_to_index"):
            meta[key] += offset
        for prefix in ["data", *(f"videos/{key}" for key in cameras)]:
            for key, shift in location.items():
                meta[f"{prefix}/{key}"] = shift
        episodes.append(meta)
        data_file = dest / info["data_path"].format(**location)
        data_file.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, data_file)
        for key, video in videos.items():
            _place(video, dest / info["video_path"].format(video_key=key, **location))
        _place(private, final / "privileged" / f"{i:06d}.npz")
        offset += n
    pq.write_table(pa.Table.from_pylist(episodes), meta_file)
    info.update(total_frames=offset, total_episodes=len(records), splits={"train": f"0:{len(records)}"})
    write_info(info, dest)
    write_stats(aggregate_stats(stats), dest)


def _shift(table, name, amount):
    import pyarrow.compute as pc

    idx = table.schema.get_field_index(name)
    return table.set_column(idx, table.schema.field(idx), pc.add(table[name], amount))
