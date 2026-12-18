"""Stage 0 of a new task: take in a public LeRobot v3 dataset and say what is in it.

    python -m deploybench.analysis.intake_dataset aprilrobotics/sample                  # meta files only
    python -m deploybench.analysis.intake_dataset aprilrobotics/sample --revision <sha> --list
    python -m deploybench.analysis.intake_dataset aprilrobotics/sample --files data/chunk-000/file-000.parquet
    python -m deploybench.analysis.intake_dataset aprilrobotics/sample --sheets --episodes 0,1

What it does:

- downloads the files you ask for (by default ``README.md``, ``meta/info.json``, ``meta/tasks.parquet`` and the
  episode table) from the public Hugging Face dataset with ``urllib`` (no ``huggingface_hub``), pinned to a commit:
  the revision is resolved to its SHA and written to ``datasets/<name>/REVISION`` (``<name>`` is the repo id with
  ``/`` replaced by ``_``). The ``datasets/`` folder is git-ignored; the tool refuses to write anywhere inside a git
  work tree where the target is not ignored;
- prints the licence, the number of episodes, the frame rate, the features (dtype and shape), the tasks and the
  instruction of each episode (reading parquet needs the optional ``datasets`` extra: ``pip install
  "deploybench[datasets]"``; without it only ``meta/info.json`` and the README are read);
- with ``--sheets``, downloads the videos of the chosen episodes and writes one contact sheet per episode and camera
  with ffmpeg (``--sheet-frames`` tiles) into a scratch directory (default: the system temp folder). That directory
  is NEVER inside the repository: footage and frames are never committed. Numbers and prose measured from them may be.

Record the source, its pinned revision and its licence in the task page (docs/guide/development.md#add-a-task).
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

HF = "https://huggingface.co"
DEFAULT_FILES = ("README.md", "meta/info.json", "meta/tasks.parquet")
EPISODE_TABLE = "meta/episodes/chunk-000/file-000.parquet"
_REPO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
USER_AGENT = "deploybench-intake"  # generic: no personal details go into requests


# ----------------------------------------------------------------------------- network


def _get(url: str) -> Any:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    return urllib.request.urlopen(request, timeout=60)  # noqa: S310 - fixed https host


def api_json(path: str) -> Any:
    with _get(f"{HF}/api/{path}") as response:
        return json.loads(response.read().decode())


def resolve_revision(repo: str, revision: str | None) -> tuple[str, dict]:
    """The commit SHA of ``revision`` (default branch when None) and the dataset's API record."""
    if revision and _SHA_RE.match(revision):
        record = api_json(f"datasets/{repo}/revision/{revision}")
    else:
        record = api_json(f"datasets/{repo}/revision/{revision or 'main'}")
    return record["sha"], record


def list_files(repo: str, sha: str) -> list[dict]:
    return api_json(f"datasets/{repo}/tree/{sha}?recursive=true")


def download(repo: str, sha: str, relative: str, root: Path) -> Path:
    """Fetch one file at a pinned commit into ``root`` (skipped when it is already there)."""
    if relative.startswith("/") or ".." in Path(relative).parts:
        raise ValueError(f"unsafe file name {relative!r}")
    target = root / relative
    if target.is_file() and target.stat().st_size > 0:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    try:
        with _get(f"{HF}/datasets/{repo}/resolve/{sha}/{relative}") as response, partial.open("wb") as out:
            shutil.copyfileobj(response, out)
    except urllib.error.HTTPError as err:
        partial.unlink(missing_ok=True)
        raise SystemExit(f"{relative}: HTTP {err.code} from Hugging Face") from err
    partial.replace(target)
    return target


# ----------------------------------------------------------------------------- safety


def repo_root(start: Path | None = None) -> Path | None:
    """The git work tree (or the folder with this project's pyproject.toml) that contains ``start``."""
    here = (start or Path.cwd()).resolve()
    for folder in (here, *here.parents):
        if (folder / ".git").exists() or (folder / "pyproject.toml").is_file():
            return folder
    return None


def is_git_ignored(path: Path, root: Path) -> bool:
    """True when git would ignore ``path`` (falls back to the ``.gitignore`` lines when git is unavailable)."""
    try:
        done = subprocess.run(
            ["git", "check-ignore", "-q", "--no-index", str(path)], cwd=root, capture_output=True, check=False
        )
        if done.returncode in (0, 1):
            return done.returncode == 0
    except OSError:
        pass
    relative = path.resolve().relative_to(root.resolve()).as_posix()
    lines = (
        [x.strip() for x in (root / ".gitignore").read_text().splitlines()] if (root / ".gitignore").is_file() else []
    )
    return any(
        line.rstrip("/") and relative.startswith(line.rstrip("/") + "/") for line in lines if not line.startswith("#")
    )


def check_destination(path: Path, *, must_be_ignored: bool) -> None:
    """Refuse to put footage where it could be committed."""
    root = repo_root(path if path.exists() else path.parent)
    inside = root is not None and path.resolve().is_relative_to(root.resolve())
    if not inside:
        return
    if not must_be_ignored:
        raise SystemExit(
            f"{path} is inside the repository ({root}): contact sheets go to a scratch directory outside it"
        )
    if not is_git_ignored(path, root):
        raise SystemExit(f"{path} is inside the repository and not git-ignored: use the datasets/ folder (git-ignored)")


# ----------------------------------------------------------------------------- reading


def licence_of(root: Path, record: dict | None = None) -> str:
    """The licence from the API record, else from the README front matter."""
    if record:
        card = record.get("cardData") or {}
        if card.get("license"):
            return str(card["license"])
    readme = root / "README.md"
    if readme.is_file():
        match = re.search(r"^license:\s*(\S+)", readme.read_text(errors="replace"), re.M)
        if match:
            return match.group(1)
    return "unknown"


def read_info(root: Path) -> dict:
    return json.loads((root / "meta/info.json").read_text())


def _parquet(path: Path):
    try:
        import pyarrow.parquet as pq
    except ImportError:
        return None
    return pq.read_table(path).to_pylist()


def read_tasks(root: Path) -> list[tuple[int, str]] | None:
    """(task index, instruction) from ``meta/tasks.parquet``; None without pyarrow."""
    path = root / "meta/tasks.parquet"
    rows = _parquet(path) if path.is_file() else None
    if rows is None:
        return None
    out = []
    for i, row in enumerate(rows):
        text = (
            row.get("task") or row.get("__index_level_0__") or next((v for v in row.values() if isinstance(v, str)), "")
        )
        out.append((int(row.get("task_index", i)), str(text)))
    return out


def read_episodes(root: Path) -> list[dict] | None:
    """One dict per episode (index, length, instructions, video segments); None without pyarrow."""
    path = root / EPISODE_TABLE
    rows = _parquet(path) if path.is_file() else None
    if rows is None:
        return None
    out = []
    for row in rows:
        tasks = row.get("tasks")
        out.append(
            {
                "episode_index": int(row["episode_index"]),
                "length": int(row.get("length", 0)),
                "tasks": [tasks] if isinstance(tasks, str) else list(tasks or []),
                "videos": {
                    key.split("/")[1]: {
                        "chunk": row.get(f"videos/{key.split('/')[1]}/chunk_index", 0),
                        "file": row.get(f"videos/{key.split('/')[1]}/file_index", 0),
                        "from": row.get(f"videos/{key.split('/')[1]}/from_timestamp"),
                        "to": row.get(f"videos/{key.split('/')[1]}/to_timestamp"),
                    }
                    for key in row
                    if key.startswith("videos/") and key.endswith("/chunk_index")
                },
            }
        )
    return out


def _recorded_revision(root: Path) -> str:
    path = root / "REVISION"
    return path.read_text().strip() if path.is_file() else "unknown"


def describe(root: Path, record: dict | None = None, sha: str | None = None) -> str:
    """The intake report: licence, episodes, fps, features, tasks and the instruction of each episode."""
    info = read_info(root)
    lines = [
        f"revision   {sha or _recorded_revision(root)}",
        f"licence    {licence_of(root, record)}",
        f"format     {info.get('codebase_version', '?')}",
        f"episodes   {info.get('total_episodes', '?')}  (frames {info.get('total_frames', '?')})",
        f"fps        {info.get('fps', '?')}",
        "features",
    ]
    for key, feature in sorted(info.get("features", {}).items()):
        lines.append(f"  {key:34s} {str(feature.get('dtype')):8s} {tuple(feature.get('shape', ()))}")
    tasks = read_tasks(root)
    episodes = read_episodes(root)
    if tasks is None or episodes is None:
        lines.append('tasks      (install the extra to read them: pip install "deploybench[datasets]")')
        return "\n".join(lines)
    lines.append("tasks")
    lines += [f"  {i}: {text}" for i, text in tasks]
    lines.append("instruction per episode")
    fps = float(info.get("fps") or 30)
    for e in episodes:
        lines.append(f"  episode {e['episode_index']:4d}  {e['length'] / fps:7.1f} s  {'; '.join(e['tasks']) or '-'}")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- contact sheets


def contact_sheet(video: Path, out: Path, *, start: float, duration: float, frames: int, columns: int = 6) -> Path:
    """One JPEG of ``frames`` evenly spaced stills of a video segment, tiled, via ffmpeg."""
    if shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg is needed for contact sheets (apt install ffmpeg)")
    rows = -(-frames // columns)
    rate = frames / max(duration, 1e-3)
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-ss", f"{start:.3f}", "-t", f"{duration:.3f}", "-i", str(video),
        "-vf", f"fps={rate:.5f},scale=320:-2,tile={columns}x{rows}", "-frames:v", "1", str(out),
    ]  # fmt: skip
    subprocess.run(command, check=True)
    return out


def make_sheets(repo: str, sha: str, root: Path, sheet_dir: Path, episodes: list[int], frames: int) -> list[Path]:
    info = read_info(root)
    table = read_episodes(root)
    if table is None:
        raise SystemExit('contact sheets need the episode table: pip install "deploybench[datasets]"')
    template = info.get("video_path", "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4")
    sheet_dir.mkdir(parents=True, exist_ok=True)
    out = []
    by_index = {e["episode_index"]: e for e in table}
    for index in episodes:
        episode = by_index[index]
        for key, seg in episode["videos"].items():
            relative = template.format(video_key=key, chunk_index=int(seg["chunk"]), file_index=int(seg["file"]))
            video = download(repo, sha, relative, root)
            start = float(seg["from"] or 0.0)
            duration = float(seg["to"] - seg["from"]) if seg["to"] is not None else episode["length"] / info["fps"]
            name = f"{root.name}_ep{index:04d}_{key.replace('.', '_')}.jpg"
            out.append(contact_sheet(video, sheet_dir / name, start=start, duration=duration, frames=frames))
    return out


# ----------------------------------------------------------------------------- command line


def default_sheet_dir() -> Path:
    return Path(tempfile.gettempdir()) / "deploybench-contact-sheets"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("repo_id", help="public Hugging Face dataset, e.g. aprilrobotics/sample")
    parser.add_argument("--revision", help="commit SHA, branch or tag (resolved to a SHA and recorded)")
    parser.add_argument("--files", nargs="*", default=[], help="more files of the dataset to download")
    parser.add_argument("--list", action="store_true", help="list the files of the dataset at the revision")
    parser.add_argument("--root", type=Path, default=Path("datasets"), help="folder that receives datasets/<name>")
    parser.add_argument(
        "--sheets", action="store_true", help="download the videos of --episodes and write contact sheets"
    )
    parser.add_argument("--episodes", default="0", help="comma-separated episode indices for --sheets")
    parser.add_argument(
        "--sheet-dir", type=Path, default=None, help="scratch directory for the sheets (outside the repo)"
    )
    parser.add_argument("--sheet-frames", type=int, default=24)
    args = parser.parse_args(argv)
    if not _REPO_RE.match(args.repo_id):
        raise SystemExit(f"{args.repo_id!r} does not look like <owner>/<dataset>")

    sha, record = resolve_revision(args.repo_id, args.revision)
    if args.list:
        for entry in list_files(args.repo_id, sha):
            if entry.get("type") == "file":
                print(f"{entry.get('size', 0):>12d}  {entry['path']}")
        return 0
    root = args.root / args.repo_id.replace("/", "_")
    check_destination(root, must_be_ignored=True)
    root.mkdir(parents=True, exist_ok=True)
    (root / "REVISION").write_text(sha + "\n")
    wanted = [*DEFAULT_FILES, EPISODE_TABLE, *args.files]
    for relative in dict.fromkeys(wanted):
        try:
            download(args.repo_id, sha, relative, root)
        except SystemExit as err:
            if relative in args.files:
                raise
            print(f"(optional file not downloaded: {err})", file=sys.stderr)
    print(describe(root, record, sha))
    if args.sheets:
        sheet_dir = args.sheet_dir or default_sheet_dir()
        check_destination(sheet_dir, must_be_ignored=False)
        episodes = [int(x) for x in args.episodes.split(",") if x.strip()]
        for path in make_sheets(args.repo_id, sha, root, sheet_dir, episodes, args.sheet_frames):
            print(f"contact sheet: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
