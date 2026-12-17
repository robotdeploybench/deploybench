"""Reject local-only files and broken local documentation links in a checkout."""

import re
import subprocess
from pathlib import Path
from urllib.parse import unquote

tracked = set(subprocess.check_output(["git", "ls-files", "-z"], text=True).rstrip("\0").split("\0"))
private_dirs = ("runs/", "datasets/", "paper/", "cad_references/", "tools/trailer/", ".local-notes/")
private_types = {
    ".mp4",
    ".mov",
    ".m4v",
    ".webm",
    ".mkv",
    ".avi",
    ".wav",
    ".mp3",
    ".m4a",
    ".aep",
    ".prproj",
    ".drp",
    ".pem",
    ".key",
    ".p12",
    ".ckpt",
    ".pth",
    ".safetensors",
    ".hdf5",
}
errors = []
root = Path.cwd()
targets = {root / name for name in tracked}
targets.update(parent for name in tracked for parent in (root / name).parents if parent.is_relative_to(root))
github = "https://github.com/robotdeploybench/deploybench/blob/main/"
links = 0
for name in sorted(tracked):
    path = Path(name)
    env = path.name == ".env" or (path.name.startswith(".env.") and name != ".env.example")
    if env or name == "PLAN.md" or name.startswith(private_dirs) or path.suffix.lower() in private_types:
        errors.append(f"Local file in Git: {name}")
    if path.suffix != ".md" and name != "docs/index.html":
        continue
    source = path.read_text()
    urls = re.findall(r"\]\(([^\s)]+)\)", source)
    if name == "docs/index.html":
        urls += re.findall(r'href="(' + re.escape(github) + r'[^"]+)"', source)
    for url in urls:
        base = path.parent
        if url.startswith(github):
            url = url.removeprefix(github)
            base = root
        elif ":" in url:
            continue
        target, _, anchor = unquote(url).partition("#")
        file = (base / target if target else path).resolve()
        links += 1
        if file not in targets:
            errors.append(f"{name}: untracked link target {url}")
        elif anchor and file.suffix == ".md":
            headings = re.findall(r"^#+ (.+)", file.read_text(), re.MULTILINE)
            if anchor not in {re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-") for h in headings}:
                errors.append(f"{name}: missing heading {url}")
if errors:
    raise SystemExit("\n".join(errors))
print(f"Checked {len(tracked)} tracked files and {links} local links")
