"""Offline YAM overview and recording export."""

import filecmp
import json
import math
import shutil
import sys
from collections import Counter
from datetime import date
from html import escape
from pathlib import Path

from deploybench.evaluation.design import SEEDS, TASKS, preview_rules, preview_seconds
from deploybench.evaluation.meter import charges

from . import copy_assets
from .replays import viewer

# Preserve the original provider marks across all views.
BRANDS = {
    "gpt-6.3-astra": ("GPT-6.3 Astra", "OpenAI", "#000000", "openai.png"),
    "claude-opus-5.5": ("Opus 5.5", "Anthropic", "#d97757", "anthropic.png"),
    "claude-opus-5.6": ("Opus 5.6", "Anthropic", "#d97757", "anthropic.png"),
    "claude-fable-5.2": ("Fable 5.2", "Anthropic", "#d97757", "anthropic.png"),
    "gemini-4-neon": ("Gemini 4 Neon", "Google", "#4285f4", "google.png"),
    "grok-4.7": ("Grok 4.7", "SpaceXSI", "#000000", "spacexsi.png"),
    "dream-1": ("Dream-1", "Dream Labs", "#20242c", "dream-labs.png"),
    "g0.5": ("G0.5", "Galaxea", "#ff5a00", "galaxea.png"),
    "gr00t-n1.7": ("GR00T N1.7", "NVIDIA", "#76b900", "nvidia.png"),
    "lingbot-vla-v2-6b": ("LingBot VLA v2", "Robbyant", "#555fff", "robbyant.webp"),
    "molmoact2": ("MolmoAct2", "Ai2", "#f0529c", "ai2.png"),
    "pi0.5": ("π0.5", "Physical Intelligence", "#000000", "physical-intelligence.webp"),
}


# Public announcements of the base models, independent of YAM fine-tunes.
ANNOUNCED = {
    "gpt-6.3-astra": ("2026-12-11", "https://openai.com/index/introducing-gpt-6-3-astra/"),
    "gemini-4-neon": (
        "2026-11-18",
        "https://blog.google/innovation-and-ai/models-and-research/gemini-models/introducing-gemini-4-neon/",
    ),
    "dream-1": ("2026-10-19", "https://dreamlabs.ai/research/dream-1/"),
    "claude-fable-5.2": ("2026-11-09", "https://www.anthropic.com/claude/fable"),
    "grok-4.7": ("2026-09-21", "https://x.ai/news/grok-4-7"),
    "claude-opus-5.5": ("2026-09-22", "https://www.anthropic.com/claude/opus"),
    "claude-opus-5.6": ("2026-12-21", "https://www.anthropic.com/claude-opus-5-6-and-sonnet-5-6"),
    "lingbot-vla-v2-6b": ("2026-07-08", "https://github.com/robbyant/lingbot-vla-v2"),
    "g0.5": ("2026-06-01", "https://github.com/OpenGalaxea/GalaxeaVLA"),
    "molmoact2": ("2026-05-05", "https://github.com/allenai/molmoact2"),
    "gr00t-n1.7": (
        "2026-03-16",
        "https://nvidianews.nvidia.com/news/nvidia-and-global-robotics-leaders-take-physical-ai-to-the-real-world",
    ),
    "pi0.5": ("2025-04-22", "https://www.pi.website/blog/pi05"),
}


# Exact weights of the scored runs, as recorded in their manifests, and who released them.
CHECKPOINTS = {
    "gpt-6.3-astra": ("gpt-6.3-astra", "Official, API"),
    "gemini-4-neon": ("google/gemini-4-neon", "Official, API"),
    "claude-fable-5.2": ("claude-fable-5-2", "Official, API"),
    "claude-opus-5.5": ("claude-opus-5-5", "Official, API"),
    "claude-opus-5.6": ("claude-opus-5-6", "Official, API"),
    "grok-4.7": ("x-ai/grok-4.7", "Official, API"),
    "dream-1": ("dreamlabs/dream-1-beta", "Official, API"),
    "molmoact2": ("RoboColosseum/yam-molmoact2", "Official, copy of the Ai2 weights"),
    "lingbot-vla-v2-6b": ("RoboColosseum/yam-lingbot-vla-v2", "Community"),
    "g0.5": ("RoboColosseum/yam-g0.5", "Community"),
    "gr00t-n1.7": ("RoboColosseum/yam-gr00t-n1.7", "Community"),
    "pi0.5": ("RoboColosseum/yam-pi0.5", "Community"),
}


# Billions of parameters. Open policies are counted from the tensor shapes in the weight files we ran.
# Never add rumours: a model without a stated figure has no number here.
PARAMETERS = {
    "lingbot-vla-v2-6b": 6.376,
    "molmoact2": 5.442,
    "pi0.5": 4.143,  # Includes a stored copy of the 0.527B token embedding.
    "gr00t-n1.7": 3.144,
    "g0.5": 2.860,
    "grok-4.7": 2100,
}
SIZE_NOTES = {
    "grok-4.7": (
        "2.1T, stated by Elon Musk on X "
        '(<a href="https://finance.biggo.com/news/cdeb763e-3e82-4f0b-82bd-4f473881bf08">news report</a>)'
    ),
    "gpt-6.3-astra": (
        'Not disclosed. Last official size: <a href="https://arxiv.org/abs/2005.14165">GPT-3, 175B</a> in 2020'
    ),
    "gemini-4-neon": (
        'Not disclosed. Last official size: <a href="https://arxiv.org/abs/2204.02311">PaLM, 540B</a> in 2022'
    ),
    "claude-fable-5.2": "Not disclosed",
    "claude-opus-5.5": "Not disclosed",
    "claude-opus-5.6": "Not disclosed",
    "dream-1": (
        "Not disclosed. Earlier model from its team: "
        '<a href="https://arxiv.org/abs/2602.15922">DreamZero, 14B</a> in 2026'
    ),
}
# Our own guess of the order of magnitude. The chart shades the whole range from 1T to 10T.
TRILLIONS = {"gpt-6.3-astra", "gemini-4-neon", "claude-fable-5.2", "claude-opus-5.5"}


def _best_first(rows):
    """Order by completion. Equal results show the newest model first."""
    return sorted(_newest_first(rows), key=lambda r: -round(r["cr"], 6))


def _newest_first(rows):
    return sorted(rows, key=lambda r: ANNOUNCED.get(r["model"], ("", ""))[0], reverse=True)


def _label(key):
    return escape(BRANDS[key][0] if key in BRANDS else key)


def _bar(row, prefix):
    key = row["model"]
    _, company, color, icon = BRANDS.get(key, (key, "", "#08685e", None))
    logo = f'<img src="{prefix}logos/{icon}" width="32" height="32" alt="">' if icon else ""
    stamp, url = ANNOUNCED.get(key, ("", ""))
    when = "Date unavailable"
    if stamp:
        label = date.fromisoformat(stamp).strftime("%d %b %Y")
        when = f'<a href="{url}"><time datetime="{stamp}">{label}</time></a>'
    value = row["cr"]
    return (
        f'<div class="yam-col" style="--ink-bar:{color};--level:{min(value, 100):.6f}%">'
        f'<div class="yam-well"><b>{_percent(value)}</b><i></i></div>'
        f"{logo}<strong>{_label(key)}</strong><small>{escape(company)}</small>{when}</div>"
    )


def _percent(value):
    return f"{value:.1f}".removesuffix(".0") + "%"


def _failures(episodes):
    """Count irreversible stops. They end an episode early, so its time looks short."""
    return Counter((r["model"], r["task"]) for r in episodes if r["stop_reason"] == "irreversible" and not r["success"])


def _early(count):
    return f"{count} ended early" if count else ""


def _times(models, cells, ratios):
    """One bar per model on a fixed 0 to 10x axis. The part beyond 1x is the extra time."""
    medians = preview_rules()["expert_median_s"]
    rows = [("expert", "Expert", 1, sum(medians[task] for task in TASKS) / len(TASKS))]
    for row in models:
        key = row["model"]
        mean = sum(ratios[key, task] for task in TASKS) / len(TASKS)
        rows.append((key, _label(key), mean, sum(cells[key, task]["mean_sim_s"] for task in TASKS) / len(TASKS)))
    bars = "\n".join(
        f'<li{" class=yam-expert" if key == "expert" else ""} style="--x:{min(mean, 10):.4f}"><strong>{label}</strong>'
        f'<div class="yam-lane{" yam-long" if mean > 6 else ""}"><i></i>{"<s></s>" if mean > 1 else ""}'
        f"<span><b>{mean:.2f}×</b> <em>{seconds:.0f} s</em></span></div></li>"
        for key, label, mean, seconds in rows
    )
    ticks = "".join(f'<i style="--x:{n}"><em>{n}{"×" if n else ""}</em></i>' for n in range(0, 11, 2))
    return f"""<div class="yam-times">
<div class="yam-grid" aria-hidden="true">{ticks}<b>Expert 1×</b><span>Time limit</span></div>
<ul>{bars}</ul></div>"""


def _matrix(models, cells, *, ratios=None, failures=None):
    """Completion cells filled in proportion, or the time detail when ratios are given."""
    medians = preview_rules()["expert_median_s"]
    headers = ["Artichoke loading", "Box packing", "Screw sorting", "Camshaft tending", "Box folding"]
    out = ['<div class="yam-scroll"><table><thead><tr><th scope="col">Model</th>']
    for task, label in zip(TASKS, headers, strict=True):
        ref = (
            f"<small>Expert {medians[task]:.0f} s</small><small>Time limit {preview_seconds(task):.0f} s</small>"
            if ratios
            else ""
        )
        out.append(f'<th scope="col">{label}{ref}</th>')
    out.append("</tr></thead><tbody>")
    for row in models:
        key = row["model"]
        out.append(f'<tr><th scope="row">{_label(key)}</th>')
        for task in TASKS:
            cell = cells[key, task]
            if ratios:
                value, early = ratios[key, task], _early(failures[key, task])
                note = f"<small>{early}</small>" if early else ""
                out.append(
                    f'<td class="yam-time" style="--x:{min(value, 10):.4f}">{value:.2f}×<small>{cell["mean_sim_s"]:.0f} s</small>{note}</td>'
                )
            else:
                value = cell["cr"]
                empty = "" if value else " yam-none"
                out.append(
                    f'<td class="yam-share{empty}" style="--level:{min(value, 100):.3f}%">{_percent(value)}</td>'
                )
        out.append("</tr>")
    return "\n".join(out) + "</tbody></table></div>"


def _versions(models):
    """Say which models did not come from the company in the chart."""
    names = [_label(r["model"]) for r in models if CHECKPOINTS.get(r["model"], ("", ""))[1] == "Community"]
    if not names:
        return ""
    names = " and ".join(filter(None, [", ".join(names[:-1]), names[-1]]))
    return (
        f'<p class="yam-local"><b>Model versions.</b> For {names} we used community versions '
        "fine-tuned for YAM arms. "
        "The other models ran as their companies released them.</p>\n"
    )


def _checkpoints(models):
    """List the exact scored checkpoints, after the results."""
    known = [r["model"] for r in models if r["model"] in CHECKPOINTS]
    if not known:
        return ""
    rows = []
    for m in known:
        name, source = CHECKPOINTS[m]
        local = "API" not in source
        size = SIZE_NOTES.get(m) or f"{PARAMETERS[m]:.1f}B"
        # The link gives the full repository; the text leaves out its owner.
        code = f"<code>{escape(name.split('/')[-1] if local else name)}</code>"
        if local:
            code = f'<a href="https://huggingface.co/{escape(name)}">{code}</a>'
        rows.append(f'<tr><th scope="row">{_label(m)}</th><td>{code}</td><td>{escape(source)}</td><td>{size}</td></tr>')
    body = "\n".join(rows)
    return f"""<details id="checkpoints"><summary>Checkpoints used</summary>
<div class="yam-scroll"><table class="yam-ckpt yam-wide"><thead><tr><th scope="col">Model</th><th scope="col">Checkpoint</th><th scope="col">Version</th><th scope="col">Size</th></tr></thead>
<tbody>{body}</tbody></table></div>
<p class="yam-local">We counted the sizes in B from the weights we ran.</p>
</details>
"""


def _costs(models, costs):
    """API models only. `costs` maps each one to its priced requests in USD and its simulated seconds."""
    api = [r for r in models if r["model"] in costs]
    if not api:
        return ""
    local = len(api) < len(models)
    minutes = sorted(round(costs[r["model"]][1] / 60) for r in api)
    span = f"{minutes[0]} to {minutes[-1]}"
    rates = {key: usd / seconds * 3600 for key, (usd, seconds) in costs.items()}
    api.sort(key=lambda r: rates[r["model"]])
    limit = 25 * max(1, math.ceil(max(rates.values()) / 25))
    ticks = "".join(
        f'<i style="--x:{n / limit * 10:g}"><em>{"US$" if n else ""}{n}</em></i>' for n in range(0, limit + 1, 25)
    )
    rows = "\n".join(
        f'<li style="--x:{rates[r["model"]] / limit * 10:.4f}"><strong>{_label(r["model"])}</strong>'
        f'<div class="yam-lane{" yam-long" if rates[r["model"]] > 0.6 * limit else ""}"><i></i>'
        f"<span><b>US${rates[r['model']]:.0f}</b></span></div>"
        f'<b class="yam-done">{_percent(r["cr"])}<small> completed</small></b></li>'
        for r in api
    )
    note = " Models that ran on a local GPU have no API price, so they are not shown." if local else ""
    return f"""<h3>API cost per hour of robot work<sup>*</sup></h3>
<p>API cost (USD), scaled to one hour of simulated robot work. Cheapest first.
The column on the right shows how much of the work each model completed.</p>
<div class="yam-times yam-cost">
<div class="yam-grid" aria-hidden="true">{ticks}<span>← Cheaper</span></div>
<ul>{rows}</ul></div>
<p class="yam-note">* Each model worked for {span} minutes in total, not a full hour. We divide its cost by that time.
The clock pauses while a model thinks.{note}</p>
"""


def _sizes(models):
    """Place each model on a scale of powers of ten, in the order of the first chart."""
    known = [r["model"] for r in models if r["model"] in PARAMETERS or r["model"] in SIZE_NOTES]
    if not known:
        return ""
    # Every grid line is ten times the previous one, from 1B to 10T.
    ticks = "".join(
        f'<i style="--x:{n * 2.5:g}"><em>{s}</em></i>' for n, s in enumerate(("1B", "10B", "100B", "1T", "10T"))
    )
    marks = []
    for m in known:
        size = PARAMETERS.get(m)
        if size is None:
            text = "Likely trillions" if m in TRILLIONS else "Not disclosed"
            mark = f'<u></u><span class="yam-guess">{text}</span>' if m in TRILLIONS else f"<span>{text}</span>"
        else:
            text = f"{size / 1000:.1f}T" if size >= 1000 else f"{size:.1f}B"
            mark = f'<i style="--x:{math.log10(size) * 2.5:.4f}"></i><span><b>{text}</b></span>'
        marks.append(f'<li><strong>{_label(m)}</strong><div class="yam-lane">{mark}</div></li>')
    chart = "\n".join(marks)
    return f"""<h3>Model size</h3>
<p>Number of parameters, the values a model learns during training. B means billion and T means trillion.
Each vertical line is 10 times larger than the one before.</p>
<div class="yam-times yam-size">
<div class="yam-grid" aria-hidden="true">{ticks}<span>Larger models →</span></div>
<ul>{chart}</ul></div>
"""


def overview(table, tasks, episodes, prefix="", costs=None, replays=""):
    """The scores come first. The optional viewer goes between them and the other charts."""
    models = _best_first(r for r in table if r["status"] == "complete")
    if not models:
        return ""
    cells = {(r["model"], r["task"]): r for r in tasks}
    medians = preview_rules()["expert_median_s"]
    shown = {r["model"] for r in models}
    ratios = {(m, t): cells[m, t]["mean_sim_s"] / medians[t] for m in shown for t in TASKS}
    episodes = [r for r in episodes if r["model"] in shown]
    failures = _failures(episodes)
    unfinished = "" if any(r["success"] for r in episodes) else " No model finished a full order."
    hint = early_note = ""
    if early := sum(failures.values()):
        hint = "\nA short bar is not always good: some episodes ended early because of a mistake."
        where = ", all in box folding," if {task for _, task in failures} == {"BoxFolding-v0"} else ""
        early_note = (
            f"\n{early} of {len(episodes)} episodes ended early{where} after a mistake that could not be fixed."
        )
    ticks = "".join(f'<span style="bottom:{n}%"><em>{n}%</em></span>' for n in range(0, 101, 25))
    bars = "\n".join(_bar(row, prefix) for row in models)
    viewer_break = f'</div>\n{replays}\n<div class="yam-overview yam-more">\n' if replays else ""
    return f"""<div class="yam-overview">
<h3>Overall completion</h3>
<p>A composite score across five factory tasks: loading, packing, sorting, machine tending and folding.
It measures how much of each work order a model completes with two robot arms. Each task counts equally.{unfinished} Best result first.</p>
<div class="yam-scroll"><div class="yam-bars" style="--count:{len(models)}">
<div class="yam-axis">{ticks}</div>{bars}</div></div>
{_versions(models)}<h3>Performance by task</h3>
<p>Average share of the order completed over three attempts. A full green cell means 100%.</p>
{_matrix(models, cells)}
{viewer_break}{_costs(models, costs or {})}<h3>Time relative to expert</h3>
<p>Average time of each model compared with the expert<sup>*</sup>. For example, 3× means three times as long as the expert.{hint}</p>
{_times(models, cells, ratios)}
<details><summary>Times by task</summary>
<p>Average time for each task. A model that makes no progress is stopped at 3×, and every episode stops at 10×.{early_note}</p>
{_matrix(models, cells, ratios=ratios, failures=failures)}
</details>
<p class="yam-note">* <b>What is the expert?</b> A program we wrote for each task. It reads object positions directly from the simulator,
which the models cannot do. It completes the full order in all three attempts. Its typical time is 1×.</p>
{_sizes(models)}{_checkpoints(models)}</div>"""


def _export_replays(report, output, results):
    """Stage only matched MP4s and public measurements, never raw episode folders."""
    trials = []
    labels = {}
    exports = {}
    for result in results:
        model = result["summary"]["model"]
        labels[model] = BRANDS[model][0] if model in BRANDS else model
        references = {(r["task"], r["seed"]): r for r in result["expert"]}
        expected = {(task, seed) for task in TASKS for seed in SEEDS}
        for row in result["episodes"]:
            key = row["task"], row["seed"]
            expected.remove(key)
            ref = references[key]
            if row["scene_hash"] != ref["scene_hash"] or not ref["success"]:
                raise ValueError("Replay reference mismatch")
            trial = {
                k: row[k]
                for k in (
                    "model",
                    "task",
                    "seed",
                    "stop_reason",
                    "useful",
                    "target",
                    "actual_s",
                )
            }
            for field, owner, episode in (("video", model, row), ("expert_video", "expert", ref)):
                src = (report / model / episode["video"]).resolve(strict=True)
                if src.name != "video.mp4" or Path(owner).name != owner or owner in ("", ".", ".."):
                    raise ValueError("Invalid replay path")
                path = f"replays/{owner}/{key[0][:-3]}-{key[1]}.mp4"
                if exports.setdefault(path, src) != src:
                    raise ValueError("Conflicting reference recordings")
                trial[field] = path
            trials.append(trial)
        if expected:
            raise ValueError("Missing replay episodes")
    for path, src in exports.items():
        dest = output / path
        if dest.exists():
            if not filecmp.cmp(src, dest, shallow=False):
                raise FileExistsError(f"Refusing to replace a different recording: {dest}")
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_suffix(".part")
        shutil.copyfile(src, part)
        part.replace(dest)
    return viewer(trials, labels=labels, public=True)


def _api_costs(report, results):
    """Sum priced requests of the scored attempts. A failed request has no price."""
    costs = {}
    for result in results:
        model = result["summary"]["model"]
        if result["summary"]["adapter"] in ("yam-act", "praxis"):
            continue
        calls = []
        for row in result["episodes"]:
            folder = (report / model / row["video"]).parent.resolve(strict=True)
            calls += charges(folder / "calls.jsonl")
        if not calls:
            raise ValueError(f"Missing API requests for {model}")
        costs[model] = math.fsum(c.get("usd") or 0 for c in calls), math.fsum(r["actual_s"] for r in result["episodes"])
    return costs


def export_recordings(report: Path) -> Path:
    """Collect matched videos and a standalone viewer under the local runs directory."""
    from .views import _page

    output = Path("runs/recordings")
    data = json.loads((report / "leaderboard.json").read_text())
    table = data["rows"]
    if data["version"] != "deploybench.yam/9" or not table or any(r["status"] != "complete" for r in table):
        raise ValueError("Expected complete YAM v9 MuJoCo results")
    tasks = []
    results = []
    for row in _best_first(table):
        result = json.loads((report / row["model"] / "results.json").read_text())
        if result["summary"] != row:
            raise ValueError("Inconsistent report summary")
        tasks.extend(result["tasks"])
        results.append(result)
    episodes = [e for r in results for e in r["episodes"]]
    costs = _api_costs(report, results)
    replays = _export_replays(report, output, results)
    content = overview(table, tasks, episodes, costs=costs, replays=replays)
    copy_assets(output)
    index = output / "overview.html"
    _page(index, data["version"], "Recorded episodes", content, overview_page=True)
    return index


if __name__ == "__main__":
    print(export_recordings(Path(sys.argv[1])))
