"""Dependency-free HTML charts, machine-readable tables and local evidence links."""

import csv
import math
import shutil
from html import escape
from pathlib import Path

from deploybench.experiments import _atomic

from .design import SEEDS, TASKS
from .export import metrics
from .overview import ANNOUNCED, BRANDS, HERE, overview
from .replays import viewer

STYLE = """<style>
:root{--accent:#08685e}
*{box-sizing:border-box}body{margin:0 auto;max-width:1060px;padding:32px 20px 64px;font:15px/1.55 system-ui;color:#172c38;background:white}
h1,h2{line-height:1.2;letter-spacing:-.035em}h1{margin:8px 0 12px;font-size:clamp(25px,4vw,40px)}
h2{margin:36px 0 12px;font-size:21px}a{color:var(--accent);text-underline-offset:3px}p,small{color:#526572}
header{font-size:12px;font-weight:700;letter-spacing:.11em;color:var(--accent)}
.scroll{overflow:auto}table{border-collapse:collapse;width:100%;white-space:nowrap;font-variant-numeric:tabular-nums}
td,th{padding:10px 12px;border-bottom:1px solid #d9e4e7;text-align:right}td:first-child,th:first-child{text-align:left;padding-left:0}
th{font-size:12px;color:#405c68}tr:hover{background:#f4faf9}
.bar{display:grid;grid-template-columns:minmax(112px,26%) 1fr 68px;gap:12px;align-items:center;margin:12px 0;font-size:14px}
.bar span{overflow-wrap:anywhere}.bar b{text-align:right;font-variant-numeric:tabular-nums}
.track{background:#eaf2ef;height:14px;border-radius:3px;overflow:hidden}.track i{display:block;height:100%;background:var(--accent)}
nav{display:flex;gap:14px;flex-wrap:wrap}
select{display:block;margin-top:4px;padding:8px;font:inherit;color:inherit;border:1px solid #98b4bb;border-radius:5px;background:white}
.matrix .track{height:5px;margin-top:6px}.matrix td:last-child i{background:var(--accent)}
.matrix td:last-child,.matrix th:last-child{border-left:1px solid #cedfe2}
body{color:#171817;max-width:1200px}header{color:#555952;display:flex;align-items:center;gap:12px}
header{align-items:baseline;margin-bottom:18px;font-weight:500}
header strong{font-size:clamp(32px,3.6vw,44px);line-height:1.05;letter-spacing:-.065em;font-weight:600;color:#171817}h1{font-size:clamp(22px,2.6vw,30px)}
.comparison{margin:25px 0 36px;padding:22px;background:#f6f6f3;border:1px solid #dedfda;border-radius:13px}
.comparison h2{margin:0}.comparison select{margin:0;max-width:100%;font-size:14px;border-color:#c8cbc5}
.chart-head{display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:12px}
.plot{overflow-x:auto;padding:38px 0 12px}
.columns{position:relative;display:flex;padding-left:48px;isolation:isolate}
.gridline{position:absolute;left:48px;right:0;border-top:1px dashed #ccd0c9;z-index:-1}
.gridline small{position:absolute;right:calc(100% + 9px);transform:translateY(-55%);font:12px monospace;color:#555952}
.column{flex:1;min-width:0;text-align:center;text-decoration:none;color:#171817}
.column:hover,.column:focus-visible{background:#00000007;border-radius:5px}
.well{height:var(--height);position:relative;display:flex;align-items:flex-end;justify-content:center}
.pillar{background:var(--brand);width:59%;max-width:74px;border-radius:4px 4px 0 0}
.well b{position:absolute;bottom:calc(var(--value) + 6px);font-size:15px;font-variant-numeric:tabular-nums}
.caption{display:block;padding:13px 3px 0;font-size:14px;line-height:1.3;font-weight:650;overflow-wrap:anywhere}
.caption small{display:block;margin-top:5px;font-weight:400;font-size:12px;color:#51564e}
.caption img{display:block;margin:0 auto 8px;border-radius:7px;object-fit:contain}
.caption img[src$="physical-intelligence.webp"]{background:#000;padding:4px}
.caption img[src$="galaxea.png"]{width:46px;height:46px;margin:-7px auto 1px}
@media(max-width:560px){.comparison{padding:14px}.plot{padding-top:32px}header{flex-wrap:wrap}}
</style>"""


def _csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _fmt(x):
    return "N/A" if x is None else f"{x:.2f}"


def _chart(title, pairs):
    valid = [(key, value) for key, value in pairs if value is not None]
    if not valid:
        return ""
    limit = max(100, max(value for _, value in valid))
    parts = [f"<h2>{title}</h2>"]
    for key, value in valid:
        parts.append(
            f'<div class="bar"><span>{escape(key)}</span><div class="track"><i style="width:{100 * value / limit:.5f}%"></i></div><b>{_fmt(value)}%</b></div>'
        )
    return "".join(parts)


def _columns(pairs, unit="%"):
    valid = [(key, value) for key, value in pairs if value is not None]
    if not valid:
        return ""
    limit = (
        max(100, max(value for _, value in valid))
        if unit == "%"
        else max(4, 4 * math.ceil(max(v for _, v in valid) / 4))
    )
    parts = [f'<div class="columns" style="--height:260px;min-width:{48 + len(valid) * 115}px">']
    for step in range(5):
        parts.append(
            f'<div class="gridline" style="top:calc(var(--height)*{1 - step / 4})">'
            f"<small>{limit * step / 4:g}{unit}</small></div>"
        )
    for key, value in sorted(valid, key=lambda pair: ANNOUNCED.get(pair[0], ("", ""))[0], reverse=True):
        model, provider, color, icon = BRANDS.get(key, (key, "", "#08685e", None))
        logo = f'<img src="logos/{icon}" alt="" width="32" height="32">' if icon else ""
        stamp = ANNOUNCED.get(key, ("", ""))[0]
        parts.append(
            f'<a class="column" href="{escape(key)}/index.html" style="--brand:{color};--value:{100 * value / limit:.6f}%">'
            f'<div class="well"><div class="pillar" style="height:var(--value)"></div><b>{_fmt(value)}{unit}</b></div>'
            f'<span class="caption">{logo}{escape(model)}<small>{escape(provider)}</small><small>{stamp}</small></span></a>'
        )
    return "".join(parts) + "</div>"


def _comparison(table, tasks):
    by_task = {(r["model"], r["task"]): r for r in tasks}
    charts = {
        "Mean order completion": [(r["model"], r["cr"]) for r in table],
        "Normalized throughput": [(r["model"], r["nt"]) for r in table],
        "Order success": [(r["model"], r["tsr"]) for r in table],
    }
    for task in TASKS:
        charts[f"{task[:-3]} · completion"] = [(r["model"], by_task[r["model"], task]["cr"]) for r in table]
    charts["BoxFolding · partial progress"] = [
        (r["model"], by_task[r["model"], "BoxFolding-v0"]["task_progress"]) for r in table
    ]
    durations = {
        "Mean wall time per episode": "mean_wall_s",
        "Mean simulated time per episode": "mean_sim_s",
    }
    for label, field in durations.items():
        charts[label] = [(r["model"], r[field]) for r in table]
    choices, panels = [], []
    for label, pairs in charts.items():
        bars = _columns(pairs, " s" if label in durations else "%")
        if bars:
            choices.append(f"<option>{escape(label)}</option>")
            hidden = " hidden" if panels else ""
            panels.append(f'<div class="plot" aria-label="{escape(label)}"{hidden}>{bars}</div>')
    if not panels:
        return ""
    return (
        '<section class="comparison"><div class="chart-head"><h2>Model comparison</h2>'
        '<select aria-label="Comparison metric" id="metric">'
        + "".join(choices)
        + "</select></div>"
        + "".join(panels)
        + "<small>Newest model first · Select a model for its episodes. Missing averages are omitted.</small></section>"
        + """<script>
document.getElementById('metric').addEventListener('change', event => {
  document.querySelectorAll('.comparison .plot').forEach((plot, i) => {
    plot.hidden = i !== event.target.selectedIndex;
  });
});
</script>"""
    )


def _table(headers, rows):
    head = "".join(f"<th>{h}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{v}</td>" for v in row) + "</tr>" for row in rows)
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def _page(path, version, title, content, *, overview_page=False):
    css = '<link rel="stylesheet" href="overview.css">' if overview_page else ""
    path.write_text(
        f'<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><meta name="protocol" content="{escape(version)}"><title>{escape(title)} · DeployBench</title>{STYLE}{css}<body><header><strong>DeployBench</strong>FACTORY</header><h1>{escape(title)}</h1>{content}</body></html>',
        encoding="utf-8",
    )


def _episode(folder, row, model):
    seed = row["seed"]
    dest = Path(row["task"].removesuffix("-v0")) / f"seed_{seed:03d}"
    if row["model"] == "expert":
        dest = Path("expert") / dest
    (folder / dest).parent.mkdir(parents=True, exist_ok=True)
    (folder / dest).symlink_to(row["video"].parent, target_is_directory=True)
    data = {
        k: v for k, v in row.items() if k not in ("calls", "telemetry", "video", "attempt_errors", "fold_milestones")
    }
    data.update(metrics(model, row["calls"], row["useful"]), video=str(dest / "video.mp4"))
    if row["model"] == "expert" and not row["calls"]:
        data["usd"] = 0.0
    if "fold_milestones" in row:
        data["milestones"] = " | ".join(row["fold_milestones"])
    return data


def _task_matrix(table, tasks):
    cells = {(r["model"], r["task"]): r for r in tasks}
    columns = [*TASKS, "Fold progress"]
    rows = []
    for item in table:
        name = item["model"]
        row = [escape(name)]
        for col in columns:
            diagnostic = col == "Fold progress"
            task, field = ("BoxFolding-v0", "task_progress") if diagnostic else (col, "cr")
            value = cells[name, task][field]
            bar = "" if value is None else (f'<div class="track"><i style="width:{value:.5f}%"></i></div>')
            row.append("N/A" if value is None else f"{_fmt(value)}%{bar}")
        rows.append(row)
    return _table(["Model", *[t.removesuffix("-v0") for t in columns]], rows)


def _timing(episodes):
    count = len(episodes)
    wall = math.fsum(r["wall_s"] for r in episodes)
    sim = math.fsum(r["actual_s"] for r in episodes)
    return dict(
        total_wall_s=wall,
        total_sim_s=sim,
        mean_wall_s=wall / count if count else None,
        mean_sim_s=sim / count if count else None,
    )


def render(folder, version, table, tasks, rows):
    experts = {(r["task"], r["seed"]): r for r in rows if r["model"] == "expert"}
    lines = []
    trials = []
    total = len(SEEDS) * len(TASKS)
    for item in table:
        name = item["model"]
        out = folder / name
        out.mkdir()
        selected = sorted(
            (r for r in rows if r["model"] == name), key=lambda r: (list(TASKS).index(r["task"]), r["seed"])
        )
        episodes = [_episode(out, r, item) for r in selected]
        references = [_episode(out, experts[r["task"], r["seed"]], {}) for r in selected]
        per_task = [r for r in tasks if r["model"] == name]
        for task in per_task:
            task.update(_timing([r for r in episodes if r["task"] == task["task"]]))
        unknown = any(r["usd"] is None for r in episodes)
        item.update(
            **_timing(episodes),
            episodes=len(episodes),
            calls=sum(r["calls"] for r in episodes),
            usd=None if unknown else math.fsum(r["usd"] for r in episodes),
            budget_debit_usd=math.fsum(r["budget_debit_usd"] for r in episodes),
        )
        _atomic(
            out / "results.json",
            dict(version=version, summary=item, tasks=per_task, episodes=episodes, expert=references),
        )
        _csv(out / "per_seed.csv", episodes)
        _csv(out / "per_task.csv", per_task)
        local = item["adapter"] == "yam-act"
        lines.append(
            [
                f'<a href="{name}/index.html">{escape(name)}</a>',
                item["rank"] or "N/A",
                f"{len(episodes)}/{total}",
                *[_fmt(item[k]) for k in ("nt", "tsr", "cr")],
                "Local inference" if local else _fmt(item["usd"]),
                _fmt(item["mean_sim_s"]),
                _fmt(item["mean_wall_s"]),
                _fmt(item["total_wall_s"] / 60),
            ]
        )
        body = '<nav><a href="../index.html">All systems</a><a href="results.json">JSON</a><a href="per_seed.csv">Episodes CSV</a><a href="per_task.csv">Tasks CSV</a></nav>'
        cost = (
            "Local inference · GPU cost excluded"
            if local
            else f"API cost USD {_fmt(item['usd'])} · USD {_fmt(item['budget_debit_usd'])} including reservations"
        )
        body += f"<p>{len(episodes)} of {total} episodes · {item['calls']} requests · {cost}</p>"
        if item["status"] == "complete":
            body += f"<p>Completion {_fmt(item['cr'])}% · Success {_fmt(item['tsr'])}% · Relative productivity {_fmt(item['nt'])}%</p>"
        else:
            body += "<p>Partial evaluation · Unranked until all 15 episodes are verified.</p>"
            body += _chart(
                "Verified episode completion",
                [(f"{r['task'][:-3]} · {r['seed']}", r["completion_rate"]) for r in episodes],
            )
        body += _chart("Order completion by task", [(r["task"][:-3], r["cr"]) for r in per_task])
        body += _chart("Productivity relative to expert", [(r["task"][:-3], r["nt"]) for r in per_task])
        body += "<p>Task averages require all three seeds. Folding progress is diagnostic only. A dash denotes an unavailable value.</p>"
        fold = [r for r in episodes if "task_progress" in r]
        if fold:
            body += _chart(
                "Box Folding · secondary progress", [(f"Seed {r['seed']}", r["task_progress"]) for r in fold]
            )
            mean = next(r["task_progress"] for r in per_task if r["task"] == "BoxFolding-v0")
            if mean is not None:
                body += f"<p>Mean progress {_fmt(mean)}%</p>"
        body += "<h2>Time by task</h2><p>Means use the available episodes. Wall time includes requests, simulation and recording. Simulated time stops during inference.</p>"
        body += _table(
            ["Task", "Episodes", "Mean sim s", "Mean wall s", "Total wall min"],
            [
                [
                    t["task"][:-3],
                    sum(r["task"] == t["task"] for r in episodes),
                    _fmt(t["mean_sim_s"]),
                    _fmt(t["mean_wall_s"]),
                    _fmt(t["total_wall_s"] / 60),
                ]
                for t in per_task
                if t["mean_wall_s"] is not None
            ],
        )
        trial_rows = []
        for r, ref in zip(episodes, references, strict=True):
            trials.append(dict(r, video=f"{name}/{r['video']}", expert_video=f"{name}/{ref['video']}"))
            label = escape(r["task"][:-3])
            trial_rows.append(
                [
                    label,
                    r["seed"],
                    f"{r['useful']}/{r['target']}",
                    escape(r["stop_reason"]),
                    r["actual_s"],
                    _fmt(r["wall_s"]),
                    _fmt(r["latency_p50_s"]),
                    _fmt(r.get("task_progress")),
                    "Local inference" if local else _fmt(r["usd"]),
                    f'<a href="{r["video"]}">Model</a> · <a href="{ref["video"]}">Expert</a>',
                    f'<a href="../cohorts/{r["cohort"]}/evaluation_manifest.json">{r["source"]}</a>',
                ]
            )
        body += "<h2>Verified episodes</h2>" + _table(
            [
                "Task",
                "Seed",
                "Units",
                "Stop",
                "Sim s",
                "Wall s",
                "Median request s",
                "Fold %",
                "API cost (USD)",
                "Video",
                "Protocol",
            ],
            trial_rows,
        )
        _page(out / "index.html", version, BRANDS[name][0] if name in BRANDS else name, body)
    _atomic(folder / "leaderboard.json", dict(version=version, rows=table))
    _csv(folder / "leaderboard.csv", table)
    _csv(folder / "episodes.csv", trials)
    body = '<nav><a href="#details">Ranking details</a><a href="#replay">Watch episodes</a><a href="#downloads">Download data</a></nav>'
    shutil.copytree(Path(__file__).with_name("logos"), folder / "logos")
    shutil.copyfile(HERE / "overview.css", folder / "overview.css")
    body += overview(table, tasks, trials)
    body += "<details><summary>Additional charts and diagnostic metrics</summary>"
    body += _comparison(table, tasks) + "</details>"
    body += '<h2 id="details">Ranking details</h2>'
    body += f"<p>{len(trials)} verified episodes · {sum(r['success'] for r in trials)} complete orders</p>"
    body += _table(
        [
            "Model",
            "Rank",
            "Episodes",
            "NT %",
            "Success %",
            "Completion %",
            "API cost (USD)",
            "Mean sim s",
            "Mean wall s",
            "Total wall min",
        ],
        lines,
    )
    body += "<h3>Timing</h3>"
    body += f"<p>Model episodes total {math.fsum(r['wall_s'] for r in trials) / 3600:.2f} wall hours and {math.fsum(r['actual_s'] for r in trials) / 3600:.2f} simulated hours. Wall time includes requests, simulation and recording. Parallel runs overlap. Shorter episodes may reflect early stops.</p>"
    body += "<h3>Scoring</h3><p>Rank uses normalized throughput (NT), averaged equally across five tasks. 100% matches the expert. Success requires a full order. Completion credits individual units. Only models with all 15 episodes receive a rank.</p>"
    body += "<h3>API costs</h3><p>API cost covers metered requests for the selected episodes. Local inference uses a GPU whose cost is excluded. N/A indicates missing data. Open a model for individual scores and receipts.</p>"
    caps = dict.fromkeys((r["model"], r["output_cap"]) for r in trials if r.get("output_cap") is not None)
    if caps:
        body += "<p>Output token limits per decision · " + " · ".join(f"{escape(k)} {v:,}" for k, v in caps) + "</p>"
    legacy = sorted({r["model"] for r in trials if r["source"] == "deploybench.yam/8"})
    if legacy:
        body += (
            "<p>Exploratory comparison · "
            + escape(", ".join(legacy))
            + " includes v8 recordings for unchanged tasks. Loading uses v9. "
            "Earlier folding progress was recovered by replay.</p>"
        )
    body += (
        '<details><summary>Completion and folding diagnostics</summary><h2>Order completion by task</h2><p>Mean across seeds 0, 1 and 3 · 0–100% scale. The final column shows secondary folding progress and does not affect rank.</p><div class="matrix">'
        + _task_matrix(table, tasks)
        + "</div></details>"
    )
    body += '<h2 id="downloads">Download data</h2><nav><a href="leaderboard.csv">Ranking CSV</a><a href="episodes.csv">Episodes CSV</a><a href="leaderboard.json">Ranking JSON</a><a href="sources.json">Sources</a></nav>'
    body += viewer(trials, labels={k: v[0] for k, v in BRANDS.items()})
    _page(folder / "index.html", version, "Model results", body, overview_page=True)
