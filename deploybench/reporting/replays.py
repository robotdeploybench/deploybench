"""Offline episode viewer shared by the local report and website."""

import json
import re
from html import escape

from deploybench.evaluation.design import preview_seconds


def _name(field, value, labels):
    if field == "task":
        # "BoxPacking-v0" reads "Box packing", as in the charts.
        value = re.sub(r"(?<=[a-z])[A-Z]", lambda m: " " + m[0].lower(), value.removesuffix("-v0"))
    return escape(labels.get(value, value))


def viewer(trials, *, labels=None, public=False):
    """The public page numbers the attempts. The local report keeps the seeds and run details."""
    if not trials:
        return ""
    # Keep playback usable over file:// without a web server or fetch requests.
    controls = []
    for field in ("model", "task", "seed"):
        values = dict.fromkeys(str(r[field]) for r in trials)
        names, title = [_name(field, v, labels or {}) for v in values], field.title()
        if public and field == "seed":
            names, title = range(1, len(values) + 1), "Attempt"
        options = "".join(f'<option value="{escape(v)}">{n}</option>' for v, n in zip(values, names, strict=True))
        controls.append(f'<label>{title} <select id="{field}" autocomplete="off">{options}</select></label>')
    data = [
        {
            k: r[k]
            for k in (
                "model",
                "task",
                "seed",
                "video",
                "expert_video",
                "run_id",
                "stop_reason",
                "useful",
                "target",
                "actual_s",
                "wall_s",
                "latency_p50_s",
                "source",
            )
            if k in r
        }
        for r in trials
    ]
    for row in data:
        row["horizon_s"] = preview_seconds(row["task"])
    payload = json.dumps(data, allow_nan=False).replace("<", r"\u003c")
    return (
        f'<section id="replay">{STYLE}<h2>Episode viewer</h2><div class="filters">'
        + "".join(controls)
        + '<label>Speed <select id="speed" autocomplete="off"><option value="1">1×</option>'
        '<option value="4">4×</option><option value="8">8×</option></select></label>'
        '<button type="button" id="play-pair">Play both</button><button type="button" id="restart-pair">Restart</button></div>'
        '<dl id="outcome" aria-live="polite" aria-atomic="true"><div><dt>Units accepted</dt><dd></dd></div>'
        "<div><dt>Why it stopped</dt><dd></dd></div><div><dt>Simulated time</dt><dd></dd></div></dl>"
        '<p id="replay-details"></p>'
        '<strong id="model-title">Model</strong><video controls playsinline preload="metadata" width="960" height="240" aria-label="Model replay"></video>'
        '<strong>Expert</strong><video controls playsinline preload="metadata" width="960" height="240" aria-label="Expert replay"></video>'
        '<p id="replay-note" role="status">Both recordings start from the same scene and follow simulated time. When one ends, its last frame stays on screen.</p>'
        f'<script type="application/json" id="trials">{payload}</script>' + PLAYER + "</section>"
    )


# The viewer carries its own rules because the report and the website use different stylesheets.
STYLE = """<style>
#replay { scroll-margin-top:24px; font-size:14px; font-variant-numeric:tabular-nums; }
#replay .filters { display:flex; flex-wrap:wrap; align-items:end; gap:12px; }
#replay label { font-weight:600; }
#replay select, #replay button { display:block; min-height:40px; margin:5px 0 0; padding:0 12px; background:white; color:inherit; font:inherit; font-weight:400; border:1px solid #84928d; border-radius:6px; cursor:pointer; }
#replay #play-pair { min-width:104px; background:var(--accent); border-color:var(--accent); color:white; }
#replay #play-pair:hover { background:#00493f; }
#replay #restart-pair:hover, #replay select:hover { border-color:var(--accent); }
#replay :focus-visible { outline:2px solid var(--accent); outline-offset:2px; }
#outcome { display:flex; flex-wrap:wrap; gap:8px 40px; margin:20px 0 6px; }
#outcome dt { font-size:13px; color:#555952; }
#outcome dd { margin:0; font-size:16px; font-weight:600; }
#replay p { margin:0 0 18px; font-size:13px; color:#555952; }
#replay video { display:block; width:100%; height:auto; aspect-ratio:auto 4 / 1; margin:6px 0 14px; border-radius:4px; }
@media (max-width:560px) {
  #replay .filters { display:grid; grid-template-columns:1fr 1fr; }
  #replay select, #replay button { width:100%; min-height:44px; font-size:16px; }
}
</style>"""


PLAYER = """<script>
(() => {
  const get = id => document.getElementById(id);
  const trials = JSON.parse(get('trials').textContent);
  const root = get('replay'), speed = get('speed'), toggle = get('play-pair'), note = get('replay-note');
  const menus = ['model', 'task', 'seed'].map(get);
  const videos = [...root.querySelectorAll('video')];
  const facts = root.querySelectorAll('#outcome dd');
  const description = note.textContent;
  const reasons = {
    complete: 'Order complete',
    no_progress: 'No progress for 3× the expert time',
    irreversible: 'The order could no longer be completed',
    deadline: 'Time limit reached',
    stall: 'No meaningful motion for 30 s',
  };
  let row, ready = false;

  function load() {
    ready = true;
    [row.video, row.expert_video].forEach((src, i) => {
      if (videos[i].getAttribute('src') !== src) videos[i].src = src;
    });
  }
  function show() {
    let choices = trials;
    for (const menu of menus) {
      const values = new Set(choices.map(row => String(row[menu.id])));
      for (const option of menu.options) option.disabled = !values.has(option.value);
      if (!values.has(menu.value)) menu.value = String(choices[0][menu.id]);
      choices = choices.filter(row => String(row[menu.id]) === menu.value);
    }
    row = choices[0];
    note.textContent = description;
    get('model-title').textContent = menus[0].selectedOptions[0].textContent;
    facts[0].textContent = row.useful + ' of ' + row.target;
    facts[1].textContent = reasons[row.stop_reason] || row.stop_reason.replaceAll('_', ' ');
    facts[2].textContent = Math.round(row.actual_s) + ' s of ' + Math.round(row.horizon_s) + ' s';
    get('replay-details').textContent =
      [...(row.wall_s == null ? [] : [Math.round(row.wall_s) + ' s of real time']),
       ...(row.latency_p50_s == null ? [] : [row.latency_p50_s.toFixed(2) + ' s median model response']),
       ...(row.run_id ? [row.source, 'Run ' + row.run_id] : [])].join(' · ');
    if (ready) load();
  }
  // A link such as #replay?model=pi0.5&task=BoxPacking-v0&seed=1 opens that episode.
  function openLink() {
    const [id, query] = location.hash.split('?');
    if (id !== '#replay') return;
    if (query) {
      const wanted = new URLSearchParams(query);
      for (const menu of menus) if (wanted.has(menu.id)) menu.value = wanted.get(menu.id);
      show();
      root.scrollIntoView();
    }
    load();
  }

  function play(list) {
    if (!ready) load();
    for (const video of list) video.play().catch(error => {
      if (error.name !== 'AbortError') note.textContent = 'Playback unavailable. Check the recording or try the individual controls.';
    });
  }
  const playing = () => videos.some(video => !video.paused && !video.error);
  toggle.addEventListener('click', () => {
    if (playing()) return videos.forEach(video => video.pause());
    const unfinished = videos.filter(video => !video.ended && !video.error);
    play(unfinished.length ? unfinished : videos);
  });
  get('restart-pair').addEventListener('click', () => {
    for (const video of videos) video.currentTime = 0;
    play(videos);
  });
  speed.addEventListener('change', () => {
    // A new source resets playbackRate to the default rate, so set both.
    for (const video of videos) video.defaultPlaybackRate = video.playbackRate = Number(speed.value);
  });
  for (const video of videos) {
    for (const event of ['play', 'pause', 'emptied', 'error']) video.addEventListener(event, () => {
      toggle.textContent = playing() ? 'Pause both' : 'Play both';
    });
    video.addEventListener('error', () => {
      note.textContent = 'Recording unavailable. Check that the replay media folder is installed.';
    });
  }

  const first = trials.find(r => r.useful > 0) || trials[0];
  for (const menu of menus) {
    menu.value = String(first[menu.id]);
    menu.addEventListener('change', () => {
      show();
      history.replaceState(null, '', '#replay?' + new URLSearchParams(menus.map(menu => [menu.id, menu.value])));
    });
  }
  show();
  addEventListener('hashchange', openLink);
  addEventListener('DOMContentLoaded', openLink);
  // Fetch recordings only when the viewer is close to the screen.
  new IntersectionObserver((entries, observer) => {
    if (!entries.some(entry => entry.isIntersecting)) return;
    observer.disconnect();
    load();
  }, { rootMargin: '600px 0px' }).observe(root);
})();
</script>"""
