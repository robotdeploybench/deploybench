"""Keep the prompts and the example on the website equal to their sources."""

import ast
import json
import re
from html.parser import HTMLParser
from pathlib import Path

from deploybench.evaluation.design import design, registry
from deploybench.observations import proprio
from deploybench.policies.open_track.local import LOCAL
from deploybench.registry import _resolve, spec

DOCS = Path(__file__).parents[2] / "docs"
LOADING = "ArtichokeLoading-v0"
# Copied from GPT-6.3 Astra, artichoke loading, seed 0, decision at control step 2840.
COMMAND = '{"arm":0,"x":0.48,"y":0.009,"z":0.091,"qw":0,"qx":1,"qy":0,"qz":0,"gripper":1}'
SIGNALS = {"loading_hole": 15, "time_to_next_index": 2.1}
TCP_Z = 0.1676


class Quotes(HTMLParser):
    """Collect the text of every element with one tag."""

    def __init__(self, html, tag="pre"):
        super().__init__()
        self.tag = tag
        self.blocks = []
        self.inside = False
        self.feed(html)

    def handle_starttag(self, tag, attrs):
        if tag == self.tag:
            self.inside = True
            self.blocks.append("")

    def handle_endtag(self, tag):
        if tag == self.tag:
            self.inside = False

    def handle_data(self, data):
        if self.inside:
            self.blocks[-1] += data


def agent():
    return design(["claude-opus-5.5"], {"profile": "preview"})["agent"]


def figure():
    page = (DOCS / "index.html").read_text(encoding="utf-8")
    return re.search(r'<figure class="inputs".*?</figure>', page, re.S).group()


def test_protocol_page_quotes_the_current_prompts():
    html = (DOCS / "protocol.html").read_text(encoding="utf-8")
    blocks = Quotes(html).blocks
    current = agent()
    tools = "\n\n".join(f"{t['function']['name']}: {t['function']['description']}" for t in current["tools"])
    assert len(current["goals"]) == 5
    for text in (*current["goals"].values(), current["prompt"], tools):
        assert blocks.count(text) == 1
    names = Quotes(html, "code").blocks
    for tool in current["tools"]:
        assert {tool["function"]["name"], *tool["function"]["parameters"]["properties"]} <= set(names)
    example = json.loads(next(b for b in blocks if b.startswith('{"step"')))["observation"]
    assert set(example) == set(_resolve(spec(LOADING).env_spec).names(privileged=False))
    assert proprio(LOADING, example) == example


def test_input_figure_quotes_the_task_text():
    goal = agent()["goals"][LOADING]
    excerpt, full = Quotes(re.search(r'<div class="task">.*?</details>', figure(), re.S).group(), "p").blocks
    assert full == goal
    assert excerpt.startswith("“") and excerpt.endswith(" […]”")
    assert goal.startswith(excerpt[1:-5])


def test_input_figure_shows_the_recorded_decision():
    html = figure()
    call = ast.parse(Quotes(html).blocks[0], mode="eval").body
    shown = {k.arg: ast.literal_eval(k.value) for k in call.keywords}
    recorded = json.loads(COMMAND)
    assert shown == recorded and list(shown) == list(recorded)
    tool = next(t["function"] for t in agent()["tools"] if t["function"]["name"] == call.func.id)
    assert set(tool["parameters"]["required"]) <= set(shown) <= set(tool["parameters"]["properties"])
    assert f"hole {SIGNALS['loading_hole']} leaves the loading zone in {SIGNALS['time_to_next_index']} s" in html
    assert f"down {100 * (TCP_Z - recorded['z']):.0f} cm" in html


def test_input_figure_matches_the_control_settings():
    html = figure()
    rows = registry()
    current = agent()
    ticks = [round(steps * 20 / 30) for _, steps, _ in LOCAL.values()]
    ticks += [rows[name]["chunk_ticks"] for name in ("molmoact2", "dream-1")]
    assert f"{min(ticks) / 20:g} to {max(ticks) / 20:g} s depending on the model" in html
    assert f"<td>{current['chunk_steps'] / 20:g} s, then" in html
    assert current["history_turns"] == 2 and "last two decisions" in html
    paths = re.findall(r' d="([^"]+)"', html)
    assert len(paths) == 14
    assert all(p.count("L") + 1 == rows["dream-1"]["chunk_ticks"] for p in paths)
