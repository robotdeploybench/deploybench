"""Keep the community guide aligned with the offline evaluation plan."""

from pathlib import Path

from deploybench.evaluation.design import design

DOCS = Path(__file__).parents[2] / "docs"


def test_protocol_describes_the_current_control_schedule():
    plan = design(["claude-opus-5.5"], {"profile": "preview"})
    protocol = (DOCS / "evaluation.md").read_text(encoding="utf-8")
    agent = plan["agent"]
    hz = plan["control_hz"]
    ticks = agent["chunk_steps"]
    assert f"{hz} Hz control loop" in protocol
    assert f"{ticks} ticks per decision ({ticks / hz:g} simulated seconds)" in protocol
    assert agent["history_turns"] == 2 and "two previous complete" in protocol
    for task_id in agent["goals"]:
        assert task_id in protocol
