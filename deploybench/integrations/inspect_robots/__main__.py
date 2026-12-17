"""Explicit preflight, offline smoke test or live provider evaluation."""

import argparse
import json
import os
from contextlib import closing
from pathlib import Path

from dotenv import load_dotenv
from inspect_robots.compat import assert_compatible
from inspect_robots.eval import eval as inspect_eval

from deploybench.agents.client import client_from_env
from deploybench.agents.openrouter import LLMAgent

from .bridge import DEFAULT_TASK, METRICS, NativeEmbodiment
from .policy import AgentPolicy


class HoldClient:
    """Deterministic, offline OpenAI-shaped response. Never constructs a network client."""

    def complete(self, messages, **kwargs):
        call = {"id": "offline", "type": "function", "function": {"name": "hold", "arguments": "{}"}}
        return {"choices": [{"message": {"tool_calls": [call]}}]}


def report(log, metric):
    scores = [epoch.get(metric) for scene in log.samples for epoch in scene.epochs]
    valid = [value for value in scores if value is not None]
    attempted = log.results.total_trials
    return {
        "task": log.eval.task,
        "model": log.eval.policy_checkpoint,
        "status": log.status,
        "error": log.error,
        "attempts": attempted,
        "scored": len(valid),
        "unscored": attempted - len(valid),
        "metric": metric,
        "mean_per_scored": sum(valid) / len(valid) if valid else None,
        "trials": [
            {"scene": s.scene_id, "error": s.error, "scores": s.epochs, "metadata": s.trial_metadata}
            for s in log.samples
        ],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m deploybench.integrations.inspect_robots", description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Build the simulation and check interfaces only")
    mode.add_argument("--offline", action="store_true", help="Run with a scripted hold response and no network")
    mode.add_argument("--run", action="store_true", help="Run the configured model (may incur charges)")
    parser.add_argument("--task", choices=sorted(METRICS), default=DEFAULT_TASK)
    parser.add_argument("--vision", action="store_true", help="Send overhead and both wrist images at each decision")
    parser.add_argument("--robot")
    parser.add_argument("--level")
    parser.add_argument("--seconds", type=float, help="Override the native protocol duration for development")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--eval-seed", type=int, default=0)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    args = parser.parse_args(argv)
    if not args.check and not args.out:
        parser.error("--out is required for runs")
    if not args.check and args.out.exists():
        parser.error("choose a new output directory")
    if args.offline:
        agent = LLMAgent(task_id=args.task, model="offline-hold", client=HoldClient())
        agent.config.update(provider="offline", transport="scripted")
    else:
        load_dotenv(args.env_file, override=False)
        try:
            agent = LLMAgent.from_env(client=client_from_env() if args.run else None, task_id=args.task)
        except (RuntimeError, ValueError) as exc:
            parser.error(str(exc))
        if args.check:
            key = f"{agent.provider.upper()}_API_KEY"
            print(
                f"{agent.provider} / {agent.transport} | {key} {'present' if os.getenv(key, '').strip() else 'missing'}"
            )
    out = args.out or Path(".")
    with closing(
        NativeEmbodiment(agent, out, robot=args.robot, level=args.level, seconds=args.seconds, vision=args.vision)
    ) as env:
        task = env.task(args.seeds, args.epochs)
        policy = AgentPolicy(agent, env.info)
        assert_compatible(policy, env, task)
        print(f"{task.name} | {env.info.name} | {agent.model} | {env.steps} steps | {task.scorer.name}")
        print("Observation:", env.port.card.config["observation"], *env.cameras)
        if args.check:
            print("Interfaces compatible. No reset, actions or provider calls.")
            return 0
        out.mkdir(parents=True, exist_ok=False)
        (log,) = inspect_eval(
            task,
            policy,
            env,
            log_dir=str(out / "inspect"),
            seed=args.eval_seed,
            fail_on_error=True,
            store_frames=args.vision,
        )
        result = report(log, task.scorer.name)
        result["observation"] = env.port.card.config["observation"]
        (out / "report.json").write_text(json.dumps(result, indent=2) + "\n")
        print(out / "report.json")
        return int(log.status != "success" or result["unscored"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
