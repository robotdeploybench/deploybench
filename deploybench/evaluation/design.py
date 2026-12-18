"""Versioned YAM development cohort. Planning never loads a model or a simulator."""

import hashlib
import importlib.util
import math
import os
import statistics
from pathlib import Path
from urllib.parse import urlsplit

from deploybench.agents.client import OPENROUTER_OPTIONS
from deploybench.agents.prompts import FIXED_HISTORY_TURNS, system_prompt, task_brief
from deploybench.agents.tools import TOOLS, fixed_tools
from deploybench.core.assets import asset_identity
from deploybench.core.fingerprint import digest
from deploybench.core.observations import YAM_CAMERAS
from deploybench.core.provenance import package_versions
from deploybench.core.registry import spec
from deploybench.embodiments.catalog import I2RT_YAM_BIMANUAL
from deploybench.evaluation import experiments
from deploybench.policies import CHECKPOINTS, praxis
from deploybench.policies.molmoact2 import NORM_TAG
from deploybench.policies.yam_local import AUX, LOCAL, auxiliary, interpreter
from deploybench.policies.yam_setup import worker_spec
from deploybench.policies.yam_snapshots import SNAPSHOTS, location
from deploybench.sim.registry import BACKENDS

from .protocol import progress_timeout

TASKS = {
    "ArtichokeLoading-v0": 120,
    "BoxPacking-v0": 600,
    "ScrewSorting-v0": 180,
    "CamshaftTending-v0": 600,
    "BoxFolding-v0": 300,
}
MAX_CALIBRATION_SECONDS = 600
CALIBRATION_SECONDS = 180
PREVIEW_ORDERS = {
    "ArtichokeLoading-v0": {"heads": 10},
    "BoxPacking-v0": {"boxes": 12, "layers": 1},
    "ScrewSorting-v0": {"lengths_mm": [10, 20, 40], "per_length": 3},
    "CamshaftTending-v0": {"per_side": 5},
    "BoxFolding-v0": {"boxes": 1, "fixture": "jig"},
}
PREVIEW_GOALS = {
    "ArtichokeLoading-v0": (
        "Load 10 artichokes into the rotating peeler, one per hole. A hole leaves the loading zone every "
        "2.2 seconds. At exit the head center must be within 30 mm horizontally of the hole center, "
        "stem down within 30 degrees of vertical and touching that funnel. Release it at least "
        "0.25 seconds before exit and do not touch it again. Multiple heads in one hole earn at most one unit."
    ),
    "BoxPacking-v0": (
        "Pack 12 boxes in a single bottom layer inside the carton. Keep each box flat within 12 degrees "
        "and its long edges parallel to the carton's long sides within 12 degrees. Do not stack. "
        "Each box must rest untouched for 0.5 seconds. carton_count shows accepted boxes. "
        "Correct misplaced boxes. Touching or displacing an accepted box can revoke credit. "
        "Keep all 12 settled for 2 more seconds."
    ),
    "ScrewSorting-v0": (
        "Sort 9 M3 screws by shank length, three per compartment. "
        "From left to right in the overhead view, use 10 mm, 20 mm and 40 mm. "
        "Each screw must settle inside its bin below 30 mm/s without robot contact for 0.3 seconds. "
        "Correct misplaced screws and leave all nine settled."
    ),
    "CamshaftTending-v0": (
        "Load 10 camshafts, five from each rack. At the judging line each moving pocket must carry "
        "one released shaft supported at both end journals, collar toward the top of the overhead view "
        "within 8 degrees. Center it within 15 mm along the conveyor, 30 mm along the shaft and "
        "6 mm vertically."
    ),
    "BoxFolding-v0": (
        "Form one open box in the folding jig. Seat the base in the jig with all four walls locked. "
        "Tuck both inner flaps and fold the corners. Extract it and release it upright on the bench "
        "clear of the jig. Keep the base within 20 degrees of level and the folds within 0.2 rad of "
        "90 degrees. Leave it untouched for 1 second and through removal 2 seconds later."
    ),
}
NATIVE_SEEDS = [0, 1, 2]
SEEDS = [0, 1, 3]
PROGRESS_MULTIPLIER = 3
DEADLINE_MULTIPLIER = 10
# Offline YAM expert, seeds in SEEDS order. Freeze before model inference.
# These 20 Hz ticks set timeouts only. Scoring uses fresh matched references.
EXPERT_TICKS = {
    "ArtichokeLoading-v0": (1871, 1959, 1915),
    "BoxPacking-v0": (926, 926, 925),
    "ScrewSorting-v0": (1383, 1392, 1102),
    "CamshaftTending-v0": (2022, 2022, 2022),
    "BoxFolding-v0": (655, 649, 651),
}

CALIBRATION_MODELS = ("gpt-6.3-astra", "dream-1", "molmoact2")
CALIBRATION_SEEDS = [8, 9]
ORDER_PROFILES = ("preview", "calibration")
# A retry repeats one request, never an episode. Backoff consumes wall time only.
RULES = dict(stall_s=30, motion_m=0.005, rotation_rad=0.05, timeout_s=120, retries=3, retry_wait_s=120)
ROBOT = I2RT_YAM_BIMANUAL.id
# Standard input/output USD per million tokens, 2026-12-14. Excludes discounts and special tiers.
CHAT = {
    "gpt-6.3-astra": ("gpt-6.3-astra", 8, 40),
    "claude-fable-5.2": ("claude-fable-5-2", 8, 40),
    "claude-opus-5.5": ("claude-opus-5-5", 4, 20),
    "gemini-4-neon": ("google/gemini-4-neon", 3, 15),
    "grok-4.7": ("x-ai/grok-4.7", 2, 6),
}
MOLMO_PACKAGES = ("torch", "torchvision", "transformers", "accelerate", "einops", "huggingface_hub")
INSPECT = {
    **CHECKPOINTS["inspect"],
    "lingbot-vla-v2-6b": {
        "checkpoint": CHECKPOINTS["lingbot"]["adapter"],
        "revision": CHECKPOINTS["lingbot"]["adapter_revision"],
    },
}
YAM = {name: source["checkpoint"] for name, source in INSPECT.items()}


def preview_seconds(task):
    """Use one deadline for every system and seed of the same work order."""
    return statistics.median(EXPERT_TICKS[task]) * DEADLINE_MULTIPLIER / 20


def preview_rules():
    # Compute on the control clock to avoid shifting a boundary by one tick.
    medians = {task: statistics.median(EXPERT_TICKS[task]) for task in TASKS}
    return dict(
        **RULES,
        fold_progress=True,
        progress_multiplier=PROGRESS_MULTIPLIER,
        deadline_multiplier=DEADLINE_MULTIPLIER,
        expert_median_s={task: ticks / 20 for task, ticks in medians.items()},
        no_progress_s_by_task={task: ticks * PROGRESS_MULTIPLIER / 20 for task, ticks in medians.items()},
    )


def registry(*, include_local=False):
    rows = {}
    for name, (model, inp, out) in CHAT.items():
        if "/" in model:
            adapter, credential = "openrouter", "OPENROUTER_API_KEY"
            source = "https://openrouter.ai/" + model
        elif model.startswith("claude-"):
            adapter, credential = "anthropic", "ANTHROPIC_API_KEY"
            source = f"https://platform.claude.com/docs/en/models/{model.removeprefix('claude-')}/overview"
        else:
            adapter, credential = "responses", "OPENAI_API_KEY"
            source = "https://developers.openai.com/api/docs/models/" + model
        rows[name] = dict(
            adapter=adapter,
            tool_choice="auto" if adapter == "anthropic" else "required",
            temperature=0.0 if adapter == "openrouter" else None,
            checkpoint=model,
            credential=credential,
            source=source,
            usd_per_million=[inp, out],
            control_mode="eef_abs_pose",
            chunk_ticks=10,
            hz=20,
            status="multi-turn pilot" if name == "gpt-6.3-astra" else "route documented",
        )
        if adapter == "anthropic":
            rows[name]["reasoning_effort"] = "low"
        elif adapter == "openrouter":
            rows[name]["request_options"] = OPENROUTER_OPTIONS[model]
    catalog = {**YAM, "g0.5": SNAPSHOTS["g05"]["checkpoint"]} if include_local else YAM
    for name, checkpoint in catalog.items():
        rows[name] = dict(
            adapter="yam-act",
            checkpoint=checkpoint,
            source="https://huggingface.co/" + checkpoint,
            control_mode="joint_pos",
            chunk_ticks=20,
            hz=30,
            vram_gb=26 if name == "molmoact2" else None,
            status="weights unconfirmed" if name in ("pi0.5", "gr00t-n1.7") else "checkpoint identified",
        )
    rows["praxis-1-yam-nvfp4"] = dict(
        adapter="praxis",
        checkpoint=praxis.CHECKPOINT,
        source="https://huggingface.co/" + praxis.CHECKPOINT,
        control_mode="eef_abs_pose",
        chunk_ticks=20,
        hz=15,
        routed_precision="nvfp4",
        max_context_chunks=0,
        status="gated checkpoint, native NVFP4 required",
    )
    rows["dream-1"] = dict(
        adapter="dream",
        checkpoint=CHECKPOINTS["dream1"]["checkpoint"],
        credential="DREAM_API_KEY",
        source="https://dreamlabs.ai/research/dream-1/",
        control_mode="joint_pos",
        chunk_ticks=48,
        hz=20,
        status="offline SDK",
    )
    for row in rows.values():
        adapter = row["adapter"]
        row.update(
            robot=ROBOT,
            tasks=list(TASKS),
            cameras=list(YAM_CAMERAS),
            input_wh={"praxis": [416, 260], "dream": [320, 176], "yam-act": [224, 224]}.get(adapter, [512, 384]),
            proprioception="joint positions and measured openings"
            if row["control_mode"] == "joint_pos"
            else "registered proprio",
            gripper="absolute -1 open, +1 closed",
            pricing_date="2026-12-14" if "usd_per_million" in row else None,
        )
    rows["praxis-1-yam-nvfp4"]["proprioception"] = "rig grasp-site poses and measured gripper closure"
    return rows


def number(v, *, integer=False, zero=False):
    if type(v) not in ((int,) if integer else (int, float)) or not math.isfinite(v) or v < 0 or (not zero and v == 0):
        raise ValueError("invalid budget or runtime setting")
    return v


def estimate(row, options, durations=TASKS, seeds=NATIVE_SEEDS):
    # Planning assumptions only, not spending limits. Include all previous text turns in text_tokens.
    chat = "usd_per_million" in row
    per_call = options.get("usd_per_call")
    text = options.get("text_tokens", 2000)
    images = 3 * options.get("tokens_per_image", 400)
    combined = options.get("input_tokens", text + images)
    split = chat and "input_tokens" not in options
    output = options.get("output_tokens", 256)
    if chat:
        a, b = row["usd_per_million"]
        per_call = (combined * a + output * b) / 1e6
    latency = options.get("latency_s")
    gpu = options.get("gpu_usd_hour")
    if gpu is not None and latency is not None:
        per_call = gpu * latency / 3600
    interval = options.get("min_interval_s", 0)
    tasks = {}
    for task, duration in durations.items():
        ticks = duration * 20
        calls = math.ceil(ticks / options.get("chunk_ticks", row["chunk_ticks"]))
        tasks[task] = dict(
            ticks=ticks,
            wall_s=(latency + (calls - 1) * max(interval, latency) + ticks / options["sim_ticks_per_s"])
            if latency is not None and "sim_ticks_per_s" in options
            else None,
            gpu_hours=calls * latency / 3600
            if latency is not None and row["adapter"] in ("yam-act", "praxis")
            else None,
            calls=calls,
            estimated_usd=None if per_call is None else calls * per_call,
            inference_s=None if latency is None else calls * latency,
            input_tokens=calls * combined if chat else None,
            text_tokens=calls * text if split else None,
            image_tokens=calls * images if split else None,
            output_tokens=calls * output if chat else None,
        )
    totals = {
        k: None if v is None else len(seeds) * sum(t[k] for t in tasks.values())
        for k, v in next(iter(tasks.values())).items()
    }
    return dict(
        within_estimated_call_limit=totals["calls"] <= options["max_calls"] if "max_calls" in options else None,
        within_estimated_spend_limit=totals["estimated_usd"] <= options["max_usd"]
        if "max_usd" in options and totals["estimated_usd"] is not None
        else None,
        provisional=True,
        assumptions=dict(
            ticks_per_request=options.get("chunk_ticks", row["chunk_ticks"]),
            input_tokens=combined if chat else None,
            text_including_history=text if split else None,
            three_images=images if split else None,
            output=output if chat else None,
            latency_s=latency,
            min_interval_s=interval,
            gpu_usd_hour=gpu,
            vram_gb=options.get("vram_gb", row.get("vram_gb")),
            checkpoint_gb=options.get("checkpoint_gb"),
        ),
        per_episode=tasks,
        total=totals,
    )


def requirements(row, opt):
    allowed = {
        "revision",
        "validated",
        "server",
        "transport",
        "max_calls",
        "max_usd",
        "reserve_usd",
        "usd_per_call",
        "gpu_usd_hour",
        "latency_s",
        "min_interval_s",
        "sim_ticks_per_s",
        "chunk_ticks",
        "input_tokens",
        "text_tokens",
        "tokens_per_image",
        "output_tokens",
        "max_tokens",
        "hz",
        "license",
        "vram_gb",
        "checkpoint_gb",
    }
    if not isinstance(opt, dict) or set(opt) - allowed:
        raise ValueError("unknown model setting")
    for k in set(opt) - {"revision", "validated", "server", "license", "transport"}:
        number(
            opt[k],
            integer=k
            in (
                "max_calls",
                "chunk_ticks",
                "input_tokens",
                "text_tokens",
                "tokens_per_image",
                "output_tokens",
                "max_tokens",
            ),
            zero=k in ("gpu_usd_hour", "usd_per_call"),
        )
    if "max_tokens" in opt and "usd_per_million" not in row:
        raise ValueError("max_tokens requires a language model")
    if "input_tokens" in opt and ({"text_tokens", "tokens_per_image"} & opt.keys() or "usd_per_million" not in row):
        raise ValueError("use either combined input_tokens or separate text and image estimates for language models")
    if "validated" in opt and type(opt["validated"]) is not bool:
        raise ValueError("validated must be boolean")
    if any(not isinstance(opt[k], str) for k in ("revision", "server", "license") if k in opt):
        raise ValueError("expected string identifiers")
    if opt.get("transport") == "local":
        spec = next((v for v in SNAPSHOTS.values() if v["checkpoint"] == row["checkpoint"]), None)
        if not spec or "server" in opt or opt.get("revision") != spec["revision"]:
            raise ValueError("local YAM requires the pinned checkpoint without a server")
        if opt.get("hz") != 30 or opt.get("chunk_ticks", row["chunk_ticks"]) != row["chunk_ticks"]:
            raise ValueError("local YAM requires 30 Hz and the checkpoint horizon")
    elif "transport" in opt and (opt["transport"] != "websocket" or row["checkpoint"] != YAM["lingbot-vla-v2-6b"]):
        raise ValueError("only LingBot supports the websocket transport")
    if "server" in opt:
        u = urlsplit(opt["server"])
        if (
            u.scheme not in ("http", "https")
            or not u.hostname
            or u.username
            or u.password
            or u.query
            or u.fragment
            or u.path not in ("", "/")
        ):
            raise ValueError("use a server origin without credentials")
    if row["adapter"] != "yam-act" and (
        {"server", "hz"} & opt.keys() or ("gpu_usd_hour" in opt and row["adapter"] != "praxis")
    ):
        raise ValueError("server settings are only for YAM policies")
    if opt.get("hz", 30) > 1000 or opt.get("hz", 30) < 1:
        raise ValueError("unsupported action frequency")
    if "min_interval_s" in opt and "usd_per_million" not in row:
        raise ValueError("request pacing is only for language models")
    if "usd_per_call" in opt and row["adapter"] != "dream":
        raise ValueError("flat rate is only for Dream-1")
    if opt.get("usd_per_call", 0) > opt.get("reserve_usd", float("inf")):
        raise ValueError("reservation below flat rate")
    missing = []
    for k in ("revision", "license"):
        if not isinstance(opt.get(k), str) or not opt[k].strip():
            missing.append(k)
    if opt.get("validated") is not True:
        missing.append("access and action contract verification")
    for k in ("max_calls", "max_usd", "reserve_usd"):
        if k not in opt:
            missing.append(k)
    if row["adapter"] == "yam-act":
        missing.extend(k for k in ("hz", "gpu_usd_hour") if k not in opt)
        if opt.get("transport") != "local" and "server" not in opt:
            missing.append("server")
        if opt.get("transport") == "websocket":
            for module in ("deploy.msgpack_numpy", "websockets.sync.client"):
                try:
                    available = importlib.util.find_spec(module) is not None
                except ImportError:
                    available = False
                if not available:
                    missing.append(f"install {module}")
    elif row["adapter"] == "praxis":
        if opt.get("chunk_ticks", 20) > 28:
            raise ValueError("Praxis horizon cannot exceed 28 ticks")
        if "gpu_usd_hour" not in opt:
            missing.append("gpu_usd_hour")
        if not os.access(os.getenv("PRAXIS_PYTHON", praxis.PYTHON), os.X_OK):
            missing.append("set PRAXIS_PYTHON to the Praxis interpreter")
    elif row["adapter"] == "dream":
        if "usd_per_call" not in opt:
            missing.append("usd_per_call")
        if (
            not os.getenv("DREAM_API_KEY", "").strip()
            and not Path(os.getenv("DREAM_CREDENTIALS", "~/.dreamlabs/credentials")).expanduser().is_file()
        ):
            missing.append(row["credential"])
    elif not os.getenv(row["credential"], "").strip():
        missing.append(row["credential"])
    return missing


def design(names, settings):
    if not isinstance(settings, dict) or not isinstance(settings.get("models", {}), dict):
        raise ValueError("expected settings object and model mapping")
    if set(settings) - {
        "profile",
        "llm_chunk_steps",
        "models",
        "max_calls",
        "max_usd",
        "max_attempts",
        "calibration_case",
        "calibration_seconds",
        "preview_seed",
        "preview_task",
        "backend",
    }:
        raise ValueError("unknown evaluation setting")
    backend = settings.get("backend", "mujoco")
    if backend not in BACKENDS:
        raise ValueError("unknown evaluation backend")
    profile = settings.get("profile", "native")
    if profile not in ("native", "launch", "full", *ORDER_PROFILES):
        raise ValueError("unknown profile")
    fixed = profile != "native"
    steps = settings.get("llm_chunk_steps", 40 if fixed else 10)
    if type(steps) is not int or steps not in ((20, 40) if fixed else (10,)):
        raise ValueError("invalid chunk for profile")
    seeds = [0] if profile == "launch" else NATIVE_SEEDS
    if profile == "preview":
        seeds = SEEDS
    if "preview_seed" in settings:
        seed = settings["preview_seed"]
        if profile != "preview" or type(seed) is not int or seed not in SEEDS:
            raise ValueError("preview_seed requires preview and a single seed from 0, 1, 3")
        seeds = [seed]
    durations = {t: min(s, 180) for t, s in TASKS.items()} if fixed else TASKS
    calibration = profile == "calibration"
    if calibration:
        if set(names) - set(CALIBRATION_MODELS):
            raise ValueError("only Astra, Dream-1 and MolmoAct2 are in calibration")
        seeds = CALIBRATION_SEEDS
    seconds = settings.get("calibration_seconds", CALIBRATION_SECONDS)
    if "calibration_seconds" in settings and (
        not calibration
        or type(seconds) is not int
        or not CALIBRATION_SECONDS <= seconds <= MAX_CALIBRATION_SECONDS
        or seconds % 2
    ):
        raise ValueError("calibration_seconds requires calibration and an even integer from 180 to 600")
    rules = RULES.copy() if profile in ORDER_PROFILES else {}
    if profile == "preview":
        rules = preview_rules()
    elif calibration and seconds > CALIBRATION_SECONDS:
        rules["no_progress_s"] = 120
    if profile in ORDER_PROFILES:
        if calibration:
            rules["fold_progress"] = True
        if steps != 40:
            raise ValueError("work orders require 40 ticks per language decision")
        durations = (
            {task: preview_seconds(task) for task in TASKS} if not calibration else dict.fromkeys(TASKS, seconds)
        )
    if "preview_task" in settings:
        task = settings["preview_task"]
        if profile != "preview" or not isinstance(task, str) or task not in TASKS:
            raise ValueError("preview_task requires a registered preview task")
        durations = {task: durations[task]}
    if "calibration_case" in settings:
        case = settings["calibration_case"]
        if (
            not calibration
            or len(names) != 1
            or not isinstance(case, dict)
            or set(case) != {"task", "seed"}
            or not isinstance(case["task"], str)
            or case["task"] not in TASKS
            or type(case["seed"]) is not int
            or case["seed"] not in CALIBRATION_SEEDS
        ):
            raise ValueError("calibration_case requires calibration, one model, a YAM task and seed 8 or 9")
        seeds = [case["seed"]]
        durations = {case["task"]: seconds}
    rows = registry(include_local=True)
    for name in CHAT:
        row = rows[name]
        if fixed:
            row.update(
                chunk_ticks=steps,
                fixed_chunk=True,
                history_turns=FIXED_HISTORY_TURNS,
                cache_task=row["adapter"] == "responses",
            )
        if row["adapter"] == "responses":
            row["cache_rates"] = {
                "read": 0.4,
                "30m": row["usd_per_million"][0] * 1.25,
                "12h": row["usd_per_million"][0] * 2.5,
            }
    if (set(settings.get("models", {})) | set(names)) - rows.keys() or not names or len(set(names)) != len(names):
        raise ValueError("unknown or duplicate model")
    if any(backend not in spec(task_id).backends for task_id in durations):
        raise ValueError(f"{backend} is not supported by every selected task")
    for k in set(settings) - {"models", "profile", "calibration_case", "preview_seed", "preview_task", "backend"}:
        number(settings[k], integer=k != "max_usd")
    dependencies = package_versions(
        (
            "inspect-robots",
            "inspect-robots-agent",
            "inspect-robots-yam",
            "dreamlabs-client",
            "openai",
            "imageio",
            "imageio-ffmpeg",
            "mujoco",
            "mink",
            "trimesh",
            "pillow",
            "scipy",
            *(("newton", "warp-lang") if backend == "steel" else ()),
        )
    )
    models = {}
    for name in dict.fromkeys([*names, *settings.get("models", {})]):
        row = rows[name]
        opt = settings.get("models", {}).get(name, {})
        source = CHECKPOINTS["praxis"] if name == "praxis-1-yam-nvfp4" else INSPECT.get(name, {})
        local = isinstance(opt, dict) and opt.get("transport") == "local"
        if name == "g0.5" and not local:
            raise ValueError("G0.5 requires local transport")
        if name in LOCAL and local:
            key, horizon, norm = LOCAL[name]
            source = SNAPSHOTS[key]
            row.update(
                checkpoint=source["checkpoint"],
                source="https://huggingface.co/" + source["checkpoint"],
                chunk_ticks=round(horizon * 20 / 30),
                native_steps=horizon,
                norm_tag=norm,
                status="local Open Track",
                worker=worker_spec(key),
                auxiliary={k: AUX[k]["revision"] for k in auxiliary(key, audit=False)},
            )
        if name == "molmoact2" and local:
            source = SNAPSHOTS[name]
            row.update(
                checkpoint=source["checkpoint"],
                source="https://huggingface.co/" + source["checkpoint"],
                dtype="float32",
                norm_tag=NORM_TAG,
                flow_steps=10,
                vram_gb=48,
            )
            dependencies.update(package_versions(MOLMO_PACKAGES))
        if "revision" in source and isinstance(opt, dict):
            opt = {"revision": source["revision"], **opt}
        if name not in names:
            requirements(row, opt)
            continue
        if fixed and name in CHAT and "chunk_ticks" in opt:
            raise ValueError("use llm_chunk_steps for the entire profile")
        missing = requirements(row, opt) + [k for k in ("max_calls", "max_usd") if k not in settings]
        needs = ["imageio", "imageio-ffmpeg", "mujoco", "mink", "trimesh", "pillow"]
        if backend == "steel":
            needs += ["newton", "warp-lang"]
        needs += {
            "praxis": ["scipy"],
            "dream": ["dreamlabs-client"],
            "yam-act": ["inspect-robots", "inspect-robots-yam"],
            "openrouter": ["inspect-robots-agent"],
            "anthropic": ["inspect-robots-agent"],
            "responses": ["inspect-robots-agent", "openai"],
        }[row["adapter"]]
        if opt.get("transport") == "local":
            if name == "molmoact2":
                key = name
                needs.extend(MOLMO_PACKAGES)
            else:
                key = LOCAL[name][0]
                if not interpreter(key).is_file():
                    missing.append(f"install {key} worker")
                for asset, path in auxiliary(key, audit=False).items():
                    if not all((path / f).is_file() for f in AUX[asset]["files"]):
                        missing.append(f"run deploybench yam assets {key}")
                        break
            directory = location(key)
            if not all((directory / f).is_file() for f in source["files"]):
                missing.append(f"run deploybench yam download {key}")
        missing.extend(f"install {pkg}" for pkg in needs if not dependencies[pkg])

        row["tasks"] = list(durations)
        models[name] = {**row, "options": opt, "blockers": missing, "estimate": estimate(row, opt, durations, seeds)}
    servers = [m["options"]["server"].rstrip("/") for m in models.values() if "server" in m["options"]]
    if len(set(servers)) != len(servers):
        raise ValueError("each served checkpoint requires a distinct /act server")
    exp = experiments.prepare(
        {
            "conditions": {
                task.split("-")[0]: dict(
                    task=task,
                    controller="expert",
                    robot=ROBOT,
                    backend=backend,
                    **({"seconds": durations[task]} if fixed else {}),
                )
                for task in durations
            },
            "seeds": {"development": seeds},
        },
        "development",
    )
    tasks = {c["args"][1]: c for c in exp["conditions"].values()}
    if {k: v["seconds"] for k, v in tasks.items()} != durations:
        raise ValueError("native protocol duration changed")
    if profile in ORDER_PROFILES:
        from .orders import preview_config, target

        for task, condition in tasks.items():
            # Native CLI arguments would execute a different workload.
            del condition["args"]
            condition.update(
                task=task,
                order=PREVIEW_ORDERS[task],
                target=target(task),
                config_hash=digest(preview_config(task, condition["seconds"]).to_dict()),
            )
    root = Path(__file__).parents[1]
    code = digest({str(f.relative_to(root)): hashlib.sha256(f.read_bytes()).hexdigest() for f in root.rglob("*.py")})
    estimates = [m["estimate"]["total"] for m in models.values()]
    warnings = []
    for name, m in models.items():
        for kind in ("call", "spend"):
            if m["estimate"][f"within_estimated_{kind}_limit"] is False:
                warnings.append(f"{name}: projected {kind} limit exceeded")
    if sum(e["calls"] for e in estimates) > settings.get("max_calls", math.inf):
        warnings.append("cohort: projected call limit exceeded")
    if sum(e["estimated_usd"] or 0 for e in estimates) > settings.get("max_usd", math.inf):
        warnings.append("cohort: projected spend limit exceeded")
    goals = {}
    for task in tasks:
        if profile not in ORDER_PROFILES:
            goals[task] = task_brief(task)
            continue
        goal = (
            f"{PREVIEW_GOALS[task]} Finish quickly within {durations[task]:g} simulated seconds. No replacement stock."
        )
        if (window := progress_timeout(rules, task)) is not None:
            milestone = "a new crease lock" if task == "BoxFolding-v0" else "a new high in accepted units"
            goal += f" The order stops after {window:g} active seconds without {milestone}."
        goals[task] = goal
    return dict(
        budget_warnings=warnings,
        version="deploybench.yam/9",
        rules=rules,
        profile=profile,
        estimated_calls=sum(e["calls"] for e in estimates),
        estimated_usd=sum(e["estimated_usd"] for e in estimates)
        if all(e["estimated_usd"] is not None for e in estimates)
        else None,
        unpriced_models=[k for k, m in models.items() if m["estimate"]["total"]["estimated_usd"] is None],
        group=(f"YAM-5-{profile}-{steps}" if fixed else "YAM-5")
        + ("-steel" if backend == "steel" else "")
        + (f"-{settings['preview_task']}" if "preview_task" in settings else "")
        + (f"-seed-{seeds[0]}" if "preview_seed" in settings else ""),
        level="preview" if profile in ORDER_PROFILES else "default",
        reference=None if calibration else "expert",
        weight_per_task=1 / len(tasks),
        nominal_sessions=len(tasks) * len(seeds) * (len(models) + (not calibration)),
        ready_models=[key for key, row in models.items() if not row["blockers"]],
        excluded_models=[key for key, row in models.items() if row["blockers"]],
        robot=ROBOT,
        control_hz=20,
        clock="paused_world",
        seeds=seeds,
        tasks=tasks,
        models=models,
        cameras=YAM_CAMERAS,
        settings=settings,
        software=exp["software"],
        source_hash=code,
        assets=asset_identity(),
        packages=dependencies,
        agent=dict(
            default_temperature=0.0,
            history=True,
            reasoning_effort_responses="low",
            chunk_steps=steps,
            history_turns=FIXED_HISTORY_TURNS if fixed else None,
            prompt=system_prompt(n_arms=2, chunk_steps=steps, fixed=fixed),
            goals=goals,
            tools=fixed_tools() if fixed else TOOLS,
            max_tokens=512,
        ),
        jobs=[
            dict(model=m, task=t, seed=s)
            for m in (names if calibration else ["expert", *names])
            for t in tasks
            for s in seeds
        ],
    )
