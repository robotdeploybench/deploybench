"""Finite YAM work orders. The native configurations and their judges remain the defaults."""

from dataclasses import dataclass, replace

from deploybench.core.registry import _resolve, spec
from deploybench.tasks.common.runner import level_config, make_controller

from .design import CALIBRATION_SECONDS, PREVIEW_ORDERS, preview_seconds


@dataclass(frozen=True)
class Progress:
    """Post-step evidence for the episode monitor, never a policy observation."""

    units: int
    complete: bool
    waiting: bool = False
    irreversible: bool = False
    locks: int = 0


def target(task: str) -> int:
    order = PREVIEW_ORDERS[task]
    if task == "ScrewSorting-v0":
        return len(order["lengths_mm"]) * order["per_length"]
    if task == "CamshaftTending-v0":
        return 2 * order["per_side"]
    return order["heads"] if task == "ArtichokeLoading-v0" else order["boxes"]


def preview_config(task: str, seconds: float | None = None):
    """Build a fresh, replayable work order without importing any simulator."""
    order = PREVIEW_ORDERS[task]
    # Short offline recordings use the same stock and assist timers as a full order.
    timeout = float(max(CALIBRATION_SECONDS, preview_seconds(task) if seconds is None else seconds))
    if task == "BoxFolding-v0":
        cfg = level_config(task, order["fixture"])
        cfg.blank.timeout_s = timeout
        return cfg

    cfg = _resolve(spec(task).config)()
    if task == "ArtichokeLoading-v0":
        cfg.artichoke.pile_init = order["heads"]
        cfg.artichoke.pile_target = 0
        cfg.seat_radius_m = 0.030
        cfg.artichoke.require_upright = True
    elif task == "BoxPacking-v0":
        cfg.order_mode = True
        cfg.carton.layers = order["layers"]
        cfg.carton.capacity = order["boxes"]
        cfg.supply.cols, cfg.supply.layers = 3, 2  # six supplied per arm
        # The operator never replaces a lost unit or removes a recoverable
        # misplacement before the order ends. The native session keeps its assists.
        cfg.supply.restock_s = cfg.judge.rework_s = cfg.judge.loose_recycle_s = timeout
        if cfg.carton.capacity != 2 * cfg.supply_per_side:
            raise ValueError("packing supply must match the work order")
    elif task == "ScrewSorting-v0":
        if [round(s.shank_len * 1000) for s in cfg.screws.types] != order["lengths_mm"]:
            raise ValueError("screw lengths must match the work order")
        cfg = replace(
            cfg,
            screws=replace(cfg.screws, batch_per_type=order["per_length"]),
            judge=replace(cfg.judge, loose_s=timeout),
            order_mode=True,
        )
    elif task == "CamshaftTending-v0":
        if cfg.rack.n_slots != order["per_side"]:
            raise ValueError("rack size must match the work order")
        cfg.supply.refill_below = 0
        cfg.require_end_journals = True
    return cfg


def preview_expert(task: str):
    """Use the task's registered expert, calibrated for the finite batch."""
    if task == "ScrewSorting-v0":
        from deploybench.tasks.screw_sorting.expert import ExpertConfig, ScriptedExpert

        # Slower wrist rotation keeps the small fasteners from slipping in transit.
        return ScriptedExpert(ExpertConfig(turn_speed=1.5))
    view = _resolve(spec(task).viewer)
    fixture = PREVIEW_ORDERS[task].get("fixture")
    return make_controller(view.level_experts[fixture] if fixture else view.expert)


def check_stock(task: str, env) -> None:
    """Reject a short batch after settling, before a model receives any observation."""
    p = env.process
    count = int(p.active) if task == "BoxFolding-v0" else int(p.active.sum())
    if count != target(task):
        raise ValueError(f"{task} settled with {count} units instead of {target(task)}")
    if task == "CamshaftTending-v0" and (p.rack_stock < 0).any():
        raise ValueError("expected five shafts in each rack")


def progress(task: str, env) -> Progress:
    """Use the live judges, including revoked credit and final stability checks.

    End an incomplete order early only when no more units can be earned.
    A bad placement that can be corrected stays in play.
    """
    p = env.process
    goal = target(task)
    if task == "ArtichokeLoading-v0":
        n = p.counts["loaded"]
        if n == goal:
            return Progress(n, True)
        pending = p.pending
        if not pending.any():
            return Progress(n, False, irreversible=True)
        return Progress(n, False, waiting=bool((p.snapshot().hole_of[pending] >= 0).all()))
    if task == "BoxPacking-v0":
        n = p.carton_count
        return Progress(
            n, p.done and n == goal, waiting=p.awaiting_finish, irreversible=n < goal and n == int(p.active.sum())
        )
    if task == "ScrewSorting-v0":
        n = p.counts["correct"]
        return Progress(n, p.done and n == goal, waiting=n == goal and not p.done, irreversible=p.done and n < goal)
    if task == "CamshaftTending-v0":
        limit = PREVIEW_ORDERS[task]["per_side"]
        n = sum(min(limit, count) for count in p.loaded_by_rack)
        if n == goal:
            return Progress(n, True)
        pending = p.pending
        if not pending.any():
            return Progress(n, False, irreversible=True)
        return Progress(n, False, waiting=bool(p.snapshot().seated[pending].all()))
    if not env.cfg.jig.enabled:
        raise ValueError("the folding order requires the jig")
    return Progress(
        p.retained_folds,
        p.retained_folds == goal,
        waiting=p.active and p.counts["folded"] > 0,
        irreversible=p.failed_blanks > 0,
        locks=p.counts["locked"],
    )
