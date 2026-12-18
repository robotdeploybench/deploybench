"""YAM expert demonstration collection."""

from importlib import import_module

FPS = 30
ROBOT = "i2rt_yam_bimanual"
TASKS = {
    "artichoke": "Load the artichokes into the empty holes.",
    "box_folding": "Fold the box.",
    "box_folding_jig": "Fold the box using the jig.",
    "box_packing": "Pack the green boxes into the open carton.",
    "camshaft": "Load the camshafts onto the conveyor.",
    "screw_sorting": "Sort the screws by length into the matching bins.",
}


def station(task, *, fps=FPS, backend="mujoco"):
    jig = task == "box_folding_jig"
    module = "deploybench.tasks." + task.removesuffix("_jig")
    if backend not in import_module(module).SPEC.backends:
        raise ValueError(f"{task} does not support {backend}")
    config = None
    if task == "artichoke":
        from deploybench.evaluation.orders import preview_config
        from deploybench.tasks.artichoke.planner import make_expert

        config = preview_config("ArtichokeLoading-v0")
        factory = make_expert
    elif jig:
        from deploybench.tasks.box_folding.config import BoxFoldingConfig, JigConfig
        from deploybench.tasks.box_folding.expert_jig import make_expert

        config = BoxFoldingConfig(jig=JigConfig(enabled=True))
        factory = make_expert
    else:
        expert = import_module(module + ".expert")
        factory = expert.make_expert if task == "box_folding" else expert.make_demo_expert
    env = import_module(module + ".env").make_env(robot=ROBOT, task_cfg=config, control_dt=1 / fps, backend=backend)
    return env, factory
