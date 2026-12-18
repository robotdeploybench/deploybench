"""Expert collection scenarios declared by registered tasks."""

from deploybench.core.registry import _resolve, build, registered_tasks, spec

FPS = 30
ROBOT = "i2rt_yam_bimanual"


def scenarios():
    registered = {}
    for task_id in registered_tasks():
        task = spec(task_id)
        for demo in task.demos:
            if demo.name in registered:
                raise ValueError(f"Duplicate demonstration name {demo.name!r}")
            registered[demo.name] = (task, demo)
    return registered


SCENARIOS = scenarios()
TASKS = {name: demo.prompt for name, (_, demo) in SCENARIOS.items()}


def check_station(task, robot, backend):
    definition, demo = SCENARIOS[task]
    choices = demo.robots or definition.robots
    if robot is None:
        robot = ROBOT if ROBOT in choices else choices[0]
    if robot not in choices:
        raise ValueError(f"{task} does not support {robot!r}. Choose from {', '.join(choices)}.")
    if backend not in definition.backends:
        raise ValueError(f"{task} does not support {backend}")
    return robot


def station(task, *, fps=FPS, backend="mujoco", robot=None):
    robot = check_station(task, robot, backend)
    definition, demo = SCENARIOS[task]
    config = _resolve(demo.configure)(definition.id) if demo.configure else None
    factory = _resolve(demo.expert)
    env = build(definition.id, robot=robot, task_cfg=config, control_dt=1 / fps, backend=backend)
    return env, factory
