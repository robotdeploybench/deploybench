"""The core package and every task's config/evidence card must import without a simulator."""

import subprocess
import sys

HEAVY = ("genesis", "torch", "trimesh", "mujoco", "mink")


def test_light_imports_pull_no_simulator():
    code = (
        "import sys, deploybench; "
        "deploybench.registered_tasks(); "
        "import deploybench.cli, deploybench.tasks.artichoke.config, deploybench.tasks.artichoke.params, "
        "deploybench.tasks.artichoke.assets.peeler, deploybench.tasks.artichoke.metrics, "
        "deploybench.tasks.artichoke.dynamics, deploybench.sim, "
        "deploybench.embodiments.menagerie, deploybench.core.assets, "
        "deploybench.tasks.artichoke.assets.blueprint, deploybench.tasks.artichoke.assets.artichoke, "
        "deploybench.tasks.common.card, deploybench.tasks.common.control, deploybench.tasks.common.envspec, "
        "deploybench.tasks.common.metrics, deploybench.tasks.common.process, deploybench.tasks.common.controllers, "
        "deploybench.tasks.artichoke.view, deploybench.tasks.artichoke.envspec, deploybench.metrics.aggregate, "
        "deploybench.tasks.box_packing.metrics, deploybench.tasks.screw_sorting.metrics, "
        "deploybench.tasks.camshaft.metrics, deploybench.tasks.box_packing.envspec, "
        "deploybench.tasks.screw_sorting.envspec, deploybench.tasks.camshaft.envspec; "
        f"print(','.join(m for m in {HEAVY!r} if m in sys.modules))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip()
    assert out == "", f"light imports pulled heavy modules: {out}"


def test_gymnasium_is_never_imported_by_the_core():
    code = (
        "import sys, deploybench; deploybench.registered_tasks(); import deploybench.cli; "
        "print('gymnasium' in sys.modules or 'deploybench.integrations.gymnasium' in sys.modules)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip()
    assert out == "False"
