"""DeployBench: real tasks brought into simulation to test how ready robot policies are for deployment.

The core package is simulator-free. Simulated tasks live behind optional extras, e.g.
``pip install "deploybench[mujoco]"``, and are created by versioned ID::

    import deploybench
    env = deploybench.make("ArtichokeLoading-v0", allow_development=True)

Importing ``deploybench`` never imports a simulator, torch or a third-party benchmark.
"""

from deploybench.core.registry import DemoSpec, TaskSpec, make, register, registered_tasks, spec

__version__ = "0.1.0"

__all__ = ["DemoSpec", "TaskSpec", "__version__", "make", "register", "registered_tasks", "spec"]
