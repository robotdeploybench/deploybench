"""Watch a scripted expert in MuJoCo.

    python -m deploybench.scripts.watch                                  # the default view (ArtichokeLoading-v0), 120 s
    python -m deploybench.scripts.watch --seed 3 --seconds 20
    python -m deploybench.scripts.watch --headless                       # no window, as fast as the CPU allows
    python -m deploybench.scripts.watch --task BoxPacking-v0
    python -m deploybench.scripts.watch --task ScrewSorting-v0
    python -m deploybench.scripts.watch --task CamshaftTending-v0        # plain MuJoCo viewer, no insets

The task and selected robot determine which camera insets appear. Press R to
restart with the same seed, or close the window to finish. Interactive previews
write no run directory. Headless and fallback sessions write under ``runs/watch``.
These sessions are for development.
"""

from __future__ import annotations

import argparse

from deploybench.scripts import viewer


def main(argv: list[str] | None = None) -> int:
    from deploybench.registry import registered_tasks, spec

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    viewable = [t for t in registered_tasks() if spec(t).viewer]
    parser.add_argument("--task", default="ArtichokeLoading-v0", choices=viewable, help="the task to show")
    viewer.add_arguments(parser)
    args = parser.parse_args(argv)
    return viewer.watch(args.task, args)


if __name__ == "__main__":
    raise SystemExit(main())
