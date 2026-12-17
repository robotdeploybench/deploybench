"""Run a Dream-1 development session in simulation."""

from concurrent.futures import ThreadPoolExecutor

import dream

from deploybench.policies.dream1.controller import DreamController
from deploybench.policies.session import run_episodes


def create_controller(args, stack, preview):
    client = stack.enter_context(dream.DreamClient())
    live = None
    if args.live_robot_id:
        live = stack.enter_context(dream.LiveViewClient(args.live_robot_id, dream_client=client))
    worker = stack.enter_context(ThreadPoolExecutor(max_workers=1)) if args.viewer and live is None else None
    return DreamController(client, args.checkpoint, args.prompt, live, worker, preview=preview)


def run_dream1(args):
    run_episodes(args, create_controller)
