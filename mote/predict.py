"""Generate an answer from a clip of cached SigLIP2 features."""
import argparse

import torch

from .coin import TASKS
from .model import BASE, VideoMoTE


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--base", default=BASE)
    p.add_argument("--active-experts", type=int, nargs="+", help="expert IDs in a legacy adapter")
    p.add_argument("--features", required=True, help="feature tensor for the observed clip")
    p.add_argument("--prompt", required=True)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--task", choices=TASKS)
    group.add_argument("--route", type=int, help="explicit expert ID for custom tasks")
    group.add_argument("--selector", help="trained prompt selector directory")
    args = p.parse_args()
    if args.selector:
        from selector.router import Router
        key = Router(args.selector).route(args.prompt)["expert"]
        # map selector keys to the decoder's fixed route IDs
        route = ("current_step", "next_step", "task", "procedure", "task_procedure").index(key)
    elif args.task:
        route = TASKS.index(args.task)
    else:
        route = args.route
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = VideoMoTE(args.base, args.checkpoint, dtype, active_experts=args.active_experts).to(device).eval()
    features = torch.load(args.features, map_location="cpu", weights_only=True)
    print(model.predict(args.prompt, features, route))


if __name__ == "__main__":
    main()
