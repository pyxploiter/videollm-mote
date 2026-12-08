"""Train or evaluate VideoLLM-MoTE on the five COIN tasks."""
import argparse
import json
import math
import os
import random
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from tqdm import tqdm
from transformers import get_cosine_schedule_with_warmup, set_seed

from .coin import MAX_FRAMES, TASKS, load_examples, score
from .model import BASE, VideoMoTE


@dataclass(frozen=True)
class TrainingExample:
    path: Path
    prompt: str
    text: str
    route: int

    def features(self):
        return torch.load(self.path, map_location="cpu", weights_only=True)[:MAX_FRAMES]

    def answer(self):
        return self.text


def epoch_examples(buckets, rank, world, seed):
    # replay the same task schedule on each rank
    rng = random.Random(seed)
    pools = [bucket.copy() for bucket in buckets]
    for pool in pools:
        rng.shuffle(pool)
    positions = [0] * len(pools)
    remaining = list(map(len, pools))
    for _ in range(math.ceil(sum(remaining) / world)):
        route = rng.choices(range(len(pools)), weights=remaining)[0]
        pool = pools[route]
        for worker in range(world):
            if positions[route] == len(pool):
                # fill the rank group when its task bucket runs out
                rng.shuffle(pool)
                positions[route] = 0
            example = pool[positions[route]]
            positions[route] += 1
            remaining[route] = max(0, remaining[route] - 1)
            if worker == rank:
                yield example


def train(model, buckets, args, device, rank, world):
    model.decoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    network = model
    if world > 1:
        network = DistributedDataParallel(model, device_ids=[device.index], find_unused_parameters=True)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-4, weight_decay=0)
    microsteps = math.ceil(sum(map(len, buckets)) / world)
    updates = math.ceil(microsteps / args.accumulate) * args.epochs
    # reserve at least one update after warmup
    warmup = min(math.ceil(0.05 * updates), updates - 1)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup, updates)
    for epoch in range(args.epochs):
        network.train()
        examples = epoch_examples(buckets, rank, world, args.seed + epoch)
        progress = tqdm(examples, total=microsteps, desc=f"Epoch {epoch + 1}", disable=rank != 0)
        for i, example in enumerate(progress):
            # scale the loss by the actual accumulation group size
            size = min(args.accumulate, microsteps - (i // args.accumulate) * args.accumulate)
            loss = network(example.prompt, example.features(), example.route, example.answer())
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite loss at epoch {epoch + 1}, sample {i + 1}.")
            (loss / size).backward()
            if (i + 1) % args.accumulate == 0 or i + 1 == microsteps:
                torch.nn.utils.clip_grad_norm_(network.parameters(), 1)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
        if rank == 0:
            print(f"Finished epoch {epoch+1}/{args.epochs}", flush=True)
    if rank == 0:
        model.save_pretrained(args.output)


def evaluate(model, buckets, rank, world, device):
    model.eval()
    metrics = {}
    for route, bucket in enumerate(buckets):
        if route not in model.active_experts:
            continue
        # use activity labels for task recognition and step labels for the other routes
        vocabulary = buckets[2] if route == 2 else buckets[0]
        labels = {e.steps[0].lower() for e in vocabulary}
        correct = total = 0
        for e in tqdm(bucket[rank::world], desc=TASKS[route], disable=rank != 0):
            text = model.predict(e.prompt, e.features(), route)
            hits, count = score(e, text, labels)
            correct += hits
            total += count
        counts = torch.tensor([correct, total], device=device)
        if world > 1:
            dist.all_reduce(counts)
        hits, count = counts.tolist()
        metrics[TASKS[route]] = 100 * hits / count
    if not metrics:
        raise ValueError("This checkpoint has no active COIN task experts.")
    metrics["average"] = sum(metrics.values()) / len(metrics)
    if rank == 0:
        print(json.dumps(metrics, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["train", "evaluate", "extend", "remove"])
    for key in ["annotations", "metadata", "features"]:
        parser.add_argument("--" + key, type=Path)
    parser.add_argument("--base", default=BASE)
    parser.add_argument("--checkpoint", help="parent or evaluation PEFT adapter")
    parser.add_argument("--output", type=Path, help="directory for the resulting adapter")
    parser.add_argument("--active-experts", type=int, nargs="+", help="expert IDs in a legacy adapter or fresh model")
    parser.add_argument("--add-expert", type=int, help="new expert ID for extend")
    parser.add_argument("--remove-expert", type=int, help="expert ID to delete")
    parser.add_argument("--examples", type=Path, help="JSONL training examples for a new non-COIN task")
    parser.add_argument("--epochs", type=int, help="defaults to 10 for train and 5 for extend")
    parser.add_argument("--accumulate", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    extending = args.mode == "extend"
    removing = args.mode == "remove"
    training = args.mode == "train" or extending
    if args.epochs is None:
        args.epochs = 5 if extending else 10
    if training and (args.epochs < 1 or args.accumulate < 1):
        parser.error("Training requires positive epochs and accumulation.")
    if args.mode == "train" and args.checkpoint:
        parser.error("Use extend to train an expert from a checkpoint.")
    if args.mode != "train" and not args.checkpoint:
        parser.error(f"{args.mode} requires --checkpoint.")
    if (args.add_expert is not None) != extending or (args.remove_expert is not None) != removing:
        parser.error("Use --add-expert with extend and --remove-expert with remove.")
    if args.examples and not extending:
        parser.error("--examples is only supported with extend.")
    if extending and not args.examples and args.add_expert not in range(len(TASKS)):
        parser.error("Non-COIN experts require --examples.")
    if not (removing or args.examples) and not all((args.annotations, args.metadata, args.features)):
        parser.error("COIN requires --annotations, --metadata and --features.")
    if (training or removing) and not args.output:
        parser.error(f"{args.mode} requires --output.")
    if args.output and args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("Choose an empty output directory.")
    world = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    if removing and world != 1:
        parser.error("Run remove in one process.")
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0))) if torch.cuda.is_available() else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = True
    if world > 1:
        if device.type != "cuda":
            parser.error("Multi-process training and evaluation require CUDA.")
        dist.init_process_group("nccl")
    try:
        set_seed(args.seed)
        dtype = torch.bfloat16 if device.type == "cuda" and not removing else torch.float32
        model = VideoMoTE(args.base, args.checkpoint, dtype=dtype,
                          active_experts=args.active_experts, add_expert=args.add_expert)
        if removing:
            model.remove_expert(args.remove_expert)
            model.save_pretrained(args.output)
            return
        model.to(device)
        if args.examples:
            rows = [json.loads(line) for line in args.examples.read_text().splitlines() if line.strip()]
            if not rows:
                parser.error("--examples must contain at least one training example.")
            buckets = [[TrainingExample(args.examples.parent / row["features"], row["prompt"],
                                        row["answer"], args.add_expert) for row in rows]]
        else:
            buckets = load_examples(args.annotations, args.metadata, args.features, "train" if training else "test")
            if extending:
                buckets = [buckets[args.add_expert]]
            elif training:
                buckets = [bucket for route, bucket in enumerate(buckets) if route in model.active_experts]
                if not buckets or any(route >= len(TASKS) for route in model.active_experts):
                    parser.error("Training on COIN requires valid COIN expert IDs.")
        if training:
            train(model, buckets, args, device, rank, world)
        else:
            evaluate(model, buckets, rank, world, device)
    finally:
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
