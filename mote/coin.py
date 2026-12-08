"""COIN examples, feature windows and the generated-answer metric."""
import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch
from Levenshtein import distance

TASKS = ("step", "next", "task", "procedure", "taskprocedure")
MAX_FRAMES = 1200
STEP = "What is the action in the video?"
NEXT = "What is the next action for the video?"
TASK = "What is the overall activity in the video?"
SHORT = " Format your answer concisely. No extra text output."
LIST = " Format your answer concisely, listing each action on a new line with a number prefix. No extra text output."


def task_name(text):
    text = "".join(" " + c.lower() if c.isupper() else c for c in text)
    # restore acronyms split by the camel-case conversion
    for old, new in ((" t v", " TV"), (" c d", " CD"), ("s i m", "SIM"),
                     ("n b a", "NBA"), ("s s d", "SSD"), ("r j45", "RJ45")):
        text = text.replace(old, new)
    return text.strip()


@dataclass(frozen=True)
class Example:
    path: Path
    start: int
    stop: int
    route: int
    prompt: str
    steps: tuple

    def features(self):
        frames = torch.load(self.path, map_location="cpu", weights_only=True, mmap=True)
        if self.stop > len(frames):
            raise ValueError(f"{self.path} contains fewer frames than its metadata reports.")
        return frames[self.start:min(self.stop, self.start + MAX_FRAMES)]

    def answer(self):
        lines = [text.capitalize() + "." for text in self.steps]
        if len(lines) == 1:
            return lines[0]
        return "\n".join(f"{i}. {line}" for i, line in enumerate(lines, 1))


def load_examples(annotations, metadata, features, split):
    database = json.loads(Path(annotations).read_text())["database"]
    videos = json.loads(Path(metadata).read_text())
    buckets = [[] for _ in TASKS]
    fixes = {"process (crop, fold) paper": "crop and fold paper",
             "try to press gun head, spray residual old grease": "try to press gun head to spray residual old grease"}
    for uid, video in database.items():
        if split not in video["subset"].lower() or uid not in videos:
            continue
        path = Path(features) / (uid + ".pt")
        last = round(2 * videos[uid]["duration"])
        def frame(t):
            return min(max(math.ceil(t * 2), 0), last)
        task = task_name(video["class"])
        def add(route, segment, prompt, steps):
            # include the end frame in the exclusive slice
            buckets[route].append(Example(
                path, frame(segment[0]), frame(segment[1]) + 1, route, prompt, tuple(steps)
            ))
        add(2, (video["start"], video["end"]), TASK + SHORT, [task])
        steps = video["annotation"]
        labels = [fixes.get(s["label"], s["label"]) for s in steps]
        for i, step in enumerate(steps):
            segment = step["segment"]
            add(0, segment, STEP + SHORT, labels[i:i+1])
            future = labels[i+1:i+6]
            if not future:
                continue
            add(1, segment, NEXT + SHORT, future[:1])
            query = NEXT + SHORT if len(future) == 1 else f"What is the next {len(future)} actions for the video?" + LIST
            add(3, segment, query, future)
            add(4, segment, f"To {task}, " + query[0].lower() + query[1:], future)
    if any(not bucket for bucket in buckets):
        raise ValueError(f"Incomplete COIN {split} split. Check annotation and feature coverage.")
    return buckets


def score(example, prediction, categories):
    def closest(text):
        return text if text in categories else min(categories, key=lambda c: (distance(text, c), c))
    if example.route < 3:
        return int(closest(prediction.lower().rstrip(".")) == example.steps[0].lower()), 1
    # compare only positions with both a prediction and a reference step
    pairs = list(zip(prediction.split("\n"), example.steps))
    return sum(closest(line.split(". ")[-1]) == label.lower() for line, label in pairs), len(pairs)
