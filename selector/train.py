"""Train the five-way COIN prompt selector."""
import argparse
import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

ROOT = Path(__file__).resolve().parent


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).float()
    return (last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)


class BiEncoder(torch.nn.Module):
    def __init__(self, model_name: str):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(model_name)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        emb = mean_pool(out.last_hidden_state, attention_mask)
        return F.normalize(emb, dim=-1)


class PromptDataset(Dataset):
    def __init__(self, prompts: list[str], labels: list[int]):
        self.prompts = prompts
        self.labels = labels

    def __len__(self) -> int:
        return len(self.prompts)

    def __getitem__(self, i: int):
        return self.prompts[i], self.labels[i]


def encode(model: BiEncoder, tokenizer, texts: list[str], device, max_length: int) -> torch.Tensor:
    batch = tokenizer(
        texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt"
    ).to(device)
    return model(batch["input_ids"], batch["attention_mask"])


@torch.no_grad()
def evaluate(model, tokenizer, prompts, labels, candidate_descriptions, device, max_length):
    """Route each prompt among candidate_descriptions; labels index into that list."""
    model.eval()
    desc_emb = encode(model, tokenizer, candidate_descriptions, device, max_length)
    preds = []
    for i in range(0, len(prompts), 64):
        emb = encode(model, tokenizer, prompts[i : i + 64], device, max_length)
        preds.extend((emb @ desc_emb.T).argmax(dim=-1).tolist())
    preds = np.array(preds)
    labels = np.array(labels)
    n_cand = len(candidate_descriptions)
    confusion = np.zeros((n_cand, n_cand), dtype=int)
    for t, p in zip(labels, preds):
        confusion[t, p] += 1
    return float((preds == labels).mean()), confusion, preds.tolist()


def print_confusion(confusion: np.ndarray, expert_keys: list[str]) -> None:
    width = max(len(k) for k in expert_keys) + 2
    header = " " * width + "".join(f"{k[:12]:>14}" for k in expert_keys)
    print(header)
    for i, key in enumerate(expert_keys):
        if confusion[i].sum() == 0:
            continue
        row = "".join(f"{c:>14}" for c in confusion[i])
        acc = confusion[i, i] / confusion[i].sum()
        print(f"{key:<{width}}{row}   ({acc:.0%})")


def train(model, tokenizer, train_ds, train_descriptions, args, device, val=None):
    """CE over cosine similarities to the training experts' descriptions.

    val: optional (prompts, labels) used to keep the best checkpoint.
    """
    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = len(loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(0.1 * total_steps), total_steps
    )

    best_acc, best_state = -1.0, None
    epoch_seconds = []
    train_start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        epoch_start = time.perf_counter()
        model.train()
        epoch_loss, n_correct, n_seen = 0.0, 0, 0
        for prompts, labels in loader:
            labels = labels.to(device)
            prompt_emb = encode(model, tokenizer, list(prompts), device, args.max_length)
            # re-encode descriptions as the shared encoder learns
            desc_emb = encode(model, tokenizer, train_descriptions, device, args.max_length)
            logits = prompt_emb @ desc_emb.T / args.temperature
            loss = F.cross_entropy(logits, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()

            epoch_loss += loss.item() * len(labels)
            n_correct += (logits.argmax(dim=-1) == labels).sum().item()
            n_seen += len(labels)

        elapsed = time.perf_counter() - epoch_start
        epoch_seconds.append(elapsed)
        msg = (
            f"epoch {epoch:>2}/{args.epochs}  loss {epoch_loss / n_seen:.4f}  "
            f"train_acc {n_correct / n_seen:.3f}  epoch_seconds {elapsed:.2f}"
        )
        if val is not None:
            val_acc, _, _ = evaluate(
                model, tokenizer, val[0], val[1], train_descriptions, device, args.max_length
            )
            msg += f"  val_acc {val_acc:.3f}"
            if val_acc >= best_acc:
                best_acc = val_acc
                best_state = copy.deepcopy(model.state_dict())
        print(msg)

    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"restored best checkpoint (val_acc {best_acc:.3f})")

    total_seconds = time.perf_counter() - train_start
    print(f"training_time_seconds {total_seconds:.2f}")
    return {
        "training_seconds": total_seconds,
        "epoch_seconds": epoch_seconds,
        "best_val_acc": None if best_state is None else best_acc,
    }


def prediction_records(indices, preds, prompts, labels, expert_keys):
    """Per-example records: dataset index (line number in prompts.jsonl) + true/pred."""
    return [
        {
            "index": idx,
            "prompt": prompts[idx],
            "true_index": labels[idx],
            "true": expert_keys[labels[idx]],
            "pred_index": p,
            "pred": expert_keys[p],
        }
        for idx, p in zip(indices, preds)
    ]


def stratified_split(
    labels: list[int],
    fractions=(0.7, 0.1, 0.2),
    seed: int = 42,
    required_test_indices: set[int] | None = None,
):
    rng = random.Random(seed)
    required_test_indices = required_test_indices or set()
    by_class: dict[int, list[int]] = {}
    for i, y in enumerate(labels):
        by_class.setdefault(y, []).append(i)
    splits = ([], [], [])
    for idxs in by_class.values():
        required = [i for i in idxs if i in required_test_indices]
        remaining = [i for i in idxs if i not in required_test_indices]
        rng.shuffle(remaining)
        n = len(idxs)
        n_train, n_val = round(fractions[0] * n), round(fractions[1] * n)
        n_test = n - n_train - n_val
        n_extra_test = max(0, n_test - len(required))
        splits[0].extend(remaining[:n_train])
        splits[1].extend(remaining[n_train : n_train + n_val])
        splits[2].extend(required + remaining[n_train + n_val : n_train + n_val + n_extra_test])
    return splits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-name", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--data", default=str(ROOT / "data/prompts.jsonl"))
    parser.add_argument("--experts", default=str(ROOT / "data/experts.json"))
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--temperature", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.max_length = 64
    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0 or args.temperature <= 0:
        parser.error("Epochs, batch size, learning rate and temperature must be positive.")

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(args.output_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        parser.error("Choose an empty output directory.")
    out_dir.mkdir(parents=True, exist_ok=True)

    experts = json.loads(Path(args.experts).read_text())
    expert_keys = [e["key"] for e in experts]
    descriptions = [e["description"] for e in experts]
    key_to_idx = {k: i for i, k in enumerate(expert_keys)}
    rows = [json.loads(line) for line in Path(args.data).read_text().splitlines() if line.strip()]
    rows = [r for r in rows if r["expert"] in key_to_idx]
    prompts = [r["prompt"] for r in rows]
    labels = [key_to_idx[r["expert"]] for r in rows]

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = BiEncoder(args.model_name).to(device)

    print(f"device={device}  experts={expert_keys}  n_prompts={len(prompts)}")

    # hold out the first prompt for each expert as its canonical example
    first_by_label = {}
    for i, y in enumerate(labels):
        first_by_label.setdefault(y, i)
    forced_test_idx = set(first_by_label.values())
    train_idx, val_idx, test_idx = stratified_split(
        labels, seed=args.seed, required_test_indices=forced_test_idx
    )
    train_ds = PromptDataset([prompts[i] for i in train_idx], [labels[i] for i in train_idx])
    val = ([prompts[i] for i in val_idx], [labels[i] for i in val_idx])
    test = ([prompts[i] for i in test_idx], [labels[i] for i in test_idx])

    baseline_acc, _, _ = evaluate(
        model, tokenizer, test[0], test[1], descriptions, device, args.max_length
    )
    print(f"\nbaseline (untrained) test accuracy: {baseline_acc:.3f}\n")

    timing = train(model, tokenizer, train_ds, descriptions, args, device, val=val)

    acc, confusion, test_preds = evaluate(
        model, tokenizer, test[0], test[1], descriptions, device, args.max_length
    )
    print(f"\ntest accuracy (70/10/20): {acc:.3f}\n")
    print_confusion(confusion, expert_keys)
    f1 = {
        key: float(2 * confusion[i, i] / (confusion[i].sum() + confusion[:, i].sum()))
        for i, key in enumerate(expert_keys)
    }
    metrics = {
        "experiment": "split",
        "model_name": args.model_name,
        "baseline_test_acc": baseline_acc,
        "test_acc": acc,
        "test_f1": f1,
        "training_seconds": timing["training_seconds"],
        "epoch_seconds": timing["epoch_seconds"],
        "best_val_acc": timing["best_val_acc"],
        "confusion": confusion.tolist(),
        "split": "stratified 70/10/20 with first prompt of each expert forced into test",
        "split_sizes": [len(train_idx), len(val_idx), len(test_idx)],
        "forced_test_indices": sorted(forced_test_idx),
        "predictions": prediction_records(test_idx, test_preds, prompts, labels, expert_keys),
    }

    model.backbone.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    (out_dir / "experts.json").write_text(json.dumps(experts, indent=2))
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"\nsaved model + metrics to {out_dir}")


if __name__ == "__main__":
    main()
