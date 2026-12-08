"""Select a COIN task expert for a prompt."""
import argparse
import json
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parent


class Router:
    def __init__(self, model_dir: str, experts_path: str | None = None,
                 device: str | None = None, max_length: int = 64):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModel.from_pretrained(model_dir).to(self.device).eval()

        if experts_path is None:
            candidate = Path(model_dir) / "experts.json"
            experts_path = candidate if candidate.exists() else ROOT / "data/experts.json"
        self.experts = json.loads(Path(experts_path).read_text())
        # encode expert descriptions once for reuse across prompts
        self.desc_emb = self._encode([e["description"] for e in self.experts])

    @torch.no_grad()
    def _encode(self, texts: list[str]) -> torch.Tensor:
        batch = self.tokenizer(
            texts, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt"
        ).to(self.device)
        out = self.model(**batch)
        mask = batch["attention_mask"].unsqueeze(-1).float()
        emb = (out.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        return F.normalize(emb, dim=-1)

    def route(self, prompt: str) -> dict:
        """Return the chosen expert plus similarity scores for all experts."""
        scores = (self._encode([prompt]) @ self.desc_emb.T).squeeze(0).tolist()
        ranked = sorted(zip(self.experts, scores), key=lambda x: -x[1])
        return {
            "expert": ranked[0][0]["key"],
            "name": ranked[0][0]["name"],
            "score": ranked[0][1],
            "scores": {e["key"]: s for e, s in ranked},
        }

    def route_batch(self, prompts: list[str]) -> list[str]:
        """Expert keys for a batch of prompts (argmax only, no score dict)."""
        idx = (self._encode(prompts) @ self.desc_emb.T).argmax(dim=-1).tolist()
        return [self.experts[i]["key"] for i in idx]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt", help="prompt to route")
    parser.add_argument("--model-dir", required=True,
                        help="trained selector directory")
    parser.add_argument("--experts", default=None, help="path to experts.json override")
    parser.add_argument("--benchmark-runs", type=int, default=0,
                        help="if >0, measure repeated single-prompt route() latency")
    parser.add_argument("--warmup-runs", type=int, default=10,
                        help="warmup route() calls before benchmark timing")
    args = parser.parse_args()

    load_start = time.perf_counter()
    router = Router(args.model_dir, experts_path=args.experts)
    load_seconds = time.perf_counter() - load_start
    result = router.route(args.prompt)
    print(f"-> {result['expert']} ({result['name']})")
    for key, score in result["scores"].items():
        print(f"   {key:<16} {score:.4f}")

    if args.benchmark_runs > 0:
        if args.warmup_runs > 0:
            for _ in range(args.warmup_runs):
                router.route(args.prompt)

        timings_ms = []
        for _ in range(args.benchmark_runs):
            start = time.perf_counter()
            router.route(args.prompt)
            timings_ms.append((time.perf_counter() - start) * 1000)

        timings_ms.sort()
        p95 = timings_ms[min(len(timings_ms) - 1, int(0.95 * len(timings_ms)))]
        print("\nbenchmark:")
        print(f"   model_load_and_expert_cache_ms {load_seconds * 1000:.2f}")
        print(f"   warmup_runs                   {args.warmup_runs}")
        print(f"   timed_runs                    {args.benchmark_runs}")
        print(f"   mean_route_ms                 {statistics.mean(timings_ms):.2f}")
        print(f"   median_route_ms               {statistics.median(timings_ms):.2f}")
        print(f"   p95_route_ms                  {p95:.2f}")
        print(f"   min_route_ms                  {timings_ms[0]:.2f}")
        print(f"   max_route_ms                  {timings_ms[-1]:.2f}")


if __name__ == "__main__":
    main()
