"""Llama decoder with a shared FFN and one selected task FFN in every layer."""
import copy
import json
from pathlib import Path

import torch
from torch import nn
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoTokenizer, LlamaForCausalLM
from transformers.utils.hub import cached_file

from .coin import MAX_FRAMES, TASKS

SYSTEM = ("A multimodal AI assistant is helping users with some activities. "
          "Below is their conversation, interleaved with the list of video frames received by the assistant.")
BASE = "meta-llama/Llama-3.2-1B-Instruct"
EXPERT_FILE = "mote_experts.json"


class TaskExperts(nn.Module):
    def __init__(self, pretrained_ffn, routes):
        super().__init__()
        self.experts = nn.ModuleDict({str(route): copy.deepcopy(pretrained_ffn) for route in routes})
        self.shared_experts = nn.ModuleList([pretrained_ffn])
        self.route = None

    def forward(self, hidden):
        return self.experts[str(self.route)](hidden) + self.shared_experts[0](hidden)


class VideoMoTE(nn.Module):
    def __init__(self, base=BASE, checkpoint=None, dtype=torch.bfloat16, *,
                 active_experts=None, add_expert=None):
        super().__init__()
        manifest = cached_file(str(checkpoint), EXPERT_FILE, _raise_exceptions_for_missing_entries=False) if checkpoint else None
        if manifest:
            if active_experts is not None:
                raise ValueError("This checkpoint already defines its active experts.")
            active_experts = json.loads(Path(manifest).read_text())["active_experts"]
        routes = list(range(len(TASKS))) if active_experts is None else list(active_experts)
        if not routes or any(type(route) is not int or route < 0 for route in routes) or len(set(routes)) != len(routes):
            raise ValueError("Expert IDs must be unique nonnegative integers.")
        if add_expert is not None:
            if not checkpoint or type(add_expert) is not int or add_expert < 0 or add_expert in routes:
                raise ValueError("Adding an expert requires a checkpoint and a new nonnegative ID.")
            routes.append(add_expert)
        self.active_experts = tuple(sorted(routes))
        self.tokenizer = AutoTokenizer.from_pretrained(base)
        self.tokenizer.add_special_tokens({"additional_special_tokens": ["<v>"]})
        self.visual_id = self.tokenizer.convert_tokens_to_ids("<v>")
        decoder = LlamaForCausalLM.from_pretrained(base, dtype=dtype, attn_implementation="sdpa")
        hidden = decoder.config.hidden_size
        decoder.connector = nn.Sequential(nn.Linear(1024, hidden), nn.GELU(), nn.Linear(hidden, hidden)).to(dtype)
        # create the expert slots before loading their adapter weights
        for layer in decoder.model.layers:
            layer.mlp = TaskExperts(layer.mlp, self.active_experts)
        if checkpoint:
            self.decoder = PeftModel.from_pretrained(decoder, checkpoint)
        else:
            config = LoraConfig(r=128, lora_alpha=256, lora_dropout=0.05, task_type="CAUSAL_LM",
                                target_modules=r"model.*(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)|lm_head$",
                                modules_to_save=["connector"])
            self.decoder = get_peft_model(decoder, config)
        if add_expert is not None:
            # train only the new expert's low-rank weights
            self.requires_grad_(False)
            for layer in decoder.model.layers:
                for name, parameter in layer.mlp.experts[str(add_expert)].named_parameters():
                    if name.startswith(("gate_proj.lora_", "up_proj.lora_", "down_proj.lora_")):
                        parameter.requires_grad_(True)
            if not any(parameter.requires_grad for parameter in self.parameters()):
                raise ValueError("The checkpoint must define LoRA adapters for the routed FFNs.")

    def remove_expert(self, route):
        if route not in self.active_experts or len(self.active_experts) == 1:
            raise ValueError("Removal requires an active expert and at least one retained expert.")
        for layer in self.decoder.get_base_model().model.layers:
            del layer.mlp.experts[str(route)]
        self.active_experts = tuple(expert for expert in self.active_experts if expert != route)

    def save_pretrained(self, output):
        self.decoder.save_pretrained(output, save_embedding_layers=True)
        (Path(output) / EXPERT_FILE).write_text(json.dumps({"active_experts": self.active_experts}) + "\n")

    def inputs(self, prompt, frames, route, answer=None):
        if route not in self.active_experts:
            raise ValueError(f"Expert {route} is inactive. Active experts: {self.active_experts}.")
        if frames.ndim != 3 or tuple(frames.shape[1:]) != (10, 1024) or not 1 <= len(frames) <= MAX_FRAMES:
            raise ValueError(f"Expected 1–{MAX_FRAMES} frames of 10 × 1024 SigLIP2 features.")
        if "<v>" in prompt:
            raise ValueError("The <v> token is reserved for video features.")
        base = self.decoder.get_base_model()
        for layer in base.model.layers:
            layer.mlp.route = route
        visual = ",".join(["<v>" * 10] * len(frames))
        prefix = f"{self.tokenizer.bos_token}{SYSTEM}\n\nUser: {prompt}\n[{visual}]\nAssistant:"
        text = prefix if answer is None else prefix + " " + answer + self.tokenizer.eos_token
        tokens = self.tokenizer(
            text, add_special_tokens=False, return_offsets_mapping=answer is not None, return_tensors="pt"
        )
        ids = tokens.input_ids.to(base.device)
        # replace visual placeholders with projected frame features
        embedded = base.get_input_embeddings()(ids.clamp(max=base.config.vocab_size-1))
        projected = base.connector(frames.to(device=base.device, dtype=base.dtype))
        embedded[ids == self.visual_id] = projected.reshape(-1, projected.size(-1)).to(embedded.dtype)
        labels = None
        if answer is not None:
            # supervise only the answer and end token
            labels = ids.masked_fill(tokens.offset_mapping[..., 0].to(ids.device) < len(prefix), -100)
        return embedded, labels

    def forward(self, prompt, frames, route, answer):
        embedded, labels = self.inputs(prompt, frames, route, answer)
        return self.decoder(inputs_embeds=embedded, labels=labels, use_cache=False).loss

    @torch.inference_mode()
    def predict(self, prompt, frames, route, max_new_tokens=512):
        embedded, _ = self.inputs(prompt, frames, route)
        ids = self.decoder.generate(
            inputs_embeds=embedded,
            attention_mask=torch.ones(embedded.shape[:2], dtype=torch.long, device=embedded.device),
            do_sample=False, temperature=1.0, top_p=1.0,
            max_new_tokens=max_new_tokens,
            eos_token_id=self.tokenizer.eos_token_id, pad_token_id=self.tokenizer.eos_token_id,
        )
        return self.tokenizer.decode(ids[0], skip_special_tokens=True, clean_up_tokenization_spaces=True)
