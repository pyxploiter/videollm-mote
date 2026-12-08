<p align="center">

  <h1 align="center">MoTE: Mixture of Task Experts for Multi-Task Video Understanding</h1>
  <p align="center">
    <a><strong>Muhammad Asad Ali</strong></a>
    ·
    <a><strong>Umar Khan</strong></a>
    .
    <a><strong>Nadia Robertini</strong></a>
    ·
    <a><strong>Didier Stricker</strong></a>
    
  </p>
  <div align="center">
    <img src="./docs/mote-full.png" alt="MoTE Architecture" width="100%">
  </div>

  <p align="center">
    <div align="center">
  
  [![Project Page](https://img.shields.io/badge/Project-Page-blue?style=flat&logo=googlechrome&logoColor=white)](https://pyxploiter.github.io/publications/videollm-mote/)
  [![Paper](https://img.shields.io/badge/Paper-arXiv-red?style=flat&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2608.24763)
  [![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Paper-Hugging%20Face-FFD21E)](https://huggingface.co/papers/2608.24763)
  [![Demo](https://img.shields.io/badge/Demo-Interactive-orange?style=flat&logo=gradio&logoColor=white)](https://pyxploiter.com/publications/videollm-mote/animation.html)
    </div>
  </p>
</p>

Abstract: Procedural video-language models must solve heterogeneous tasks from the same visual evidence, including action recognition, forecasting, and procedure prediction. Dense transformer decoders share the same feed-forward networks across tasks, which can entangle task behavior and make controlled capability expansion difficult. Sparse Mixture-of-Experts (MoE) decoders provide conditional computation, but token-level learned routing is not naturally aligned with task-level procedural objectives. We propose MoTE (Mixture of Task Experts), a decoder architecture that converts large language model feed-forward networks into task-specific experts while keeping the multimodal backbone shared. Each example follows one sample-level task route, so active task-expert computation remains independent of the number of stored task experts. We instantiate this design as VideoLLM-MoTE and evaluate it on five COIN benchmarks using explicit task routes. The five-expert model activates ~2B LLM parameters per sample and achieves higher average top-1 accuracy than recent VideoLLM baselines. Under the same expert topology, it improves over dense all-expert activation and learned sparse-routing controls. These results show that task-structured routing provides an interpretable and compute-efficient decoder alternative for multi-task video-language learning.
<br/><br/>

## Installation

Use Python 3.10–3.12 and install FFmpeg on your system. Run the commands
below from the root of this checkout. For training, use CUDA GPUs with BF16
support. The paper uses four A100-80GB GPUs. CPU runs are practical for the
prompt selector and small pipeline checks.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
hf auth login
```

Request access to [Llama-3.2-1B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct)
with the same Hugging Face account before loading it. You can also pass a
local copy of the base model and tokenizer with `--base`.

## Prepare COIN

Obtain the videos from the [COIN dataset project](https://coin-dataset.github.io/)
and download its [COIN.json annotations](https://github.com/coin-dataset/annotations/blob/master/COIN.json).
Put the source videos in a directory of `<video-id>.mp4` files. Set the paths
below to locations outside this checkout.

```bash
COIN=/path/to/coin
FEATURES="$COIN/siglip2-features"
OUTPUT=/path/to/mote-runs

python -m mote.prepare --videos "$COIN/videos" --output "$FEATURES"
```

The preparation command resamples each video to 2 FPS, resizes and pads
frames to 384 × 384, and encodes each frame with SigLIP2-L/16. The output is
one BF16 `[frames, 10, 1024]` tensor per video and a `metadata.json` file.
The ten tokens are one pooled image token and nine spatial tokens. To use
an existing cache, supply its directory and metadata file directly.
Each metadata entry is keyed by the COIN video ID and contains its
`duration` in seconds, calculated as `(frame_count - 1) / 2`.

The feature inventory determines which annotated videos enter each split.

## Train the five COIN experts

```bash
torchrun --standalone --nproc-per-node=4 -m mote.run train \
  --annotations "$COIN/COIN.json" --metadata "$FEATURES/metadata.json" \
  --features "$FEATURES" --output "$OUTPUT/coin-5e" \
  --epochs 10 --accumulate 8 --seed 42
```

The defaults use one example per GPU, eight accumulation steps, an
effective batch of 32 on four GPUs, and SDPA attention. The rank-aligned
sampler draws each group from one task bucket. Training uses AdamW with
learning rate `1e-4`, a cosine schedule and 5% warmup. LoRA uses rank 128,
alpha 256 and dropout 0.05 on attention and FFN projections and the
language-model head. The visual projector is fully trainable. Loss
supervises the answer and EOS. The loader caps an input clip at 1,200 frames.

The output directory contains a PEFT adapter. The base Llama and SigLIP2
weights come from their respective providers. Load a compatible adapter
by passing its local directory or a Hugging Face model ID to `--checkpoint`.

## Evaluation

```bash
torchrun --standalone --nproc-per-node=4 -m mote.run evaluate \
  --annotations "$COIN/COIN.json" --metadata "$FEATURES/metadata.json" \
  --features "$FEATURES" --checkpoint "$OUTPUT/coin-5e"
```

Use `python -m mote.run evaluate` with the same arguments on one GPU. The
evaluator uses the COIN test split, explicit task routes, and greedy decoding
with up to 512 new tokens. It matches generated text to the task's label
vocabulary by edit distance. For procedure predictions, it scores aligned
output lines against the annotated future steps. The JSON output reports
five task accuracies and their arithmetic mean.

**COIN top-1 accuracy (%)** from [Table 2 of the paper](https://arxiv.org/pdf/2608.24763v1).

| Method | No HowTo100M pretraining | Step | Next | Proc. | Task | Proc.+ | Avg. |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Non-LLM procedural video methods** | | | | | | | |
| ClipBERT | ✓ | 30.8 | — | — | 65.4 | — | — |
| TimeSformer | ✗ | 46.5 | 34.0 | 17.0 | 85.3 | 40.1 | 44.6 |
| Paprika | ✗ | 51.0 | 43.2 | — | 85.8 | — | — |
| DistantSup | ✗ | 54.1 | 39.4 | — | 90.0 | 41.3 | — |
| VideoTF | ✗ | 56.5 | 42.4 | 40.2 | 91.0 | 46.4 | 55.3 |
| ProcedureVRL | ✗ | 56.9 | 46.8 | — | 90.8 | — | — |
| VideoTaskGraph | ✗ | 57.2 | 40.2 | — | 90.5 | — | — |
| **LLM-based video-language methods** | | | | | | | |
| VideoLLM-online-7B-v1 | ✓ | 59.8 | 48.1 | 47.9 | 92.1 | 52.9 | 60.2 |
| VideoLLM-online-8B-v1+ | ✓ | 63.1 | 49.1 | 49.8 | 92.7 | 54.1 | 61.8 |
| VideoLLM-MoD | ✓ | 63.4 | 49.7 | 49.8 | 92.8 | 53.3 | 61.8 |
| VideoLLM-online-1B-v1+ | ✓ | 57.7 | 47.4 | 48.1 | 92.1 | 50.8 | 59.3 |
| VideoLLM-online-3B-v1+ | ✓ | 59.5 | 47.9 | 48.3 | 92.4 | 51.4 | 59.9 |
| **VideoLLM-MoTE-1B+5E (ours)** | ✓ | **65.1** | **50.3** | **50.5** | **94.4** | **54.2** | **62.9** |

## Add or remove a task expert

The COIN expert IDs are `0` for Step, `1` for Next, `2` for Task, `3` for
Procedure, and `4` for Procedure+. Checkpoints created here record their
active IDs. Use `--active-experts` to specify which IDs are active in a legacy
checkpoint that lacks this metadata. You can also pass `--active-experts 0`
to `train` to start a new Step-only model.

This example adds a Next expert to a Step-only checkpoint. First evaluate
the parent, then train and evaluate the new expert. Add `--active-experts 0`
to the first two commands if your Step checkpoint uses the legacy format.

```bash
COIN_ARGS=(--annotations "$COIN/COIN.json" --metadata "$FEATURES/metadata.json" --features "$FEATURES")
python -m mote.run evaluate "${COIN_ARGS[@]}" --checkpoint "$OUTPUT/step"
torchrun --standalone --nproc-per-node=4 -m mote.run extend "${COIN_ARGS[@]}" \
  --checkpoint "$OUTPUT/step" --add-expert 1 --output "$OUTPUT/step-next" --epochs 5
python -m mote.run evaluate "${COIN_ARGS[@]}" --checkpoint "$OUTPUT/step-next"
```

Extension trains only the new expert's FFN LoRA weights. It freezes the
shared expert, visual projector, attention layers, language-model head,
and existing experts. A new route starts from the pretrained FFN, with fresh
LoRA weights unless the parent legacy checkpoint already contains the
reserved expert slot.

For a custom task, choose an unused expert ID outside the COIN range and
provide a training JSONL file with one `features`, `prompt`, and `answer`
record per example. Feature paths may be absolute or relative to the JSONL
file. They point to the same SigLIP2 tensors used by clip inference.

```bash
python -m mote.run extend --checkpoint "$OUTPUT/coin-5e" --add-expert 5 \
  --examples /path/to/task.jsonl --output "$OUTPUT/coin-plus-task"
python -m mote.predict --checkpoint "$OUTPUT/coin-plus-task" --route 5 \
  --features /path/to/clip.pt --prompt 'Describe the tool in use.'
python -m mote.run remove --checkpoint "$OUTPUT/coin-plus-task" \
  --remove-expert 5 --output "$OUTPUT/coin-after-removal"
```

Removal writes a new checkpoint with that expert deleted and keeps the
existing IDs. Inference rejects removed IDs. COIN evaluation reports the
active COIN routes and averages their scores.

## Run inference on a clip

Prepare a directory containing the clip MP4 with `mote.prepare`, then pass
the resulting tensor to the model. For future-step tasks, the clip should
end at the observed action. The supported task names are `step`, `next`,
`procedure`, `task`, and `taskprocedure`. For `taskprocedure`, include
the overall activity in the prompt.

```bash
python -m mote.predict --checkpoint "$OUTPUT/coin-5e" \
  --features /path/to/clip.pt --task next \
  --prompt 'What is the next action for the video? Format your answer concisely. No extra text output.'
```

## Train and use the prompt selector

```bash
python -m selector.train --output-dir "$OUTPUT/selector"
python -m selector.router --model-dir "$OUTPUT/selector" \
  'What is the next action in the video?'
```

The selector fine-tunes MiniLM-L6-v2 to score a prompt against the five
expert descriptions by cosine similarity. The included 250 paraphrases
yield 175 train, 25 validation and 50 held-out prompts, with each canonical
prompt placed in the test split. Training restores the best validation
checkpoint and writes the confusion matrix and per-class test F1 to
`metrics.json`.
To route a video prompt with this model, replace `--task next` in the
inference command with `--selector "$OUTPUT/selector"`.

## Acknowledgments

The video input and COIN benchmark follow [VideoLLM-online](https://github.com/showlab/videollm-online).
The code is licensed under the [Apache License 2.0](LICENSE). External model
weights and datasets follow their providers’ terms.

## Citation

```bibtex
@inproceedings{ali2026mote,
  title     = {{MoTE}: Mixture of Task Experts for Multi-Task Video Understanding},
  author    = {Ali, Muhammad Asad and Khan, Umar and Robertini, Nadia and Stricker, Didier},
  booktitle = {Proceedings of the British Machine Vision Conference (BMVC)},
  publisher = {BMVA Press},
  year      = {2026},
  doi       = {10.5244/C.40.343},
  url       = {https://www.bmva.org/bmvc/2026/proceedings/papers/paper_01513.html}
}
```
