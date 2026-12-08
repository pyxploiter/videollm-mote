"""Extract the cached COIN features used for training and evaluation."""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import av
import numpy as np
import torch
from torch.nn.functional import adaptive_avg_pool2d
from transformers import AutoModel


@torch.inference_mode()
def encode(path, model, batch_size):
    def pool(images):
        pixels = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).to(next(model.parameters()).device)
        output = model((pixels * (1 / 255) - 0.5) / 0.5)
        patches = output.last_hidden_state.reshape(len(images), 24, 24, -1).permute(0, 3, 1, 2)
        grid = adaptive_avg_pool2d(patches, (3, 3)).flatten(2).transpose(1, 2)
        # keep one global token and nine spatial tokens per frame
        return torch.cat([output.pooler_output[:, None], grid], dim=1).cpu().bfloat16()
    result, batch = [], []
    with av.open(str(path)) as video:
        for frame in video.decode(video=0):
            batch.append(frame.to_ndarray(format="rgb24"))
            if len(batch) == batch_size:
                result.append(pool(batch))
                batch.clear()
    if batch:
        result.append(pool(batch))
    if not result:
        raise ValueError(f"No frames decoded from {path}")
    return torch.cat(result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--videos", type=Path, required=True, help="directory of <COIN video ID>.mp4 files")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--vision", default="google/siglip2-large-patch16-384")
    p.add_argument("--batch-size", type=int, default=16)
    args = p.parse_args()
    videos = sorted(args.videos.glob("*.mp4"))
    if not videos or args.batch_size < 1:
        p.error("Supply MP4 videos and a positive batch size.")
    args.output.mkdir(parents=True, exist_ok=True)
    model = AutoModel.from_pretrained(args.vision).vision_model.eval().to("cuda" if torch.cuda.is_available() else "cpu")
    metadata = {}
    with tempfile.TemporaryDirectory(dir=args.output) as tmp:
        tmp = Path(tmp)
        for src in videos:
            target = args.output / (src.stem + ".pt")
            if target.exists():
                features = torch.load(target, map_location="cpu", mmap=True, weights_only=True)
            else:
                video = tmp / "frames.mp4"
                subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-sws_flags", "bicubic", "-i", str(src),
                                "-an", "-threads", "8", "-r", "2", "-vf",
                                "scale='if(gt(iw,ih),384,-2)':'if(gt(iw,ih),-2,384)',pad=384:384:(ow-iw)/2:(oh-ih)/2",
                                str(video)], check=True)
                features = encode(video, model, args.batch_size)
                torch.save(features, tmp / "features.pt")
                # publish only complete tensors so extraction can resume safely
                (tmp / "features.pt").replace(target)
            metadata[src.stem] = {"duration": (len(features)-1) / 2}
        (tmp / "metadata.json").write_text(json.dumps(metadata))
        (tmp / "metadata.json").replace(args.output / "metadata.json")


if __name__ == "__main__":
    main()
