"""Ask a question about a local video, or generate text without a video."""
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import sentencepiece as spm
from nexus_mc.model import ModelConfig
from nexus_mc.multimodal import VideoConfig, MultimodalNEXUSMC, load_base_or_multimodal
from nexus_mc.video_data import sample_video, sample_image
from training.common import load_model_config


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--prompt", required=True)
    media = p.add_mutually_exclusive_group()
    media.add_argument("--video")
    media.add_argument("--image")
    p.add_argument("--frames", type=int, default=8, help="Maximum sampled frames")
    p.add_argument("--max_new_tokens", type=int, default=128)
    p.add_argument("--temperature", type=float, default=0.7)
    a = p.parse_args()
    if a.frames < 1:
        p.error("--frames must be positive")
    cfg, _ = load_model_config(a.config)
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    vcfg = VideoConfig(**ck.get("video_config", {}))
    model = MultimodalNEXUSMC(cfg, vcfg)
    load_base_or_multimodal(model, ck["model"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    tok = spm.SentencePieceProcessor(model_file=a.tokenizer)
    ids = tok.encode(a.prompt, out_type=int)
    if tok.bos_id() >= 0:
        ids.insert(0, tok.bos_id())
    if not ids:
        p.error("Prompt has no tokens")
    x = torch.tensor([ids], device=device)
    with torch.inference_mode():
        if a.video or a.image:
            count = min(a.frames, vcfg.max_frames)
            pixels = (sample_video(a.video, count, vcfg.image_size) if a.video else
                      sample_image(a.image, count, vcfg.image_size))
            frames = torch.from_numpy(pixels)[None].to(device)
            out = model.generate_video(x, frames, a.max_new_tokens, a.temperature, tok.eos_id())
        else:
            out = model.generate(x, a.max_new_tokens, a.temperature, eos_token_id=tok.eos_id())
    print(tok.decode(out[0, len(ids):].tolist()))


if __name__ == "__main__":
    main()
