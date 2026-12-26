"""Shared paired-video training data and training loop."""
import argparse
import random
from dataclasses import asdict
from pathlib import Path
import torch
from nexus_mc.multimodal import VideoConfig, MultimodalNEXUSMC, load_base_or_multimodal
from nexus_mc.video_data import read_manifest, sample_cached, sample_video, sample_image
from training.common import load_model_config


class VideoDataset:
    def __init__(self, manifest, tokenizer, video_cfg, context, sft):
        self.root = Path(manifest).resolve().parent
        self.records = []
        self.tok = tokenizer
        self.cfg = video_cfg
        self.context = context
        self.sft = sft
        for row in read_manifest(manifest):
            if bool(row.get("video")) == bool(row.get("image")):
                raise ValueError("Each record needs exactly one video or image path")
            if sft and (not row.get("output") or not row.get("instruction")):
                raise ValueError("SFT records need instruction and output")
            if not sft and not row.get("caption"):
                raise ValueError("Pretraining records need a caption")
            self.records.append(row)
        if not self.records:
            raise ValueError("Empty dataset")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        r = self.records[index]
        c = self.cfg
        if r.get("image"):
            frames = sample_image(self.root / r["image"], c.max_frames, c.image_size)
        elif r.get("frames"):
            frames = sample_cached(r, self.root, c.max_frames, c.image_size)
        else:
            frames = sample_video(self.root / r["video"], c.max_frames, c.image_size,
                                  r.get("start", 0), r.get("end"))
        if self.sft:
            prompt = f"<|user|>\n{r['instruction']}\n{r.get('input', '')}\n<|assistant|>\n"
            target = r["output"]
        else:
            prompt, target = "", r["caption"]
        if r.get("action"):
            target += f"\nAction: {r['action']}"
        prefix = [self.tok.bos_id()] if self.tok.bos_id() >= 0 else []
        prefix += self.tok.encode(prompt, out_type=int)
        answer = self.tok.encode(target, out_type=int)
        if self.tok.eos_id() >= 0:
            answer.append(self.tok.eos_id())
        ids = (prefix + answer)[:self.context]
        labels = ([-100] * len(prefix) + answer)[:self.context]
        if len(ids) < 2 or not any(v != -100 for v in labels[1:]):
            raise ValueError("Text has no supervised tokens within context")
        return torch.from_numpy(frames), torch.tensor(ids), torch.tensor(labels)


def collate(items):
    frames, ids, labels = zip(*items)
    return (torch.stack(frames), torch.nn.utils.rnn.pad_sequence(ids, batch_first=True, padding_value=0),
            torch.nn.utils.rnn.pad_sequence(labels, batch_first=True, padding_value=-100))


def save_new(path, model, opt, step, cfg, video_cfg, scaler):
    # Exclusive creation prevents accidental replacement of existing checkpoints.
    with Path(path).open("xb") as f:
        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "step": step,
                    "config": asdict(cfg), "video_config": asdict(video_cfg),
                    "scaler": scaler.state_dict(), "rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}, f)


def run(sft=False):
    import sentencepiece as spm
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--valid")
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--out_dir", required=True)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--init", help="Existing text or multimodal checkpoint")
    source.add_argument("--resume", help="Resume a video training checkpoint")
    p.add_argument("--frames", type=int, default=8)
    p.add_argument("--image_size", type=int, default=224)
    p.add_argument("--visual_width", type=int, default=256)
    p.add_argument("--tokens_per_side", type=int, default=4)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--accum", type=int, default=4)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--save_every", type=int, default=100)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--freeze_text", action="store_true")
    p.add_argument("--no_checkpointing", action="store_true")
    p.add_argument("--precision", choices=["auto", "fp32", "bf16", "fp16"], default="auto")
    a = p.parse_args()
    if sft and not (a.init or a.resume):
        p.error("SFT requires --init or --resume")
    if min(a.batch_size, a.accum, a.steps, a.save_every) < 1:
        p.error("Batch size, accumulation, steps and save interval must be positive")
    cfg, train_cfg = load_model_config(a.config)
    seed = int(train_cfg.get("seed", 42))
    torch.manual_seed(seed)
    checkpoint = torch.load(a.resume or a.init, map_location="cpu", weights_only=False) if (a.resume or a.init) else None
    vcfg = VideoConfig(a.image_size, a.frames, a.visual_width, a.tokens_per_side)
    if checkpoint and checkpoint.get("video_config"):
        vcfg = VideoConfig(**checkpoint["video_config"])
    visual_tokens = vcfg.max_frames * vcfg.tokens_per_side ** 2
    context = min(int(train_cfg.get("sequence_length", 2048)), cfg.max_position_embeddings - visual_tokens)
    if context < 2:
        p.error("Visual prefix leaves insufficient text context")
    tok = spm.SentencePieceProcessor(model_file=a.tokenizer)
    if tok.vocab_size() > cfg.vocab_size:
        p.error("Tokenizer vocabulary exceeds model vocabulary")
    data = VideoDataset(a.data, tok, vcfg, context, sft)
    valid = VideoDataset(a.valid, tok, vcfg, context, sft) if a.valid else None
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.glob("*.pt")):
        p.error("Output directory already contains checkpoints; choose a new directory")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if a.precision == "auto":
        precision = ("bf16" if torch.cuda.is_bf16_supported() else "fp16") if device.type == "cuda" else "fp32"
    else:
        precision = a.precision
    if precision == "fp16" and device.type != "cuda":
        p.error("fp16 training requires CUDA")
    if precision == "bf16" and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        p.error("CUDA device does not support bf16")
    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[precision]
    model = MultimodalNEXUSMC(cfg, vcfg)
    if checkpoint:
        if checkpoint.get("config") and checkpoint["config"] != asdict(cfg):
            p.error("Checkpoint model configuration differs from --config")
        load_base_or_multimodal(model, checkpoint["model"])
    model.to(device)
    model.gradient_checkpointing = bool(train_cfg.get("gradient_checkpointing", True)) and not a.no_checkpointing
    if a.freeze_text:
        for name, param in model.named_parameters():
            param.requires_grad_(name.startswith("visual."))
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=a.lr)
    if hasattr(torch.amp, "GradScaler"):
        scaler = torch.amp.GradScaler("cuda", enabled=precision == "fp16")
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=precision == "fp16")
    start = 0
    if a.resume:
        if "video_config" not in checkpoint:
            p.error("--resume requires a video checkpoint")
        opt.load_state_dict(checkpoint["optimizer"])
        scaler.load_state_dict(checkpoint.get("scaler", {}))
        start = checkpoint["step"]
        torch.set_rng_state(checkpoint["rng"])
        if device.type == "cuda" and checkpoint.get("cuda_rng"):
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
    del checkpoint

    def batch(dataset, indices):
        return tuple(x.to(device) for x in collate([dataset[i] for i in indices]))

    def forward(values):
        frames, ids, labels = values
        with torch.autocast(device_type=device.type, dtype=dtype, enabled=precision != "fp32"):
            return model(ids, labels=labels, frames=frames)

    @torch.no_grad()
    def validate():
        model.eval()
        loss_sum = correct = count = 0
        for i in range(0, len(valid), a.batch_size):
            frames, ids, labels = batch(valid, range(i, min(i+a.batch_size, len(valid))))
            result = forward((frames, ids, labels))
            visual_tokens = vcfg.max_frames * vcfg.tokens_per_side**2
            logits = result["logits"][:, visual_tokens - 1:-1]
            target = labels
            mask = target != -100
            n = int(mask.sum())
            loss_sum += result["loss"].item() * n
            correct += int(((logits.argmax(-1) == target) & mask).sum())
            count += n
        model.train()
        return loss_sum / max(count, 1), correct / max(count, 1)

    model.train()
    for step in range(start, a.steps):
        opt.zero_grad(set_to_none=True)
        total = 0.0
        for micro in range(a.accum):
            rng = random.Random(seed + step * a.accum + micro)
            values = batch(data, [rng.randrange(len(data)) for _ in range(a.batch_size)])
            loss = forward(values)["loss"] / a.accum
            scaler.scale(loss).backward()
            total += loss.item()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        print(f"step={step+1} loss={total:.4f}", flush=True)
        if (step+1) % a.save_every == 0 or step+1 == a.steps:
            if valid:
                loss, accuracy = validate()
                print(f"validation_loss={loss:.4f} token_accuracy={accuracy:.4f}", flush=True)
            save_new(out / f"video_{step+1}.pt", model, opt, step+1, cfg, vcfg, scaler)
