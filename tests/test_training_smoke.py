"""End-to-end CPU smoke test with a locally generated tokenizer and tiny model."""
import json
import os
from pathlib import Path
import subprocess
import sys
import sentencepiece as spm
import torch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def cli(*args):
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, env=env, check=True)


def test_training_and_resume(video, tmp_path):
    corpus = tmp_path / "text.txt"
    corpus.write_text("The player builds a house and explores a forest.\n" * 30, encoding="utf-8")
    prefix = tmp_path / "tokenizer"
    spm.SentencePieceTrainer.train(input=str(corpus), model_prefix=str(prefix),
                                   vocab_size=48, hard_vocab_limit=False, minloglevel=2)
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps(dict(vocab_size=48, hidden_size=16, intermediate_size=32,
                                   num_hidden_layers=1, num_attention_heads=2,
                                   max_position_embeddings=128,
                                   training=dict(sequence_length=100, gradient_checkpointing=True,
                                                 gradient_accumulation_steps=1))),
                   encoding="utf-8")
    annotations = tmp_path / "annotations.jsonl"
    annotations.write_text(json.dumps(dict(video=video.name, caption="The player builds.",
                                           instruction="What happens?", output="The player builds.",
                                           action="building")) + "\n", encoding="utf-8")
    cache = tmp_path / "cache"
    cli("scripts/prepare_videos.py", "--videos", tmp_path, "--out", cache,
        "--annotations", annotations, "--interval", "0.5")
    manifest = cache / "manifest.jsonl"
    common = ["--config", cfg, "--data", manifest, "--valid", manifest,
              "--tokenizer", str(prefix) + ".model"]
    first, second, sft = (tmp_path / n for n in ("first", "second", "sft"))
    tokens = tmp_path / "tokens.bin"
    (np.arange(300, dtype=np.uint32) % 48).tofile(tokens)
    text_run = tmp_path / "text_run"
    cli("training/pretrain.py", "--config", cfg, "--data", tokens,
        "--tokenizer", str(prefix) + ".model", "--out_dir", text_run, "--max_steps", 1)
    cli("training/video_pretrain.py", *common, "--out_dir", first, "--steps", 1,
        "--save_every", 1, "--frames", 2, "--image_size", 24,
        "--visual_width", 8, "--tokens_per_side", 2, "--accum", 2,
        "--init", text_run / "final.pt")
    cli("training/video_pretrain.py", *common, "--out_dir", second, "--steps", 2,
        "--save_every", 1, "--resume", first / "video_1.pt", "--accum", 2)
    assert torch.load(second / "video_2.pt", weights_only=False)["step"] == 2
    cli("training/video_sft.py", *common, "--out_dir", sft, "--steps", 1,
        "--init", second / "video_2.pt")
    cli("inference/video_qa.py", "--config", cfg, "--checkpoint", sft / "video_1.pt",
        "--tokenizer", str(prefix) + ".model", "--video", video, "--prompt", "What happens?",
        "--frames", 2, "--max_new_tokens", 1, "--temperature", 0)
