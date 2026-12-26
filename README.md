# NEXUS-MC 7B — Independent Minecraft Language Model

**Status: architecture and training repository; weights are not included.**

NEXUS-MC is an independently implemented decoder-only Transformer intended to be pretrained from scratch on licensed Minecraft-related text and then instruction-tuned for Minecraft reasoning. It is not a trained 7B checkpoint, and this repository does not claim benchmark performance.

## What is included
- A PyTorch decoder-only Transformer: RoPE, RMSNorm, SwiGLU, causal attention, configurable multi-head attention.
- A ~7B target configuration (`configs/7b.json`).
- Text corpus preparation and SentencePiece tokenizer training.
- Causal-language-model pretraining with gradient accumulation, mixed precision, checkpoint/resume, and optional `torchrun` DDP.
- Supervised fine-tuning (SFT) from JSONL instruction/response data.
- Text generation CLI.
- Perplexity and task benchmark evaluation.
- Dataset documentation, model card template, and reproducibility guidance.

## Important reality check
A 7B model trained from random initialization requires substantial compute and a large, high-quality corpus. A 7B architecture definition is not itself an intelligent model. Before training, you need:
1. A legally usable tokenizer corpus and training corpus.
2. Multiple high-memory GPUs or a suitable distributed training service.
3. A long training run and checkpoint storage.
4. Evaluation and safety review.

Your 8 GB RAM / MX330 computer is suitable for editing the code and preparing small datasets, **not** for training this 7B model. The training configuration is intended for contributors with capable GPU hardware. The default architecture uses full multi-head attention for a straightforward independent implementation; the model is roughly 7B parameters and can require about 13 GiB just for BF16 weights, plus optimizer states and activations during training.

## Quick start

### 1. Environment
Use Python 3.10–3.12 and a PyTorch build matching your CUDA version. Python 3.14 may not have compatible wheels for every training dependency yet.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

Install a CUDA-enabled PyTorch build from the official PyTorch selector for your platform before training.

### 2. Train tokenizer
Put plain-text files you have rights to use under `data/raw/`.

```bash
python scripts/train_tokenizer.py --input_dir data/raw --output_dir artifacts/tokenizer --vocab_size 32000
```

### 3. Prepare pretraining tokens
```bash
python scripts/prepare_corpus.py --input_dir data/raw --tokenizer artifacts/tokenizer/tokenizer.model --output_dir data/processed
```

### 4. Pretrain
Single process:
```bash
python training/pretrain.py --config configs/7b.json --data data/processed/train.bin --tokenizer artifacts/tokenizer/tokenizer.model --out_dir runs/nexus-mc-7b
```

Distributed:
```bash
torchrun --nproc_per_node=8 training/pretrain.py --config configs/7b.json --data data/processed/train.bin --tokenizer artifacts/tokenizer/tokenizer.model --out_dir runs/nexus-mc-7b
```

The default config is intentionally conservative and will need hardware-specific batch/sequence settings. Distributed training is not guaranteed to fit on every 8-GPU machine. Use gradient checkpointing and reduce micro-batch size when needed.

### 5. Instruction fine-tuning
Create `data/sft/train.jsonl` with one JSON object per line:
```json
{"instruction":"Explain what a redstone repeater does.","input":"","output":"A redstone repeater ..."}
```
Then:
```bash
python training/sft.py --config configs/7b.json --checkpoint runs/nexus-mc-7b/final.pt --data data/sft/train.jsonl --tokenizer artifacts/tokenizer/tokenizer.model --out_dir runs/nexus-mc-7b-sft
```

The included SFT script performs full-parameter tuning for clarity. For practical 7B adaptation, implement/enable LoRA or use a memory-efficient distributed training stack; full fine-tuning is very expensive.

### 6. Inference
```bash
python inference/generate.py --config configs/7b.json --checkpoint runs/nexus-mc-7b/final.pt --tokenizer artifacts/tokenizer/tokenizer.model --prompt "In Minecraft, explain how"
```

### 7. Evaluation
```bash
python evaluation/perplexity.py --config configs/7b.json --checkpoint runs/nexus-mc-7b/final.pt --data data/processed/valid.bin
python evaluation/task_benchmark.py --config configs/7b.json --checkpoint runs/nexus-mc-7b/final.pt --tokenizer artifacts/tokenizer/tokenizer.model --benchmark evaluation/benchmarks/minecraft_qa.jsonl
```

## Dataset and licensing policy
Only train on text you created, licensed datasets, public-domain material, or material whose terms explicitly permit the intended use. Do not assume that publicly viewable YouTube captions/transcripts are automatically licensed for model training. Keep source URL, creator, license, retrieval date, Minecraft version, and consent/permission metadata for each source. Exclude private data, personal information, copyrighted books/articles copied without permission, and unlicensed transcripts.

## Model design
- Decoder-only causal Transformer.
- RMSNorm, rotary positional embeddings, SwiGLU MLP.
- 32 layers, 4096 hidden width, 32 attention heads, 14336 intermediate width, 32K tokenizer vocabulary.
- Maximum context: 4096 tokens.
- Tied token embedding / output weights.
- Approximate parameter count is printed by `scripts/count_parameters.py`.

The exact count can vary slightly due to vocabulary and normalization choices.

## Release checklist
- Verify dataset rights and publish dataset provenance.
- Publish exact config, tokenizer, training code, commit hash and training logs.
- Report training tokens, hardware, wall-clock time and evaluation methodology.
- Evaluate general language ability and Minecraft-specific accuracy separately.
- Publish model weights only after checking base assets and dataset redistribution rights.
- Use a versioned model card and explicit license. Consult a qualified reviewer before selecting a license for trained weights.

## License
The source code is provided under Apache-2.0 in `LICENSE`. This source-code license does not grant rights to any training data or third-party model assets.
