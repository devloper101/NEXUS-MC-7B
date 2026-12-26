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
- 32 layers, 4096 hidden width, 32 attention heads, 12032 intermediate width in `configs/7b.json`, and 32K tokenizer vocabulary.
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

## Video and screenshot support

The custom NEXUS decoder remains the language model. A replaceable convolutional frame encoder produces a grid of visual embeddings for each frame. Learned time embeddings preserve frame order. A linear projector maps these embeddings to the decoder hidden size. Visual tokens precede the text and share the decoder's causal attention and position budget. Text-only calls use the original decoder path. Existing text checkpoints can initialize the multimodal model; new visual weights start randomly initialized.

The default video settings use 8 frames, 224-pixel square images and 16 tokens per frame. The visual prefix consumes 128 of the 4096 context positions in the 7B configuration. A replacement encoder must return tensors shaped [batch, frames, spatial_tokens, visual_width]. Screenshots are repeated across the configured frame count. RGB pixels are scaled to [0, 1].

### Prepare local data

Use only footage and screenshots you have permission to train on. No scraper or downloader is included. Put local MP4, MKV or AVI files in a directory and create a new output directory with

```bash
python scripts/prepare_videos.py --videos data/videos --out data/video_cache --interval 1
```

This streams frames to JPEG files and writes manifest.jsonl. The command accepts --annotations for paired records. Annotation paths in the input JSONL are relative to --videos. Example lines

```json
{"video":"session01.mp4","caption":"The player gathers wood.","action":"mining","start":0,"end":12}
{"video":"session02.mkv","instruction":"What is the player doing?","output":"The player places blocks.","action":"building"}
```

Optional start and end times are in seconds, with end exclusive. Action labels may be mining, crafting, building, exploration or combat, or another label. When present, the trainer appends an Action line to the caption or answer target. Multiple records can refer to the same video. Missing annotations are preserved during preparation, but training requires a caption for pretraining or instruction and output for SFT. Unsupported or unreadable videos are reported and skipped during preparation. Decoding errors during training stop the run with an error so a faulty record can be corrected.

For training, use the generated manifest, or write JSONL directly. Paths in a training manifest are relative to that manifest. A screenshot record uses image in place of video

```json
{"image":"screenshots/scene.png","caption":"A player stands beside a river."}
{"video":"videos/clip.avi","instruction":"Describe the clip.","output":"The player explores a forest."}
```

The generated manifest also includes frames with path and time fields. Training uses those cached frames when present and otherwise seeks into the source video. Only sampled frames are held in memory. Very short clips may repeat frames. Split training and validation by source recording before preparation to avoid leakage.

### Train and resume

Install the dependencies as described above. Train a tokenizer on authorized text first. Start from a compatible text checkpoint for useful language behavior, or omit --init for random initialization during video pretraining. Match the tokenizer and configuration to the checkpoint.

```bash
python training/video_pretrain.py --config configs/7b.json --data data/video_cache/manifest.jsonl --valid data/video_valid/manifest.jsonl --tokenizer artifacts/tokenizer/tokenizer.model --init runs/nexus-mc-7b/final.pt --out_dir runs/video-pretrain --frames 8 --batch_size 1 --accum 4 --steps 1000
python training/video_sft.py --config configs/7b.json --data data/video_sft/train.jsonl --valid data/video_sft/valid.jsonl --tokenizer artifacts/tokenizer/tokenizer.model --init runs/video-pretrain/video_1000.pt --out_dir runs/video-sft --steps 500
```

Pretraining predicts captions and SFT supervises answer tokens. Use --image_size, --visual_width and --tokens_per_side to configure a new adapter. A multimodal checkpoint supplies its own visual configuration. --freeze_text trains only the visual adapter, and must be used consistently when resuming an optimizer created with it. The default uses actual layer activation checkpointing when enabled in the model config. Use --no_checkpointing to disable it. --precision auto selects BF16 or FP16 on CUDA and FP32 on CPU. Validation reports loss and supervised-token accuracy when --valid is provided. --steps is the total optimizer-step target, including resumed steps.

```bash
python training/video_sft.py --config configs/7b.json --data data/video_sft/train.jsonl --tokenizer artifacts/tokenizer/tokenizer.model --resume runs/video-sft/video_100.pt --out_dir runs/video-sft-resumed --steps 500
```

Choose a new output directory when resuming. Checkpoints include model, optimizer, step, precision scaler and random state. Resume with the same batch size, accumulation, freeze setting, data and precision. Load only trusted checkpoint files.

### Ask about a video

```bash
python inference/video_qa.py --config configs/7b.json --checkpoint runs/video-sft/video_500.pt --tokenizer artifacts/tokenizer/tokenizer.model --video data/videos/session01.mp4 --prompt "What is the player doing?" --frames 8
```

Use --image for a screenshot or omit both media arguments for text-only generation. The frame count is capped by the checkpoint configuration. The original inference/generate.py remains available for text checkpoints.

### Cloud GPU training

The 7B configuration is unchanged. Full training needs substantial GPU memory for weights, gradients, optimizer states and activations. FP32 AdamW state alone can require tens of gigabytes. The visual encoder and visual tokens add memory and compute. A single high-memory GPU may still be insufficient for full tuning. The video trainer is single-process and does not shard parameters or optimizer state across GPUs.

1. Provision a GPU machine with sufficient VRAM, host RAM and persistent disk for checkpoints. Install a CUDA-compatible PyTorch build and the requirements in a virtual environment.
2. Transfer only authorized data, tokenizer and trusted checkpoint files to the machine. Prepare the manifest locally on the machine or preserve relative paths when transferring it.
3. Run the tests and a short pilot with a small test configuration. For 7B, start with batch size 1, activation checkpointing and supported mixed precision. Consider --freeze_text to train the visual adapter first.
4. Monitor GPU memory and validation loss. Adjust frame count for a new adapter or use a memory-efficient distributed training implementation if full tuning exceeds the device capacity. The included video trainer has no distributed sharding integration.
5. Save checkpoints to persistent storage, record the configuration and dataset provenance, and stop the GPU instance when finished to avoid ongoing charges.

Source code and randomly initialized adapters are not trained weights. Video explanations require training on relevant paired data and evaluation on held-out recordings.

### Tests

```bash
python -m pytest tests -q
```

The tests use a tiny decoder and a synthetic AVI. They do not train or validate the 7B model.
