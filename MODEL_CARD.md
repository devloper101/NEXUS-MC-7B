---
license: apache-2.0
language:
- en
library_name: pytorch
pipeline_tag: text-generation
tags:
- minecraft
- from-scratch
- decoder-only-transformer
- research
---

# NEXUS-MC 7B

## Model status
**Untrained architecture / training repository. No pretrained weights are included.**

NEXUS-MC is an independently implemented decoder-only Transformer intended for Minecraft-focused language modeling. The included 7B configuration is a target architecture, not evidence of completed training.

## Intended uses
- Minecraft mechanics explanation
- Crafting, farming, redstone and building knowledge
- Minecraft task planning
- Research into domain-specialized language models

## Not intended for
- Unsupervised execution of game actions
- Claims of guaranteed correctness
- Replacing official Minecraft documentation
- Use as a general-purpose model without evaluation

## Architecture
See `configs/7b.json` and `nexus_mc/model.py`. The design uses causal self-attention, rotary positional embeddings, RMSNorm and SwiGLU.

## Training data
No training dataset is bundled. Users must provide licensed data and document provenance, licenses, versions and collection methods.

## Evaluation
No model performance is claimed. Use the provided perplexity and task benchmark scripts and publish results with exact checkpoint hashes and evaluation data.

## Limitations
A randomly initialized model will produce poor outputs until trained. The model's Minecraft knowledge, factuality, version coverage and safety properties are unknown until training and evaluation are completed.
