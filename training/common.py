import json, random
from pathlib import Path
import numpy as np
import torch
from nexus_mc.model import ModelConfig, NEXUSMC

def load_model_config(path):
    raw=json.loads(Path(path).read_text(encoding="utf-8"))
    return ModelConfig.from_dict(raw), raw.get("training",{})

def load_tokens(path):
    return np.memmap(path,dtype=np.uint32,mode="r")

def get_batch(data, batch_size, seq_len, device):
    max_start=len(data)-seq_len-1
    if max_start<=0: raise ValueError("Token dataset shorter than sequence length.")
    starts=np.random.randint(0,max_start,size=(batch_size,))
    x=np.stack([data[s:s+seq_len] for s in starts]).astype(np.int64)
    return torch.from_numpy(x).to(device)

def save_checkpoint(path, model, optimizer, step, cfg, extra=None):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    torch.save({"model":model.state_dict(),"optimizer":optimizer.state_dict(),
                "step":step,"config":cfg.__dict__,"extra":extra or {}},path)

def load_checkpoint(path, model, optimizer=None, map_location="cpu"):
    ckpt=torch.load(path,map_location=map_location,weights_only=False)
    model.load_state_dict(ckpt["model"])
    if optimizer is not None and ckpt.get("optimizer"):
        optimizer.load_state_dict(ckpt["optimizer"])
    return ckpt
