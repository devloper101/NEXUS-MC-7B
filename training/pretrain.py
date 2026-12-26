import sys
from pathlib import Path as _BootstrapPath
sys.path.insert(0, str(_BootstrapPath(__file__).resolve().parents[1]))
import argparse, json, os, time, random
from pathlib import Path
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import AdamW
from tqdm import tqdm
from nexus_mc.model import ModelConfig, NEXUSMC
from training.common import load_model_config, load_tokens, get_batch, save_checkpoint, load_checkpoint

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--config",required=True); p.add_argument("--data",required=True)
    p.add_argument("--tokenizer",required=True); p.add_argument("--out_dir",required=True)
    p.add_argument("--resume",default=""); p.add_argument("--max_steps",type=int,default=0)
    a=p.parse_args()
    local_rank=int(os.environ.get("LOCAL_RANK","0"))
    world=int(os.environ.get("WORLD_SIZE","1"))
    distributed=world>1
    if distributed:
        torch.cuda.set_device(local_rank); dist.init_process_group("nccl")
        device=torch.device("cuda",local_rank)
    else:
        device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg,tcfg=load_model_config(a.config)
    torch.manual_seed(int(tcfg.get("seed",42)))
    model=NEXUSMC(cfg).to(device)
    model.gradient_checkpointing=bool(tcfg.get("gradient_checkpointing", False))
    if tcfg.get("bf16",True) and device.type=="cuda" and torch.cuda.is_bf16_supported():
        dtype=torch.bfloat16
    elif device.type=="cuda": dtype=torch.float16
    else: dtype=torch.float32
    if distributed: model=DDP(model,device_ids=[local_rank])
    raw=model.module if distributed else model
    opt=AdamW(raw.parameters(),lr=float(tcfg.get("learning_rate",2e-4)),
              weight_decay=float(tcfg.get("weight_decay",0.1)),betas=(0.9,0.95))
    start=0
    if a.resume:
        ck=load_checkpoint(a.resume,raw,opt,device); start=int(ck.get("step",0))
    data=load_tokens(a.data)
    seq=int(tcfg.get("sequence_length",2048)); micro=int(tcfg.get("micro_batch_size",1))
    accum=int(tcfg.get("gradient_accumulation_steps",32))
    max_steps=a.max_steps or int(tcfg.get("max_steps",100000))
    out=Path(a.out_dir); out.mkdir(parents=True,exist_ok=True)
    scaler=torch.cuda.amp.GradScaler(enabled=(dtype==torch.float16))
    raw.train()
    for step in range(start,max_steps):
        opt.zero_grad(set_to_none=True)
        running=0.0
        for _ in range(accum):
            x=get_batch(data,micro,seq,device)
            y=x.clone()
            with torch.autocast(device_type=device.type,dtype=dtype,enabled=(device.type=="cuda")):
                result=model(x,labels=y); loss=result["loss"]/accum
            scaler.scale(loss).backward()
            running += loss.item()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(raw.parameters(),1.0)
        scaler.step(opt); scaler.update()
        if step%int(tcfg.get("log_every",10))==0 and local_rank==0:
            print(f"step={step} loss={running:.4f} lr={opt.param_groups[0]['lr']:.3g}",flush=True)
        if (step+1)%int(tcfg.get("save_every",1000))==0 and local_rank==0:
            save_checkpoint(out/f"step_{step+1}.pt",raw,opt,step+1,cfg)
    if local_rank==0:
        save_checkpoint(out/"final.pt",raw,opt,max_steps,cfg)
    if distributed: dist.destroy_process_group()
if __name__=="__main__": main()
