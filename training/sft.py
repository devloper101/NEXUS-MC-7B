"""Simple full-parameter SFT reference loop. Full 7B SFT needs substantial GPU memory.
For practical adaptation, add PEFT LoRA or use a distributed memory-efficient trainer."""
import sys
from pathlib import Path as _BootstrapPath
sys.path.insert(0, str(_BootstrapPath(__file__).resolve().parents[1]))
import argparse, json
from pathlib import Path
import torch
from torch.optim import AdamW
from nexus_mc.model import ModelConfig,NEXUSMC
from training.common import load_model_config,load_checkpoint,save_checkpoint
import sentencepiece as spm

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--config",required=True);p.add_argument("--checkpoint",required=True)
    p.add_argument("--data",required=True);p.add_argument("--tokenizer",required=True)
    p.add_argument("--out_dir",required=True);p.add_argument("--steps",type=int,default=1000)
    a=p.parse_args()
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg,tcfg=load_model_config(a.config); tok=spm.SentencePieceProcessor(model_file=a.tokenizer)
    model=NEXUSMC(cfg).to(device);load_checkpoint(a.checkpoint,model,map_location=device)
    opt=AdamW(model.parameters(),lr=1e-5)
    records=[json.loads(x) for x in Path(a.data).read_text(encoding="utf-8").splitlines() if x.strip()]
    if not records: raise SystemExit("No SFT records.")
    model.train()
    for step in range(a.steps):
        r=records[step%len(records)]
        prompt=f"<|user|>\n{r.get('instruction','')}\n{r.get('input','')}\n<|assistant|>\n"
        full=prompt+str(r.get("output",""))+tok.id_to_piece(tok.eos_id())
        ids=tok.encode(full,out_type=int)[:cfg.max_position_embeddings]
        if len(ids)<2: continue
        x=torch.tensor([ids],device=device)
        opt.zero_grad(set_to_none=True)
        loss=model(x,labels=x)["loss"];loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step()
        if step%10==0: print(f"sft step={step} loss={loss.item():.4f}")
    out=Path(a.out_dir);out.mkdir(parents=True,exist_ok=True)
    save_checkpoint(out/"sft_final.pt",model,opt,a.steps,cfg)
if __name__=="__main__":main()
