import sys
from pathlib import Path as _BootstrapPath
sys.path.insert(0, str(_BootstrapPath(__file__).resolve().parents[1]))
import argparse, json, math
from pathlib import Path
import torch
from nexus_mc.model import ModelConfig,NEXUSMC
from training.common import load_tokens,load_checkpoint
def main():
    p=argparse.ArgumentParser();p.add_argument("--config",required=True)
    p.add_argument("--checkpoint",required=True);p.add_argument("--data",required=True)
    p.add_argument("--seq_len",type=int,default=1024);p.add_argument("--batches",type=int,default=50)
    a=p.parse_args();device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg=ModelConfig.from_dict(json.loads(Path(a.config).read_text()))
    model=NEXUSMC(cfg).to(device);load_checkpoint(a.checkpoint,model,map_location=device);model.eval()
    data=load_tokens(a.data); losses=[]
    with torch.inference_mode():
        for _ in range(a.batches):
            s=torch.randint(0,len(data)-a.seq_len-1,(1,)).item()
            x=torch.tensor(data[s:s+a.seq_len].astype("int64")[None,:],device=device)
            losses.append(model(x,labels=x)["loss"].item())
    avg=sum(losses)/len(losses);print(f"validation_loss={avg:.4f} perplexity={math.exp(min(avg,20)):.4f}")
if __name__=="__main__":main()
