import sys
from pathlib import Path as _BootstrapPath
sys.path.insert(0, str(_BootstrapPath(__file__).resolve().parents[1]))
import argparse,json
from pathlib import Path
import torch,sentencepiece as spm
from nexus_mc.model import ModelConfig,NEXUSMC
from training.common import load_checkpoint

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--config",required=True);p.add_argument("--checkpoint",required=True)
    p.add_argument("--tokenizer",required=True);p.add_argument("--prompt",required=True)
    p.add_argument("--max_new_tokens",type=int,default=200);p.add_argument("--temperature",type=float,default=0.7)
    a=p.parse_args()
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg=ModelConfig.from_dict(json.loads(Path(a.config).read_text()))
    model=NEXUSMC(cfg).to(device)
    load_checkpoint(a.checkpoint,model,map_location=device);model.eval()
    tok=spm.SentencePieceProcessor(model_file=a.tokenizer)
    ids=torch.tensor([tok.encode(a.prompt,out_type=int)],device=device)
    with torch.inference_mode():
        out=model.generate(ids,a.max_new_tokens,a.temperature,eos_token_id=tok.eos_id())
    print(tok.decode(out[0].tolist()))
if __name__=="__main__":main()
