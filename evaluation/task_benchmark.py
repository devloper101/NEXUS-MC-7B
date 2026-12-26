import sys
from pathlib import Path as _BootstrapPath
sys.path.insert(0, str(_BootstrapPath(__file__).resolve().parents[1]))
import argparse,json
from pathlib import Path
import torch,sentencepiece as spm
from nexus_mc.model import ModelConfig,NEXUSMC
from training.common import load_checkpoint

def main():
    p=argparse.ArgumentParser();p.add_argument("--config",required=True)
    p.add_argument("--checkpoint",required=True);p.add_argument("--tokenizer",required=True)
    p.add_argument("--benchmark",required=True);p.add_argument("--max_new_tokens",type=int,default=160)
    a=p.parse_args();device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg=ModelConfig.from_dict(json.loads(Path(a.config).read_text()))
    model=NEXUSMC(cfg).to(device);load_checkpoint(a.checkpoint,model,map_location=device);model.eval()
    tok=spm.SentencePieceProcessor(model_file=a.tokenizer)
    rows=[json.loads(x) for x in Path(a.benchmark).read_text(encoding="utf-8").splitlines() if x.strip()]
    for row in rows:
        prompt=f"<|user|>\n{row['question']}\n<|assistant|>\n"
        ids=torch.tensor([tok.encode(prompt,out_type=int)],device=device)
        with torch.inference_mode(): out=model.generate(ids,a.max_new_tokens,0.0,eos_token_id=tok.eos_id())
        answer=tok.decode(out[0].tolist())[len(prompt):]
        print(json.dumps({"id":row.get("id"),"question":row["question"],
                          "expected_reference":row.get("reference_answer",""),
                          "model_output":answer},ensure_ascii=False))
if __name__=="__main__":main()
