import sys
from pathlib import Path as _BootstrapPath
sys.path.insert(0, str(_BootstrapPath(__file__).resolve().parents[1]))
import argparse
from pathlib import Path
import numpy as np
import sentencepiece as spm
from tqdm import tqdm

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--input_dir", required=True); p.add_argument("--tokenizer", required=True)
    p.add_argument("--output_dir", required=True)
    a=p.parse_args()
    out=Path(a.output_dir); out.mkdir(parents=True,exist_ok=True)
    processor=spm.SentencePieceProcessor(model_file=a.tokenizer)
    files=sorted(Path(a.input_dir).rglob("*.txt"))
    if not files: raise SystemExit("No .txt files found.")
    ids=[]
    for f in tqdm(files, desc="Tokenizing"):
        text=f.read_text(encoding="utf-8",errors="ignore").strip()
        if text:
            ids.extend(processor.encode(text, out_type=int))
            ids.append(processor.eos_id())
    if len(ids)<100: raise SystemExit("Corpus too small; provide a larger text corpus.")
    arr=np.asarray(ids,dtype=np.uint32)
    split=int(len(arr)*0.98)
    arr[:split].tofile(out/"train.bin")
    arr[split:].tofile(out/"valid.bin")
    print(f"Saved {split:,} train and {len(arr)-split:,} validation tokens.")
if __name__=="__main__": main()
