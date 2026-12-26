import sys
from pathlib import Path as _BootstrapPath
sys.path.insert(0, str(_BootstrapPath(__file__).resolve().parents[1]))
import argparse
from pathlib import Path
import sentencepiece as spm

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input_dir", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--vocab_size", type=int, default=32000)
    a = p.parse_args()
    src = Path(a.input_dir)
    out = Path(a.output_dir); out.mkdir(parents=True, exist_ok=True)
    corpus = sorted(str(x) for x in src.rglob("*.txt"))
    if not corpus:
        raise SystemExit("No .txt training files found.")
    spm.SentencePieceTrainer.train(
        input=",".join(corpus), model_prefix=str(out / "tokenizer"),
        vocab_size=a.vocab_size, model_type="bpe", character_coverage=0.9995,
        pad_id=0, unk_id=1, bos_id=2, eos_id=3,
        user_defined_symbols=["<|user|>", "<|assistant|>", "<|system|>"]
    )
    print("Tokenizer saved to", out)
if __name__ == "__main__": main()
