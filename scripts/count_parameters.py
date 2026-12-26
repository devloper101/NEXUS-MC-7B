import sys
from pathlib import Path as _BootstrapPath
sys.path.insert(0, str(_BootstrapPath(__file__).resolve().parents[1]))
import json
from pathlib import Path
from nexus_mc.model import ModelConfig, NEXUSMC
cfg=ModelConfig.from_dict(json.loads(Path("configs/7b.json").read_text()))
m=NEXUSMC(cfg)
n=sum(p.numel() for p in m.parameters())
print(f"Parameters: {n:,} ({n/1e9:.3f}B)")
print(f"BF16 weights only: {n*2/1024**3:.2f} GiB")
