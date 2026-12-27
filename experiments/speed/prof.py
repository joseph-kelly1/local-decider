import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[2] / "local_decider"))
import torch, engine_worker as w
from attention import library, quick
m = w.Model("large", "cuda"); m.net.deberta.embeddings.requires_grad_(False)
library(m.net) if "lib" in sys.argv else quick(m.net, torch)
m.net.train()
def pairs(n, L): return [torch.randint(5, 120000, (L,)).tolist() for i in range(n)]
def step(ps): (m.forward(ps).sum() * 128).backward(); m.net.zero_grad()
def timed(n, L, k=8):
    ps = pairs(n, L); step(ps); step(ps); torch.cuda.synchronize(); ts = []
    for _ in range(k): t = time.perf_counter(); step(ps); torch.cuda.synchronize(); ts.append(round(1000 * (time.perf_counter() - t)))
    print((n, L), ts, "tokens/s", round(n * L / (sorted(ts)[k // 2] / 1000)), flush=True)
for s in ((64, 40), (64, 64), (32, 128), (16, 128)): timed(*s)
ps = pairs(64, 64)
from torch.profiler import profile, ProfilerActivity as A
with profile(activities=[A.CPU, A.CUDA]) as p:
    for _ in range(3): step(ps)
    torch.cuda.synchronize()
print(p.key_averages().table(sort_by="self_cuda_time_total", row_limit=22, max_name_column_width=45)[:6500])
