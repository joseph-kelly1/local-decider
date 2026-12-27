"""Time per message without a graphics card, on 8 threads: the mean of 6 real messages, one at a time.
    . ../m1/env.sh; "$LOCAL_DECIDER_ENGINE" cpu.py"""
import time, torch
from bench import Joint, data
torch.set_num_threads(8)
for k in ("nli", "nlibase", "gliner"):
    m = Joint(k).eval()
    for s in ("commands", "bank"):
        rs = data(s)[2][:6]
        with torch.no_grad():
            m(rs[:1], [range(len(rs[0]["names"]))], 512); t = time.time()
            for r in rs: m([r], [range(len(r["names"]))], 512)
        print(k, s, round((time.time() - t) / 6 * 1000), "ms per message on 8 CPU threads", flush=True)
