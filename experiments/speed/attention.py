"""A faster but equal way to work out DeBERTa's attention. The library multiplies every word with all 512 relative positions, twice
per layer, although a text of 60 tokens only has 119 of them. This one uses the ones that occur.
    . ../m1/env.sh; $LOCAL_DECIDER_ENGINE attention.py       checks that the scores are the same, and times both"""
import sys, time, types
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[2] / "local_decider"))


def quick(net, torch, half=False):
    from transformers.models.deberta_v2 import modeling_deberta_v2 as lib
    F = torch.nn.functional; notes = {}

    @torch.inference_mode(False)       # what is kept here is used in training too
    def places(n, a, device):
        key = n, a.position_buckets, a.max_relative_positions
        if key not in notes:
            r = lib.build_relative_position(torch.empty(1, n, 1, device=device), torch.empty(1, n, 1, device=device), a.position_buckets, a.max_relative_positions)[0]
            at = (r + a.pos_ebd_size).clamp(0, 2 * a.pos_ebd_size - 1); used, where = at.unique(return_inverse=True)
            back = (a.pos_ebd_size - r).clamp(0, 2 * a.pos_ebd_size - 1); used2, where2 = back.unique(return_inverse=True)
            if len(notes) > 400: notes.clear()
            notes[key] = used, where, used2, where2
        return notes[key]

    def forward(self, hidden_states, attention_mask, output_attentions=False, query_states=None, relative_pos=None, rel_embeddings=None):
        b, n, _ = hidden_states.shape; h, d = self.num_attention_heads, self.attention_head_size
        split = lambda x: x.view(*x.shape[:-1], h, d).transpose(-3, -2)
        q = split(self.query_proj(hidden_states if query_states is None else query_states)); k = split(self.key_proj(hidden_states)); v = split(self.value_proj(hidden_states))
        used, where, used2, where2 = places(n, self, hidden_states.device); rel = self.pos_dropout(rel_embeddings)
        kp, qp = (self.key_proj, self.query_proj) if self.share_att_key else (self.pos_key_proj, self.pos_query_proj)
        pk, pq = split(kp(rel[used])), split(qp(rel[used2])); scale = (3 * d) ** .5
        s = q @ (k / scale).transpose(-1, -2)
        s = s + (q @ (pk / scale).transpose(-1, -2)).gather(-1, where.expand(b, h, n, n))
        s = s + (k @ (pq / scale).transpose(-1, -2)).gather(-1, where2.expand(b, h, n, n)).transpose(-1, -2)
        s = s.masked_fill(~attention_mask.bool(), torch.finfo(s.dtype).min)
        with torch.autocast(s.device.type, enabled=not half): p = F.softmax(s, -1)      # half: keep these in 16 bits, which is most of what long texts need
        p = self.dropout(p); return (p @ v).transpose(1, 2).reshape(b, n, h * d), p if output_attentions else None
    for m in net.modules():
        if isinstance(m, lib.DisentangledSelfAttention): m.forward = types.MethodType(forward, m)



def library(net):
    """The library's own attention again: the engine puts its quicker one in by itself."""
    for m in net.modules():
        if type(m).__name__ == "DisentangledSelfAttention": m.__dict__.pop("forward", None)


if __name__ == "__main__":
    import torch, engine_worker as w
    m = w.Model(sys.argv[1] if len(sys.argv) > 1 else "large", "cuda"); print({k: getattr(m.net.config, k, None) for k in ("position_buckets", "share_att_key", "pos_att_type", "norm_rel_ebd", "conv_kernel_size", "hidden_dropout_prob", "attention_probs_dropout_prob")})
    def pairs(n, L): g = torch.Generator().manual_seed(n + L); return [torch.randint(5, 120000, (L - (i % 3) * 5,), generator=g).tolist() for i in range(n)]
    shapes = [(64, 40), (64, 64), (32, 128), (8, 512), (4, 900)]
    def run(tag):
        out = {}
        for n, L in shapes:
            ps = pairs(n, L); 
            with torch.inference_mode(): out[n, L] = m.forward(ps).cpu()
            m.net.train(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            try:
                for i in range(4):
                    if i == 1: torch.cuda.synchronize(); t = time.perf_counter()
                    (m.forward(ps).sum() * 128).backward(); m.net.zero_grad()
                torch.cuda.synchronize(); print(tag, (n, L), "train step ms", round(1000 / 3 * (time.perf_counter() - t)), "GB", round(torch.cuda.max_memory_allocated() / 2**30, 1), flush=True)
            except torch.OutOfMemoryError: print(tag, (n, L), "out of memory", flush=True); m.net.zero_grad()
            m.net.eval()
        return out
    library(m.net); a = run("library"); quick(m.net, torch); b = run("quick")
    for k in a: print(k, "largest difference in score", round(float((a[k] - b[k]).abs().max()), 4), "of", round(float(a[k].abs().max()), 2))
