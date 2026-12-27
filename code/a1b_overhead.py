"""A1b - How much of the batch-1 'NCM speedup' is framework overhead?

Same-shape AR (12 x 768, vocab 8192, random init) timed three ways:
  hf_generate : transformers .generate() (as in A1 and in upstream issue #26)
  lean_loop   : hand-written sampling loop with KV cache (no generate() wrapper)
  lean_graph  : lean loop with static KV cache + CUDA graph per step (removes Python/launch overhead)
NCM itself is timed eagerly here; the CUDA-graph NCM timing is in a1c_ncm_graph.py.
Also logs pure GPU time of one full-canvas forward for both models.
Usage: python a1b_overhead.py <ncm_repo> <ckpt_dir> <out.json>
"""
import os, sys, time, json, resource
resource.setrlimit(resource.RLIMIT_AS, (60 << 30, 60 << 30))
NCM_REPO, CK, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, NCM_REPO)
import numpy as np
import torch
from transformers import GPT2Config, GPT2LMHeadModel
from transformers.cache_utils import StaticCache

dev = "cuda"
REPS = 5
LENGTHS, BATCHES = [16, 32, 64, 128], [1, 16, 64]
EOS = 0


def gpu_state():
    return os.popen("nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader").read().strip()


ar = GPT2LMHeadModel(GPT2Config(vocab_size=8192, n_positions=160, n_embd=768, n_layer=12, n_head=12,
                                bos_token_id=EOS, eos_token_id=EOS, pad_token_id=None)).to(dev).eval()
# pad_token_id=None: GPT-2's pad check does a host sync that breaks CUDA-graph capture


@torch.no_grad()
def hf_generate(B, L):
    inp = torch.full((B, 1), EOS, device=dev)
    return ar.generate(inp, attention_mask=torch.ones_like(inp), max_new_tokens=L, min_new_tokens=L, do_sample=True,
                       temperature=1.0, top_k=0, top_p=1.0, pad_token_id=EOS, use_cache=True)


@torch.no_grad()
def lean_loop(B, L):
    x = torch.full((B, 1), EOS, device=dev)
    out = ar(input_ids=x, use_cache=True)
    past, toks = out.past_key_values, []
    for _ in range(L):
        nxt = torch.multinomial(torch.softmax(out.logits[:, -1].float(), -1), 1)
        toks.append(nxt)
        out = ar(input_ids=nxt, past_key_values=past, use_cache=True)
        past = out.past_key_values
    return torch.cat(toks, 1)


# --- CUDA-graph decoding step with a static cache (one graph per batch size) ---
graphs = {}


def build_graph(B, maxlen=136):
    cache = StaticCache(config=ar.config, max_batch_size=B, max_cache_len=maxlen, device=dev, dtype=torch.float32)
    ids = torch.full((B, 1), EOS, device=dev, dtype=torch.long)
    pos = torch.zeros(1, device=dev, dtype=torch.long)
    am = torch.ones(B, maxlen, device=dev, dtype=torch.long)   # static mask; causality comes from cache_position
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s), torch.no_grad():
        for _ in range(3):
            ar(input_ids=ids, attention_mask=am, past_key_values=cache, cache_position=pos, use_cache=True)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g), torch.no_grad():
        logits = ar(input_ids=ids, attention_mask=am, past_key_values=cache, cache_position=pos, use_cache=True).logits
    graphs[B] = (g, ids, pos, logits, cache)


@torch.no_grad()
def lean_graph(B, L):
    if B not in graphs:
        build_graph(B)
    g, ids, pos, logits, cache = graphs[B]
    cache.reset(); ids.fill_(EOS); toks = []
    for t in range(L):
        pos.fill_(t); g.replay()
        nxt = torch.multinomial(torch.softmax(logits[:, -1].float(), -1), 1)   # sampling outside the graph
        toks.append(nxt); ids.copy_(nxt)
    return torch.cat(toks, 1)


def timeit(fn, B, L):
    try:
        fn(B, L); torch.cuda.synchronize()
    except Exception as e:   # report, don't crash the matrix
        import traceback; traceback.print_exc()
        return {"error": repr(e)[:300]}
    t = []
    for _ in range(REPS):
        torch.cuda.synchronize(); t0 = time.perf_counter(); fn(B, L); torch.cuda.synchronize()
        t.append(time.perf_counter() - t0)
    return {"ms_median": 1000 * float(np.median(t)), "ms_min": 1000 * float(np.min(t)), "gpu": gpu_state()}


res = {"meta": {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
                "cpu": os.popen("lscpu | grep 'Model name'").read().strip(), "gpu_start": gpu_state()}, "points": []}
torch.manual_seed(0)
for B in BATCHES:
    for L in LENGTHS:
        row = {"batch": B, "length": L}
        for name, fn in (("hf_generate", hf_generate), ("lean_loop", lean_loop), ("lean_graph", lean_graph)):
            row[name] = timeit(fn, B, L)
        res["points"].append(row)
        print(json.dumps({k: (v.get("ms_median", v.get("error")) if isinstance(v, dict) else v) for k, v in row.items()}), flush=True)
        json.dump(res, open(OUT, "w"), indent=1)
json.dump(res, open(OUT, "w"), indent=1)
print("DONE")
