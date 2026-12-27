"""A1c - NCM generation captured as one CUDA graph (fair counterpart to the CUDA-graph AR loop in a1b).
Times eager vs. graph-replayed NCM (official TinyStories checkpoint, 12 levels, canvas 128), incl. tokenizer decoder.
Usage: python a1c_ncm_graph.py <ncm_repo> <ckpt_dir> <out.json>
"""
import os, sys, time, json, resource
resource.setrlimit(resource.RLIMIT_AS, (60 << 30, 60 << 30))
NCM_REPO, CK, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, NCM_REPO)
import numpy as np
import torch
from omegaconf import OmegaConf
from models.next_concept import NextConceptTransformer
from tokenization.vqvae_tokenizer import VQVAETokenizer

dev, REPS = "cuda", 5
cfg = OmegaConf.load(f"{NCM_REPO}/config/eval/tinystories.yaml")
cfg.tokenizer.vqvae.checkpoint_path = os.path.join(CK, cfg.checkpoints.tokenizer)
cfg.tokenizer.pre_tokenizer.vocab_file_path = os.path.join(CK, cfg.checkpoints.bpe_vocab)
cfg.tokenizer.pre_tokenizer.merges_file_path = os.path.join(CK, cfg.checkpoints.bpe_merges)
tk = VQVAETokenizer.from_config(cfg.tokenizer)
tk.vqvae = tk.vqvae.to(dev).eval()
net = NextConceptTransformer(vqvae_local=tk.vqvae, config=cfg.model).to(dev)
sd = torch.load(os.path.join(CK, cfg.checkpoints.generator), map_location="cpu", weights_only=False)
net.load_state_dict(sd["model"], strict=True); net.eval()
# Prefix is EOS (id 0) and never equals the pad id (1), so the prefix pad bias is all zeros anyway.
# Disabling it removes a host->device torch.tensor() call that CUDA-graph capture forbids; output is unchanged.
net.prefix_pad_id = None
EOS = tk.pre_tokenizer.eos_token_id
L0_P = sd["inference"]["level0_unigram"].float().to(dev)
vq = tk.vqvae.vq
L0 = list(vq.levels)[0]


@torch.no_grad()
def body(l0, pre):
    g = net.generate(l0, pre, temperature=1.0, top_k=0, top_p=1.0)
    _, zl = vq.idx_to_zhats(g, return_zlevels=True)
    return tk.vqvae.decoder(zl[-1]).argmax(-1)


def eager(B):
    l0 = torch.multinomial(L0_P, B * L0, replacement=True).view(B, L0)
    return body(l0, torch.full((B, 1), EOS, device=dev))


graphs = {}


def graphed(B):
    if B not in graphs:
        l0 = torch.multinomial(L0_P, B * L0, replacement=True).view(B, L0)
        pre = torch.full((B, 1), EOS, device=dev)
        s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                body(l0, pre)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = body(l0, pre)
        graphs[B] = (g, l0, out)
    g, l0, out = graphs[B]
    l0.copy_(torch.multinomial(L0_P, B * L0, replacement=True).view(B, L0))
    g.replay()
    return out


def timeit(fn, B):
    try:
        fn(B); torch.cuda.synchronize()
    except Exception as e:
        import traceback; traceback.print_exc(); return {"error": repr(e)[:300]}
    t = []
    for _ in range(REPS):
        torch.cuda.synchronize(); t0 = time.perf_counter(); fn(B); torch.cuda.synchronize()
        t.append(time.perf_counter() - t0)
    return {"ms_median": 1000 * float(np.median(t)), "ms_min": 1000 * float(np.min(t)),
            "gpu": os.popen("nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader").read().strip()}


torch.manual_seed(0)
res = {"points": []}
for B in (1, 16, 64):
    row = {"batch": B, "ncm_eager": timeit(eager, B), "ncm_graph": timeit(graphed, B)}
    # sanity: graph output is real text-token ids, not constant garbage
    o = graphed(B)
    row["graph_output_distinct_tokens"] = int(torch.unique(o).numel())
    res["points"].append(row); print(json.dumps({k: (v.get("ms_median", v.get("error")) if isinstance(v, dict) else v) for k, v in row.items()}), flush=True)
    json.dump(res, open(OUT, "w"), indent=1)
ex = tk.pre_tokenizer.decode(graphed(1)[0].tolist())
res["graph_example_text"] = ex[:400]
json.dump(res, open(OUT, "w"), indent=1)
print("EXAMPLE", ex[:300]); print("DONE")
