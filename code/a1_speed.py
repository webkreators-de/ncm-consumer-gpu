"""A1 - Inference speed matrix: NCM (official TinyStories checkpoint) vs. autoregressive (AR) baselines.

Axes: output length (16/32/64/128 tokens) x batch size (1/4/16/64).
NCM always fills its fixed 128-token canvas, so its cost does not depend on the requested length.
AR baselines:
  ar_same_shape : GPT-2 with the NCM generator's shape (12 x 768, vocab 8192), random init, KV cache, eager.
  ar_ts33m      : roneneldan/TinyStories-33M (real trained model, different tokenizer).
All timings include NCM's tokenizer decoder (codes -> tokens). No CUDA graphs, no torch.compile for either side.
The GPU may be shared with other jobs; foreign memory/utilization is logged at every point.

Usage: python a1_speed.py <ncm_repo> <checkpoint_dir> <out.json>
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
from transformers import GPT2Config, GPT2LMHeadModel, AutoModelForCausalLM

LENGTHS = [16, 32, 64, 128]
BATCHES = [1, 4, 16, 64]
REPS = 5
dev = "cuda"


def gpu_state():
    return os.popen("nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader").read().strip()


# ---------------- NCM ----------------
cfg = OmegaConf.load(f"{NCM_REPO}/config/eval/tinystories.yaml")
cfg.tokenizer.vqvae.checkpoint_path = os.path.join(CK, cfg.checkpoints.tokenizer)
cfg.tokenizer.pre_tokenizer.vocab_file_path = os.path.join(CK, cfg.checkpoints.bpe_vocab)
cfg.tokenizer.pre_tokenizer.merges_file_path = os.path.join(CK, cfg.checkpoints.bpe_merges)
tk = VQVAETokenizer.from_config(cfg.tokenizer)
tk.vqvae = tk.vqvae.to(dev).eval()
net = NextConceptTransformer(vqvae_local=tk.vqvae, config=cfg.model).to(dev)
sd = torch.load(os.path.join(CK, cfg.checkpoints.generator), map_location="cpu", weights_only=False)
net.load_state_dict(sd["model"], strict=True)
net.eval()
EOS = tk.pre_tokenizer.eos_token_id
L0_P = sd["inference"]["level0_unigram"].float().to(dev)
vq = tk.vqvae.vq
LEVELS = list(vq.levels)


@torch.no_grad()
def ncm_gen(B, _L):
    l0 = torch.multinomial(L0_P, B * LEVELS[0], replacement=True).view(B, LEVELS[0])
    g = net.generate(l0, torch.full((B, 1), EOS, device=dev), temperature=1.0, top_k=0, top_p=1.0)
    _, zl = vq.idx_to_zhats(g, return_zlevels=True)
    return tk.vqvae.decoder(zl[-1]).argmax(-1)


# ---------------- AR baselines ----------------
ar_same = GPT2LMHeadModel(GPT2Config(vocab_size=8192, n_positions=160, n_embd=768, n_layer=12, n_head=12,
                                     bos_token_id=EOS, eos_token_id=EOS, pad_token_id=EOS)).to(dev).eval()
from transformers import AutoConfig
from huggingface_hub import hf_hub_download
ar_ts = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained("roneneldan/TinyStories-33M"))
ar_ts.load_state_dict(torch.load(hf_hub_download("roneneldan/TinyStories-33M", "pytorch_model.bin"),
                                 map_location="cpu", weights_only=True), strict=False)
ar_ts.tie_weights()
ar_ts = ar_ts.to(dev).eval()


def ar_fn(model, start_id):
    @torch.no_grad()
    def gen(B, L):
        inp = torch.full((B, 1), start_id, device=dev)
        return model.generate(inp, attention_mask=torch.ones_like(inp), max_new_tokens=L, min_new_tokens=L,
                              do_sample=True, temperature=1.0, top_k=0, top_p=1.0, pad_token_id=start_id, use_cache=True)
    return gen


def timeit(fn, B, L):
    try:
        fn(B, L); torch.cuda.synchronize()
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        return {"oom": True}
    t = []
    for _ in range(REPS):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        fn(B, L)
        torch.cuda.synchronize(); t.append(time.perf_counter() - t0)
    return {"ms_median": 1000 * float(np.median(t)), "ms_min": 1000 * float(np.min(t)),
            "ms_all": [round(1000 * x, 2) for x in t], "gpu": gpu_state()}


res = {"meta": {
    "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "reps": REPS,
    "ncm_generator_params_M": sum(p.numel() for p in net.parameters()) / 1e6,
    "ncm_levels": LEVELS, "ncm_canvas": 128,
    "ar_same_shape_params_M": sum(p.numel() for p in ar_same.parameters()) / 1e6,
    "ar_ts33m_params_M": sum(p.numel() for p in ar_ts.parameters()) / 1e6,
    "gpu_state_start": gpu_state()}, "points": []}
torch.manual_seed(0)
models = {"ncm": ncm_gen, "ar_same_shape": ar_fn(ar_same, EOS), "ar_ts33m": ar_fn(ar_ts, ar_ts.config.eos_token_id)}
for B in BATCHES:
    ncm_t = timeit(ncm_gen, B, 128)          # NCM cost is length-independent: measure once per batch
    for L in LENGTHS:
        row = {"batch": B, "length": L, "ncm": ncm_t}
        for name in ("ar_same_shape", "ar_ts33m"):
            torch.cuda.empty_cache()
            row[name] = timeit(models[name], B, L)
            if "ms_median" in row[name] and "ms_median" in ncm_t:
                row[f"speedup_ncm_vs_{name}"] = row[name]["ms_median"] / ncm_t["ms_median"]
        res["points"].append(row)
        print(json.dumps({k: (v if not isinstance(v, dict) else v.get("ms_median")) for k, v in row.items()}), flush=True)
        json.dump(res, open(OUT, "w"), indent=1)
res["meta"]["gpu_state_end"] = gpu_state()
json.dump(res, open(OUT, "w"), indent=1)
print("DONE", OUT)
