"""Training-free NCM tokenizer: build a multiscale residual VQ-VAE checkpoint with ZERO gradient steps.

Output is a plain upstream `models.vqvae.VQVAE` state dict (+ its config), so HazyResearch/ncm loads it unchanged
(`VQVAETokenizer.from_config` with the written vqvae config).

How it works
  * Token embedding: random Gaussian, every row centred (mean 0) and scaled to the same norm.
    Encoder = this lookup only (no positional embedding, no blocks, no pre-quant norm).
  * Codebooks: residual k-means per level on a sample of training windows (coarse -> fine, area down-sampling,
    linear up-sampling; the same operators upstream uses when its learned samplers are switched off).
  * Decoder: upstream's one-block decoder turned into an exact "nearest token" read-out:
      - block output projections (attention + MLP c_proj) = 0  -> the block is the identity (residual path only);
      - final LayerNorm weight = 1 (no bias);
      - output layer = the embedding table E.
    Because every row of E has mean 0 and the same norm, argmax_v E_v . LN(z) = argmax_v E_v . z
    = argmin_v ||z - E_v||  (verified numerically by `check_decoder`).

  python kmeans_tok.py <windows.npy (N x L, token ids)> <out_dir> [--vocab V] [--levels 1,8,...] [--cb 4096]
                       [--last-cb 4096] [--dim 384] [--n-fit 2500] [--iters 20] [--seed 0]
"""
import os, sys, time, json, argparse, resource

GB = int(os.environ.get("MEM_LIMIT_GB", "60"))
resource.setrlimit(resource.RLIMIT_AS, (GB << 30, GB << 30))
sys.path.insert(0, os.environ.get("NCM_REPO", "ncm"))
import numpy as np
import torch
from omegaconf import OmegaConf
from models.vqvae import VQVAE

TS_LEVELS = "1,8,16,24,32,40,52,64,76,92,108,128"   # official TinyStories pyramid (641 codes for 128 tokens)


def vqvae_config(V, L, D, levels, cbs):
    vq = dict(clss="multiscale_residual_vector_quantizer", decay=0.99, epsilon=1e-5, commitment_cost=0.25,
              learned_l1_sampling=False, learned_l1_cascade=False, learned_l1_cascade_base=4,
              learned_l1_cascade_norm=False, learned_l1_cascade_norm_final=False, learned_all_sampling=False,
              quant_resi=dict(enabled=False, ratio=0.5, share_mode=0, learnable_ratio=False),
              aux=dict(fine_drop=dict(prob=0.0, min_keep=1)),
              levels=dict(use_manual_levels=True, manual_levels=list(levels)))
    return dict(n_layers=6, embed_dim=D, in_vocab_size=V, context_length=L, compression_factor=1, dropout=0.0,
                pre_quant_groupnorm=None, use_qk_norm=True, pre_quant_dropout=0.0, enc_positional=False,
                vqvae_vocab_size=list(cbs), vector_quantizer_config=vq)


@torch.no_grad()
def build(windows, V, levels, cbs, D=384, n_fit=2500, iters=20, seed=0, dev="cuda"):
    torch.manual_seed(seed); np.random.seed(seed)
    L = levels[-1]
    cfg = vqvae_config(V, L, D, levels, cbs)
    vqm = VQVAE(**OmegaConf.create(cfg)).to(dev).eval()
    t0 = time.time()
    # 1) embedding: centred rows of equal norm
    E = torch.randn(V, D, device=dev)
    E = E - E.mean(1, keepdim=True)
    E = E / E.norm(dim=1, keepdim=True) * D ** 0.5
    vqm.encoder.wte.weight.copy_(E)
    # 2) decoder = exact nearest-token read-out
    dec = vqm.decoder
    for blk in [dec.middle_block, *dec.extra_blocks]:
        for lin in (blk.attn.c_proj, blk.mlp.c_proj):
            lin.weight.zero_()
            if lin.bias is not None:
                lin.bias.zero_()
    dec.ln_f.weight.fill_(1.0)
    dec.output_layer.weight.copy_(E)
    # 3) residual k-means per level
    pick = np.random.choice(len(windows), size=min(n_fit, len(windows)), replace=False)
    x = torch.as_tensor(np.asarray(windows[np.sort(pick)], dtype=np.int64), device=dev)
    z = vqm._encode_pre_quant(x).float()
    rest, vq = z.clone(), vqm.vq
    for i, lv in enumerate(levels):
        xl = vq._down_for_quant(rest, i, lv) if i != len(levels) - 1 else rest
        flat = xl.reshape(-1, D)
        vq.kmeans_init_level(i, flat, n_iters=iters)
        idx = torch.cat([vq._distances(fb, vq.embeddings[i].weight).argmin(1) for fb in flat.split(16384)]).view(len(x), lv)
        q = vq.embeddings[i](idx)
        q = vq._up_to_full(q, i, L) if i != len(levels) - 1 else q
        rest = rest - vq._apply_quant_resi(q, i)
    if dev == "cuda":
        torch.cuda.synchronize()
    info = dict(build_seconds=round(time.time() - t0, 2), residual_ratio=float(rest.norm(dim=-1).mean() / z.norm(dim=-1).mean()),
                n_fit=len(x), iters=iters, seed=seed, dim=D, levels=list(levels), codebooks=list(cbs), vocab=V)
    return vqm, cfg, info


@torch.no_grad()
def check_decoder(vqm, windows, n=256, dev="cuda"):
    """Share of positions where the upstream decoder's argmax equals the explicit nearest-token read-out."""
    x = torch.as_tensor(np.asarray(windows[:n], dtype=np.int64), device=dev)
    zq = vqm.vq.idx_to_z_q(vqm.encode(x))
    a = vqm.decoder(zq).argmax(-1)
    E = vqm.encoder.wte.weight
    b = torch.cat([torch.cdist(zb, E[None].expand(zb.shape[0], -1, -1)).argmin(-1) for zb in zq.split(32)])
    return float((a == b).float().mean())


def save(vqm, cfg, info, out):
    os.makedirs(out, exist_ok=True)
    torch.save({"model": vqm.state_dict(), "config": cfg, "info": info}, f"{out}/tokenizer.pt")
    OmegaConf.save(OmegaConf.create(cfg), f"{out}/vqvae.yaml")
    json.dump(info, open(f"{out}/info.json", "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("windows"); ap.add_argument("out")
    ap.add_argument("--vocab", type=int, default=8192)
    ap.add_argument("--levels", default=TS_LEVELS)
    ap.add_argument("--cb", type=int, default=4096); ap.add_argument("--last-cb", type=int, default=0)
    ap.add_argument("--dim", type=int, default=384); ap.add_argument("--n-fit", type=int, default=2500)
    ap.add_argument("--iters", type=int, default=20); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    levels = [int(v) for v in a.levels.split(",")]
    cbs = [a.cb] * len(levels)
    if a.last_cb:
        cbs[-1] = a.last_cb
    win = np.load(a.windows, mmap_mode="r")
    vqm, cfg, info = build(win, a.vocab, levels, cbs, a.dim, a.n_fit, a.iters, a.seed)
    info["decoder_check"] = check_decoder(vqm, win)
    save(vqm, cfg, info, a.out)
    print(json.dumps(info))
