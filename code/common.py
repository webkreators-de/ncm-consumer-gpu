"""Shared helpers for the NCM-vs-AR measurement kit (TinyStories, official NCM tokenizer)."""
import os, sys, resource

GB = int(os.environ.get("MEM_LIMIT_GB", "60"))
resource.setrlimit(resource.RLIMIT_AS, (GB << 30, GB << 30))   # hard per-process memory cap (shared machine)

NCM_REPO = os.environ.get("NCM_REPO", "ncm")
CKPT = os.environ.get("NCM_CKPT", "artifacts/tinystories")
DATA = os.environ.get("TS_DATA", "data/tinystories")
WORK = os.environ.get("WORK", "work/a2")
sys.path.insert(0, NCM_REPO)

import torch
from omegaconf import OmegaConf

dev = "cuda"


def gpu_state():
    return os.popen("nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader").read().strip()


def load_official_tokenizer():
    """Frozen official NCM TinyStories tokenizer (VQ-VAE + BPE). Returns (tokenizer, config)."""
    from tokenization.vqvae_tokenizer import VQVAETokenizer
    cfg = OmegaConf.load(f"{NCM_REPO}/config/eval/tinystories.yaml")
    cfg.tokenizer.vqvae.checkpoint_path = os.path.join(CKPT, cfg.checkpoints.tokenizer)
    cfg.tokenizer.pre_tokenizer.vocab_file_path = os.path.join(CKPT, cfg.checkpoints.bpe_vocab)
    cfg.tokenizer.pre_tokenizer.merges_file_path = os.path.join(CKPT, cfg.checkpoints.bpe_merges)
    tk = VQVAETokenizer.from_config(cfg.tokenizer)
    km = os.environ.get("KM_TOK")          # B: swap in a training-free k-means tokenizer (dir written by kmeans_tok.py)
    if km:
        from models.vqvae import VQVAE
        ck = torch.load(f"{km}/tokenizer.pt", map_location="cpu", weights_only=False)
        tk.vqvae = VQVAE(**OmegaConf.create(ck["config"]))
        tk.vqvae.load_state_dict(ck["model"], strict=True)
        print("using k-means tokenizer", km, ck["info"], flush=True)
    pt = os.environ.get("PRE_TOK")         # B4: swap the BPE pre-tokenizer (tokenizers JSON, EOS id 0, PAD id 1)
    if pt:
        tk.pre_tokenizer = HFPreTok(pt)
    tk.vqvae = tk.vqvae.to(dev).eval()
    for p in tk.vqvae.parameters():
        p.requires_grad_(False)
    return tk, cfg


class HFPreTok:
    """Minimal stand-in for the NCM BPE pre-tokenizer, backed by a `tokenizers` JSON file."""
    def __init__(self, path):
        from tokenizers import Tokenizer
        self.tok = Tokenizer.from_file(path)
        self.eos_token_id, self.pad_token_id = self.tok.token_to_id("<|endoftext|>"), self.tok.token_to_id("<|pad|>")

    def encode(self, text):
        return self.tok.encode(text).ids

    def decode(self, ids):
        return self.tok.decode([int(i) for i in ids], skip_special_tokens=False)


def small_ncm_config(cfg, n_layer=6, n_embd=384, n_head=6, codebooks=None):
    """Official TinyStories generator config, shrunk to the given shape (everything else unchanged).
    codebooks: the tokenizer's codebook sizes; the generator predicts levels 1.. so its heads get codebooks[1:]."""
    m = OmegaConf.to_container(cfg.model, resolve=True)
    m.update(n_layer=n_layer, n_embd=n_embd, n_head=n_head)
    if codebooks is not None:
        m["vocab_size"] = [int(c) for c in list(codebooks)[1:]]
    return OmegaConf.create(m)
