"""Shared code for A3 (facts -> German sentence with placeholders, WebNLG-de 'enriched' v1.5).
Data, compact vocabulary, NCM tokenizer/generator configs, metrics (placeholder faithfulness, BLEU, chrF, stutter).
"""
import os, sys, re, pickle, resource
GB = int(os.environ.get("MEM_LIMIT_GB", "60"))
resource.setrlimit(resource.RLIMIT_AS, (GB << 30, GB << 30))
NCM_REPO = os.environ.get("NCM_REPO", "ncm")
sys.path.insert(0, NCM_REPO)
import numpy as np
import torch
from omegaconf import OmegaConf
from models.vqvae import VQVAE
from models.next_concept import NextConceptTransformer

TAG = re.compile(r"\b(?:AGENT|PATIENT|BRIDGE)-\d+\b")
LEVELS = [1, 4, 8, 14, 20, 26, 32, 40, 48, 56, 64]     # canvas 64 tokens, 11 levels
CB = [1024] * (len(LEVELS) - 1) + [2048]
L, P, D = 64, 96, 384                                  # canvas, prefix (facts) length, width
PAD, EOS, UNK = 0, 1, 2
dev = "cuda"


class Data:
    def __init__(self, path):
        d = pickle.load(open(path, "rb"))
        self.d = d
        self.vocab_qwen = d["vocab_qwen"]
        self.q2k = {q: i for i, q in enumerate(self.vocab_qwen) if isinstance(q, int)}
        self.V = len(self.vocab_qwen)
        self.train = [(self.k(p), self.k(z), e) for p, z, e in d["train"]]
        self.dev = d["dev"]
        for e in self.dev:
            e["vk"] = self.k(e["vorspann_ids"])
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")

    def k(self, ids):
        return [self.q2k.get(t, UNK) for t in ids]

    def text(self, kids):
        out = []
        for t in kids:
            if t == EOS:
                break
            if t in (PAD, UNK):
                continue
            out.append(self.vocab_qwen[t])
        return " ".join(self.tok.decode(out, skip_special_tokens=True).split())

    @staticmethod
    def target_tensor(zs):
        x = torch.full((len(zs), L), PAD, dtype=torch.long)
        for i, z in enumerate(zs):
            z = z[:L - 1] + [EOS]
            x[i, :len(z)] = torch.tensor(z)
        return x

    @staticmethod
    def prefix_tensor(ps):
        x = torch.full((len(ps), P), PAD, dtype=torch.long)
        for i, p in enumerate(ps):
            p = p[:P]
            x[i, :len(p)] = torch.tensor(p)
        return x


def tok_config(V):
    vq = dict(clss="multiscale_residual_vector_quantizer", decay=0.99, epsilon=1e-5, commitment_cost=0.25,
              learned_l1_sampling=True, learned_l1_cascade=True, learned_l1_cascade_base=4,
              learned_l1_cascade_norm=True, learned_l1_cascade_norm_final=True, learned_all_sampling=False,
              quant_resi=dict(enabled=True, ratio=0.5, share_mode=0, learnable_ratio=False),
              aux=dict(fine_drop=dict(prob=0.5, min_keep=1)),
              levels=dict(use_manual_levels=True, manual_levels=LEVELS))
    return OmegaConf.create(dict(n_layers=6, embed_dim=D, in_vocab_size=V, context_length=L, compression_factor=1,
                                 dropout=0.1, pre_quant_groupnorm=8, use_qk_norm=True, pre_quant_dropout=0.25,
                                 enc_positional=True, vqvae_vocab_size=CB, vector_quantizer_config=vq))


@torch.no_grad()
def kmeans_init(vqm, targets, n=4000, iters=20):
    """Residual k-means per level as codebook initialisation (upstream helper kmeans_init_level)."""
    vqm.eval()
    z = vqm._encode_pre_quant(targets[:n].to(dev)).float()
    rest = z.clone(); vq = vqm.vq
    for i, lv in enumerate(LEVELS):
        x = vq._down_for_quant(rest, i, lv) if i != len(LEVELS) - 1 else rest
        flat = x.reshape(-1, D)
        vq.kmeans_init_level(i, flat, n_iters=iters)
        idx = torch.cat([vq._distances(fb, vq.embeddings[i].weight).argmin(1) for fb in flat.split(16384)]).view(x.shape[0], lv)
        q = vq.embeddings[i](idx)
        q = vq._up_to_full(q, i, L) if i != len(LEVELS) - 1 else q
        q = vq._apply_quant_resi(q, i)
        rest = rest - q
    return float(rest.norm(dim=-1).mean() / z.norm(dim=-1).mean())


@torch.no_grad()
def reconstruction_acc(vqm, targets):
    vqm.eval(); r, n = 0.0, 0
    for i in range(0, len(targets), 128):
        x = targets[i:i + 128].to(dev)
        zh = vqm.vq.idx_to_z_q(vqm.encode(x))
        r += float((vqm.decoder(zh).argmax(-1) == x).float().sum()); n += x.numel()
    return r / n


def gen_config(n_layer=6, n_embd=384, n_head=6):
    return OmegaConf.create(dict(n_layer=n_layer, n_head=n_head, bias=True, dropout=0.1, n_embd=n_embd,
                                 context_length=P + L, prefix_len=P, raw_token_prefix=True, prefix_pad_token_id=PAD,
                                 vocab_size=CB[1:], predict_level0=True, attn_pattern="block_diagonal",
                                 use_positional_encoding=True, use_level_encoding=True, use_rope=True,
                                 rope_base=100000, use_qk_norm=True, ctx_encoder=dict(enabled=False),
                                 use_flex_attention=False, untied_head_bias=False))


WORD = re.compile(r"\w+", re.UNICODE)


def stutter(h):
    """Share of adjacent identical words + share of words containing a repeated 3+ char chunk ('akademademisch')."""
    w = [x.lower() for x in WORD.findall(h)]
    rep = sum(a == b for a, b in zip(w, w[1:])) / max(1, len(w) - 1)
    inner = sum(bool(re.search(r"(\w{3,})\1", x)) for x in w) / max(1, len(w))
    return rep, inner


def metrics(data, hyps):
    import sacrebleu
    refs = [e["refs"] for e in data.dev[:len(hyps)]]
    m = max(len(r) for r in refs)
    streams = [[r[j] if j < len(r) else r[0] for r in refs] for j in range(m)]
    faithful = [sorted(set(TAG.findall(h))) == e["tags"] for h, e in zip(hyps, data.dev)]
    by_size = {}
    for f, e in zip(faithful, data.dev):
        by_size.setdefault(len(e["tripel"]), []).append(f)
    st = [stutter(h) for h in hyps]
    return dict(bleu=round(sacrebleu.corpus_bleu(hyps, streams).score, 2),
                chrf=round(sacrebleu.corpus_chrf(hyps, streams).score, 2),
                faithful=round(float(np.mean(faithful)), 4),
                faithful_by_triples={k: round(float(np.mean(v)), 3) for k, v in sorted(by_size.items())},
                missing=round(float(np.mean([len(set(e["tags"]) - set(TAG.findall(h))) > 0 for h, e in zip(hyps, data.dev)])), 4),
                invented=round(float(np.mean([len(set(TAG.findall(h)) - set(e["tags"])) > 0 for h, e in zip(hyps, data.dev)])), 4),
                word_repeat_rate=round(float(np.mean([s[0] for s in st])), 4),
                inner_repeat_rate=round(float(np.mean([s[1] for s in st])), 4),
                n=len(hyps))
