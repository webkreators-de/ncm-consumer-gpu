"""A3: facts -> German sentence. Same-size NCM vs AR, fixed wall-clock budget, several seeds.

  tok  <minutes> <seed>                      train the NCM tokenizer (k-means init + gradient training)
  gen  <minutes> <seed> <ck,ck,...>          NCM generator on the frozen tokenizer (codes pre-computed once)
  ar   <minutes> <seed> <ck,ck,...>          GPT-2 of the same body shape (6 x 384)
  tokkm 0 <seed>                             training-free tokenizer (k-means only) -> tok_km_s<seed>.pt
  (gen reads the tokenizer file from A3_TOK, default tok_s0.pt; A3_TAG is appended to the run name)

Changes vs. our first run (Nov 2026, 'round 2'):
  * NCM target codes are pre-computed once (before: re-encoded every step -> ~4x fewer NCM steps per minute).
  * Code corruption as in the released LM1B config: per-sample rate ~ U(0,1), level 0 never corrupted.
  * Hypotheses saved at every checkpoint; budget measured in pure training seconds (evaluation excluded).
Learning rate 3e-4 for both arms (not tuned on the dev set, so dev stays a clean test set).
"""
import os, sys, json, time, random
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from webnlg_common import *
import torch.nn.functional as F

mode, minutes, seed = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
cks = [float(c) for c in sys.argv[4].split(",")] if len(sys.argv) > 4 else [minutes]
WD = os.environ.get("A3_WORK", os.path.dirname(os.path.abspath(__file__)))
torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
data = Data(os.environ.get("A3_DATA", f"{WD}/data.pkl"))
TARGETS = Data.target_tensor([z for _, z, _ in data.train])
PREFIX = Data.prefix_tensor([p for p, _, _ in data.train])
DEV_PREFIX = Data.prefix_tensor([e["vk"] for e in data.dev])
DEV_TARGET = Data.target_tensor([data.k(data.tok(e["refs"][0])["input_ids"]) for e in data.dev])
N = len(TARGETS)
name = f"{mode}{os.environ.get('A3_TAG', '')}_s{seed}"   # A3_TAG e.g. "_km" for runs on the k-means tokenizer
LOG = dict(mode=mode, seed=seed, minutes=minutes, checkpoints=[])


def save(obj):
    torch.save(obj, f"{WD}/{name}.pt")
    json.dump(LOG, open(f"{WD}/{name}.json", "w"), indent=1, ensure_ascii=False)


if mode == "tok":
    t0 = time.time()
    vqm = VQVAE(**tok_config(data.V)).to(dev)
    LOG["residual_after_kmeans"] = kmeans_init(vqm, TARGETS)
    opt = torch.optim.AdamW([p for p in vqm.parameters() if p.requires_grad], lr=5e-4, weight_decay=0.0)
    step = 0
    while time.time() - t0 < minutes * 60:
        vqm.train()
        x = TARGETS[torch.randint(0, N, (128,))].to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, vq_loss, *_ = vqm(x)
        loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), x.reshape(-1)) + vq_loss
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); step += 1
    LOG.update(steps=step, recon_dev=reconstruction_acc(vqm, DEV_TARGET), recon_train=reconstruction_acc(vqm, TARGETS[:3000]))
    print(LOG, flush=True)
    save(dict(model=vqm.state_dict()))
    sys.exit(0)


def run_budget(train_step, generate):
    train_s, step, ci = 0.0, 0, 0
    while ci < len(cks):
        t = time.perf_counter(); train_step(); torch.cuda.synchronize(); train_s += time.perf_counter() - t; step += 1
        if train_s >= cks[ci] * 60:
            a = time.perf_counter()
            hyps = generate([e["vk"] for e in data.dev])
            m = metrics(data, hyps)
            m.update(minute=cks[ci], step=step, eval_seconds=round(time.perf_counter() - a, 1))
            LOG["checkpoints"].append(m); print(m, flush=True)
            json.dump(hyps, open(f"{WD}/hyps_{name}_{int(cks[ci])}.json", "w"), ensure_ascii=False)
            ci += 1
    LOG["steps"], LOG["train_seconds"] = step, round(train_s, 1)


if mode == "tokkm":   # training-free tokenizer: residual k-means only, zero gradient steps (kmeans_tok.py)
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from kmeans_tok import build, check_decoder
    vqm, cfg, info = build(TARGETS.numpy(), data.V, LEVELS, CB, D=D, n_fit=4000, iters=20, seed=seed)
    info.update(decoder_check=check_decoder(vqm, TARGETS.numpy()), recon_dev=reconstruction_acc(vqm, DEV_TARGET),
                recon_train=reconstruction_acc(vqm, TARGETS[:3000]))
    LOG.update(info); print(LOG, flush=True)
    torch.save({"model": vqm.state_dict(), "config": cfg, "info": info}, f"{WD}/tok_km_s{seed}.pt")
    json.dump(LOG, open(f"{WD}/{name}.json", "w"), indent=1)
    sys.exit(0)


if mode == "gen":
    ck = torch.load(f"{WD}/{os.environ.get('A3_TOK', 'tok_s0.pt')}", map_location=dev, weights_only=False)
    vqm = VQVAE(**(OmegaConf.create(ck["config"]) if "config" in ck else tok_config(data.V))).to(dev)
    vqm.load_state_dict(ck["model"]); vqm.eval()
    for p in vqm.parameters():
        p.requires_grad_(False)
    vq = vqm.vq
    t = time.time()
    with torch.no_grad():
        ALL_IDX = torch.cat([vqm.encode(TARGETS[i:i + 512].to(dev)) for i in range(0, N, 512)])   # pre-computed once
    LOG["precompute_seconds"] = round(time.time() - t, 1)
    net = NextConceptTransformer(vqvae_local=vqm, config=gen_config()).to(dev)
    params = [p for p in net.parameters() if p.requires_grad]
    LOG["params_M"] = sum(p.numel() for p in params) / 1e6
    opt = torch.optim.AdamW(params, lr=3e-4, weight_decay=0.01)
    starts = np.cumsum([0] + LEVELS)

    def train_step():
        net.train()
        b = torch.randint(0, N, (64,))
        idx, pre = ALL_IDX[b.to(dev)], PREFIX[b].to(dev)
        with torch.no_grad():
            idc = idx.clone(); rate = torch.rand(64, 1, device=dev)
            for k in range(1, len(LEVELS) - 1):
                s, e = starts[k], starts[k + 1]
                m = torch.rand(64, e - s, device=dev) < rate
                idc[:, s:e] = torch.where(m, torch.randint(0, CB[k], (64, e - s), device=dev), idc[:, s:e])
            xin = torch.cat([vqm.encoder.wte(pre), vq.idx_to_ncm_input(idc)], 1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = net(xin, prefix_pad_mask=(pre == PAD))
        loss = F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), idx.reshape(-1))
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()

    @torch.no_grad()
    def generate(prefixes, B=64):
        net.eval(); out = []
        pt = Data.prefix_tensor(prefixes)
        for i in range(0, len(pt), B):
            g = net.generate(None, pt[i:i + B].to(dev), temperature=0)
            out += vqm.decoder(vq.idx_to_z_q(g)).argmax(-1).tolist()
        return [data.text(r) for r in out]

    run_budget(train_step, generate)
    save(dict(model=net.state_dict()))

elif mode == "ar":
    from transformers import GPT2Config, GPT2LMHeadModel
    SEP = data.V
    cfg = GPT2Config(vocab_size=data.V + 1, n_positions=P + L + 2, n_embd=384, n_layer=6, n_head=6,
                     bos_token_id=SEP, eos_token_id=EOS, pad_token_id=PAD)
    net = GPT2LMHeadModel(cfg).to(dev)
    LOG["params_M"] = sum(p.numel() for p in net.parameters()) / 1e6
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=0.01)
    SEQ = [(p[:P], z[:L - 1] + [EOS]) for p, z, _ in data.train]

    def train_step():
        net.train()
        ix = np.random.randint(0, len(SEQ), 64)
        seqs = [SEQ[i][0] + [SEP] + SEQ[i][1] for i in ix]
        T = max(len(s) for s in seqs)
        x = torch.full((64, T), PAD, dtype=torch.long); y = torch.full_like(x, -100); am = torch.zeros_like(x)
        for j, i in enumerate(ix):
            s = seqs[j]; x[j, :len(s)] = torch.tensor(s); am[j, :len(s)] = 1
            a = len(SEQ[i][0]) + 1
            y[j, a:len(s)] = torch.tensor(s[a:])
        x, y, am = x.to(dev), y.to(dev), am.to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = net(input_ids=x, attention_mask=am)
        loss = F.cross_entropy(out.logits.float()[:, :-1].reshape(-1, out.logits.shape[-1]), y[:, 1:].reshape(-1), ignore_index=-100)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()

    @torch.no_grad()
    def generate(prefixes, B=64):
        net.eval(); out = []
        for i in range(0, len(prefixes), B):
            grp = [v[:P] + [SEP] for v in prefixes[i:i + B]]
            T = max(len(g) for g in grp)
            x = torch.full((len(grp), T), PAD, dtype=torch.long); am = torch.zeros_like(x)
            for j, g in enumerate(grp):                       # left padding
                x[j, T - len(g):] = torch.tensor(g); am[j, T - len(g):] = 1
            g = net.generate(x.to(dev), attention_mask=am.to(dev), max_new_tokens=L, do_sample=False,
                             eos_token_id=EOS, pad_token_id=PAD)
            out += g[:, T:].tolist()
        return [data.text(r) for r in out]

    run_budget(train_step, generate)
    save(dict(model=net.state_dict(), cfg=cfg.to_dict()))
print("DONE", name)
