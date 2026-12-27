#!/bin/bash
# B: training-free (k-means) NCM tokenizer. B1 reconstruction -> B2 TinyStories generator -> B3 WebNLG-de generator.
# Strictly sequential; waits for >= 6 GB free GPU memory (other users have priority).
# Usage: nohup setsid bash run_b.sh > run_b.log 2>&1 < /dev/null &
set -u
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True MEM_LIMIT_GB=60 NCM_REPO=${NCM_REPO:-ncm}
PY=${PY:-python}
mkdir -p done logs ergebnisse
export A3_WORK=${A3_WORK:-$PWD/work/a3}   # same as run_all.sh (data.pkl from a3_prepare.py)
wait_gpu() { while [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -lt 8000 ]; do sleep 60; done; }
run() { tag=$1; shift; [ -f "done/$tag" ] && { echo "skip $tag"; return; }
  wait_gpu; echo "START $tag $(date '+%F %T') free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader)"
  if "$@" > "logs/$tag.log" 2>&1; then touch "done/$tag"; echo "END   $tag ok $(date '+%F %T')"; else echo "END   $tag FAILED $(date '+%F %T')"; fi; }

# ---- B1: reconstruction, 3 variants x 3 seeds + official ----
run b1 env WORK=$PWD/work/a2 $PY b1_recon.py ergebnisse/b1_recon.json 20000 0,1,2
[ -f done/b1 ] || { echo "B1 failed, stop"; exit 1; }
# choose: highest mean full-pyramid accuracy; km_d384 is kept unless another variant beats it by > 0.3 points
KM=$($PY -c "
import json, numpy as np
r = json.load(open('ergebnisse/b1_recon.json'))['variants']
m = {k: float(np.mean([x['acc'][-1] for x in v])) for k, v in r.items() if k != 'official'}
b = max(m, key=m.get)
print(b if m[b] - m['km_d384'] > 0.003 else 'km_d384')")
echo "B1 choice: $KM"
export KM_TOK=$PWD/work/kmtok/$KM

# ---- B3: WebNLG-de, NCM generator on the k-means tokenizer (same setup as A3) ----
run b3_tokkm $PY a3/a3_train.py tokkm 0 0
for s in 1 2 3; do
  run b3_gen_km_s$s env A3_TOK=tok_km_s0.pt A3_TAG=_km $PY a3/a3_train.py gen 120 $s 5,15,30,60,120
done

# ---- B2: TinyStories, same windows re-encoded with the k-means tokenizer, NCM generator as in A2 ----
export WORK=$PWD/work/b2
run b2_prepare $PY a2_prepare.py 3000000 20000
for lr in 3e-3 1e-2; do run b2_lr_$lr env MICRO=32 $PY a2_train.py ncm $lr 15 0 lr_kmncm_$lr 15; done
[ -f done/b2_lr_1e-2 ] && [ -f done/b2_lr_3e-3 ] || { echo "B2 lr pre-run failed, stop"; exit 1; }
LR=$($PY -c "
import json
r={lr: json.load(open(f'$WORK/runs/lr_kmncm_{lr}/log.json'))['checkpoints'][-1]['val_loss'] for lr in ('3e-3','1e-2')}
print(min(r, key=r.get))"); echo "B2 lr: $LR"
for s in 1 2; do run b2_kmncm_s$s env MICRO=32 $PY a2_train.py ncm $LR 240 $s kmncm_s$s 15,30,60,120,240; done
run b2_score       $PY a2_score.py ergebnisse/b2_scores.json kmncm_s1 kmncm_s2
run b2_score_cut48 env CUT_TOKENS=48 $PY a2_score.py ergebnisse/b2_scores_cut48.json kmncm_s1 kmncm_s2
echo "B QUEUE DONE $(date '+%F %T')"
