#!/bin/bash
# Reproduce A1-A3 on one GPU (we used an RTX 3060 12 GB; ~3 days in total). Jobs run strictly one after another.
# Expects: NCM_REPO (HazyResearch/ncm checkout), NCM_CKPT (official TinyStories checkpoint dir),
#          TS_DATA (TinyStories BPE-8192 .bin files from the NCM data scripts), WEBNLG_DE (webnlg/data/v1.5/de).
# Usage:   nohup bash run_all.sh > run_all.log 2>&1 &
set -u
cd "$(dirname "$0")"
export WORK=${WORK:-$PWD/work/a2} A3_WORK=${A3_WORK:-$PWD/work/a3}
export MEM_LIMIT_GB=${MEM_LIMIT_GB:-60} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
PY=${PY:-python}
NCM_MICRO=${NCM_MICRO:-32}        # NCM micro-batch (gradient accumulation to batch 64); 64 OOMs under foreign load
mkdir -p done logs results "$WORK" "$A3_WORK"

wait_gpu() { while [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -lt 6000 ]; do sleep 60; done; }
run() {   # run <tag> <cmd...>; skipped if done/<tag> exists
  tag=$1; shift
  [ -f "done/$tag" ] && { echo "skip $tag"; return; }
  wait_gpu; echo "START $tag $(date '+%F %T')"
  if "$@" > "logs/$tag.log" 2>&1; then touch "done/$tag"; echo "END   $tag ok"; else echo "END   $tag FAILED"; fi
}
best() {  # best <arm> <lr...>: lowest final validation loss of the 15-min pre-runs
  arm=$1; shift
  $PY -c "import json,sys; r={lr: json.load(open(f'$WORK/runs/lr_${arm}_{lr}/log.json'))['checkpoints'][-1]['val_loss'] for lr in sys.argv[1:]}; print(min(r, key=r.get))" "$@"
}

# ---- A1: speed ----
run a1  $PY a1_speed.py      "$NCM_REPO" "$NCM_CKPT" results/a1.json
run a1b $PY a1b_overhead.py  "$NCM_REPO" "$NCM_CKPT" results/a1b.json
run a1c $PY a1c_ncm_graph.py "$NCM_REPO" "$NCM_CKPT" results/a1c.json

# ---- A2: quality at equal wall-clock (TinyStories) ----
run a2_prepare $PY a2_prepare.py 3000000 20000
AR_LRS="3e-4 1e-3 3e-3"; NCM_LRS="3e-4 1e-3 3e-3 1e-2"
for lr in $AR_LRS;  do run a2_lr_ar_$lr  env MICRO=64 $PY a2_train.py ar  $lr 15 0 lr_ar_$lr 15; done
for lr in $NCM_LRS; do run a2_lr_ncm_$lr env MICRO=$NCM_MICRO $PY a2_train.py ncm $lr 15 0 lr_ncm_$lr 15; done
LR_AR=$(best ar $AR_LRS); LR_NCM=$(best ncm $NCM_LRS); echo "best lr: ar=$LR_AR ncm=$LR_NCM"
for s in 1 2; do   # arms interleaved so that foreign load hits both
  run a2_ar_s$s  env MICRO=64 $PY a2_train.py ar  $LR_AR  240 $s ar_s$s  15,30,60,120,240
  run a2_ncm_s$s env MICRO=$NCM_MICRO $PY a2_train.py ncm $LR_NCM 240 $s ncm_s$s 15,30,60,120,240
done
run a2_score       $PY a2_score.py results/a2_scores.json       ar_s1 ncm_s1 ar_s2 ncm_s2
run a2_score_cut48 env CUT_TOKENS=48 $PY a2_score.py results/a2_scores_cut48.json ar_s1 ncm_s1 ar_s2 ncm_s2

# ---- A3: facts -> German sentence (WebNLG-de, placeholders) ----
run a3_prepare $PY a3/a3_prepare.py "$WEBNLG_DE" "$A3_WORK/data.pkl"
run a3_tok     $PY a3/a3_train.py tok 15 0          # NCM tokenizer: residual k-means init + 15 min training
for s in 1 2 3; do
  run a3_ar_s$s  $PY a3/a3_train.py ar  120 $s 5,15,30,60,120
  run a3_gen_s$s $PY a3/a3_train.py gen 120 $s 5,15,30,60,120
done
run a3_blind $PY a3/a3_blind.py "$A3_WORK/data.pkl" "$A3_WORK" "$A3_WORK/blind"   # then rate blind_sheet.md by hand
echo "ALL DONE $(date '+%F %T')"
