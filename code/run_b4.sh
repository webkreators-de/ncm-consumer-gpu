#!/bin/bash
# B4: German free text (children's stories, 19M BPE tokens). k-means NCM tokenizer + NCM vs AR, as in A2 but
# data-limited: overlapping training windows (stride 16), 120 min per run. Starts after run_b.sh has finished.
# Usage: nohup setsid bash run_b4.sh > run_b4.log 2>&1 < /dev/null &
set -u
cd "$(dirname "$0")"
while pgrep -fx "bash run_b.sh" > /dev/null; do sleep 120; done
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True MEM_LIMIT_GB=60 NCM_REPO=${NCM_REPO:-ncm}
export TS_DATA=$PWD/work/b4/data WORK=$PWD/work/b4/work
export PRE_TOK=$PWD/work/b4/data/bpe_de_8192.json
export JUDGE=Qwen/Qwen2.5-1.5B JUDGE_CACHE=${JUDGE_CACHE:-}
PY=${PY:-python}
mkdir -p done logs ergebnisse "$WORK"
wait_gpu() { while [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -lt 8000 ]; do sleep 60; done; }
run() { tag=$1; shift; [ -f "done/$tag" ] && { echo "skip $tag"; return; }
  wait_gpu; echo "START $tag $(date '+%F %T') free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader)"
  if "$@" > "logs/$tag.log" 2>&1; then touch "done/$tag"; echo "END   $tag ok $(date '+%F %T')"; else echo "END   $tag FAILED $(date '+%F %T')"; fi; }

KM=$(grep -o "B1 choice: .*" run_b.log | tail -1 | cut -d" " -f3); KM=${KM:-km_d384}; echo "variant: $KM"
run b4_windows env NO_ENCODE=1 TRAIN_STRIDE=16 $PY a2_prepare.py 1000000 3000
run b4_recon   env SKIP_OFFICIAL=1 B1_VARIANTS=$KM $PY b1_recon.py ergebnisse/b4_recon.json 3000 0,1,2
[ -f done/b4_recon ] || { echo "B4 recon failed, stop"; exit 1; }
export KM_TOK=$PWD/work/b4/kmtok/$KM
run b4_encode  env PRE_DRAWN=1 $PY a2_prepare.py 1000000 3000
for lr in 1e-3 3e-3; do run b4_lr_ar_$lr  env MICRO=64 $PY a2_train.py ar  $lr 15 0 lr_ar_$lr 15; done
for lr in 3e-3 1e-2; do run b4_lr_ncm_$lr env MICRO=32 $PY a2_train.py ncm $lr 15 0 lr_ncm_$lr 15; done
best() { $PY -c "
import json, sys
r = {lr: json.load(open(f'$WORK/runs/lr_{sys.argv[1]}_{lr}/log.json'))['checkpoints'][-1]['val_loss'] for lr in sys.argv[2:]}
print(min(r, key=r.get))" "$@"; }
LR_AR=$(best ar 1e-3 3e-3); LR_NCM=$(best ncm 3e-3 1e-2); echo "best lr: ar=$LR_AR ncm=$LR_NCM"
for s in 1 2; do
  run b4_ar_s$s  env MICRO=64 $PY a2_train.py ar  $LR_AR  120 $s ar_s$s  15,30,60,120
  run b4_ncm_s$s env MICRO=32 $PY a2_train.py ncm $LR_NCM 120 $s ncm_s$s 15,30,60,120
done
run b4_score       $PY a2_score.py ergebnisse/b4_scores.json ar_s1 ncm_s1 ar_s2 ncm_s2
run b4_score_cut48 env CUT_TOKENS=48 $PY a2_score.py ergebnisse/b4_scores_cut48.json ar_s1 ncm_s1 ar_s2 ncm_s2
echo "B4 QUEUE DONE $(date '+%F %T')"
