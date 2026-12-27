#!/bin/bash
# S2 (NCM, offizielle Checkpoints) auf P, F und X + S0/S1 auf P. Bricht beim ersten Fehler ab.
#   nohup setsid bash s2_queue.sh > s2_queue.log 2>&1 < /dev/null &
set -u
cd "$(dirname "$0")"
mkdir -p done logs ergebnisse
echo $$ > s2_queue.pid
NCM=${NCM:-$PWD/..}
PY=$NCM/venv/bin/python
export NCM_ROOT=$NCM/ncm PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
status() { echo "$1 $(date '+%F %T')" > s2_status.txt; echo "$1 $(date '+%F %T')"; }
wait_gpu() { while [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -lt 3000 ]; do sleep 60; done; }
run() { tag=$1; lim=$2; shift 2; [ -f "done/$tag" ] && { echo "skip $tag"; return; }
  status "LAEUFT $tag"
  if ( ulimit -v $lim; "$@" ) > "logs/$tag.log" 2>&1; then touch "done/$tag"; echo "END $tag ok $(date '+%F %T')";
  else status "FEHLER $tag (logs/$tag.log)"; exit 1; fi; }

run p_konvert 4194304 python3 p_konvert.py $NCM/data/sudoku sets
md5sum sets/P_*.jsonl >> sets/MD5.txt
run cpu_p 4194304 python3 cpu_arme.py sets/P_leicht.jsonl sets/P_mittel.jsonl sets/P_schwer.jsonl
cp logs/cpu_p.log ergebnisse/cpu_p.jsonl
for st in easy:leicht medium:mittel hard:schwer; do
  en=${st%%:*}; de=${st##*:}
  extra=""; [ "$de" = schwer ] && extra="--satz sets/X_25.jsonl --satz sets/X_23.jsonl"
  wait_gpu
  run ncm_$de 62914560 $PY ncm_lauf.py --stufe $en --ck $NCM/artifacts/sudoku/$en \
      --satz $NCM/data/sudoku/$en/puzzles.pickle --satz sets/F_$de.jsonl $extra --aus ergebnisse/s2_ncm_$de.json
done
status "FERTIG s2_queue"
