#!/bin/bash
# S1 Stufe 1, Teil ohne Download: S0/S1 (CPU) auf F+X, S4 und S3 (qwen3:8b via Ollama).
# Bricht beim ersten Fehler ab (schreibt FEHLER in s1_status.txt). Start:
#   nohup setsid bash s1_queue.sh > s1_queue.log 2>&1 < /dev/null &
set -u
cd "$(dirname "$0")"
mkdir -p done logs ergebnisse
echo $$ > s1_queue.pid
EP=${OLLAMA_ENDPOINT:-http://127.0.0.1:11434}
status() { echo "$1 $(date '+%F %T')" > s1_status.txt; echo "$1 $(date '+%F %T')"; }
wait_gpu() { while [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -lt 8000 ]; do sleep 60; done; }
run() { tag=$1; shift; [ -f "done/$tag" ] && { echo "skip $tag"; return; }
  status "LAEUFT $tag"
  if ( ulimit -v 8388608; "$@" ) > "logs/$tag.log" 2>&1; then touch "done/$tag"; echo "END $tag ok $(date '+%F %T')";
  else status "FEHLER $tag (logs/$tag.log)"; exit 1; fi; }

# Endpunkt-Probe gegen Wortsalat: muss 42 und Paris enthalten
probe=$(curl -s -m 300 $EP/api/chat -d '{"model":"qwen3:8b","stream":false,"think":false,"options":{"temperature":0,"seed":1},"messages":[{"role":"user","content":"What is 17+25? Then name the capital of France. Answer briefly."}]}')
echo "$probe" | grep -q "42" && echo "$probe" | grep -q "Paris" || { status "FEHLER Endpunkt-Probe: $probe"; exit 1; }
echo "Probe ok"

SAETZE_FX=$(ls sets/F_*.jsonl sets/X_*.jsonl 2>/dev/null | tr '\n' ' ')
run cpu_fx python3 cpu_arme.py $SAETZE_FX
cp logs/cpu_fx.log ergebnisse/cpu_fx.jsonl

wait_gpu
for s in leicht mittel schwer; do
  run s4_$s python3 qwen_arm.py --endpunkt $EP --satz sets/F_$s.jsonl --n 100 --arm s4 --denken 0 --num_predict 8192 --aus ergebnisse/s4_F_$s.jsonl
done
for s in leicht mittel schwer; do
  run s3_$s python3 qwen_arm.py --endpunkt $EP --satz sets/F_$s.jsonl --n 100 --arm s3 --denken 0 --num_predict 8192 --aus ergebnisse/s3_F_$s.jsonl
done
run s3_denken_schwer python3 qwen_arm.py --endpunkt $EP --satz sets/F_schwer.jsonl --n 100 --arm s3 --denken 1 --num_predict 12000 --aus ergebnisse/s3d_F_schwer.jsonl
status "FERTIG s1_queue"
