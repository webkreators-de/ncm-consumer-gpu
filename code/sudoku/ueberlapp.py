"""Kreuztabelle je Raetsel: NCM geloest? gegen Regeln S0 geloest? Nur CPU.
Aufruf: python3 ueberlapp.py <satz.jsonl> <ncm_roh.jsonl>
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from blind_schranke import fortpflanzen

satz, roh = sys.argv[1], sys.argv[2]
rs = [json.loads(z) for z in open(satz) if z.strip()]
ns = [json.loads(z) for z in open(roh) if z.strip()]
assert len(rs) == len(ns)
tab = {(True, True): 0, (True, False): 0, (False, True): 0, (False, False): 0}
offen_nach_regeln = []
for r, n in zip(rs, ns):
    p = [int(c) for c in r["puzzle"]]
    nach = fortpflanzen(p)
    s0 = nach == [int(c) for c in r["solution"]]
    tab[(n["geloest"], s0)] += 1
    offen_nach_regeln.append(sum(1 for x in nach if x == 0))
print(json.dumps({"satz": os.path.basename(satz), "roh": os.path.basename(roh), "n": len(rs),
                  "NCM+Regeln": tab[(True, True)], "nur_NCM": tab[(True, False)],
                  "nur_Regeln": tab[(False, True)], "keiner": tab[(False, False)]}))
