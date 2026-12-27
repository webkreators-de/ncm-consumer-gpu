"""B4 step 0: German children's stories -> cleaned stories -> own byte-level BPE (8192) -> token streams.

Output matches the NCM TinyStories data format: uint16 stream, stories separated by EOS (id 0), PAD = id 1.
  python b4_text.py <raw.txt> <out_dir>
Source file: one story per block "German:\n-----\n<story>\n<|endoftext|>".
"""
import sys, os, re, json, random, hashlib
import numpy as np
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders

RAW, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
EOS, PAD = "<|endoftext|>", "<|pad|>"

text = open(RAW, encoding="utf-8").read()
stories, seen, stat = [], set(), dict(blocks=0, short=0, duplicate=0, leak=0)
for b in text.split(EOS):
    stat["blocks"] += 1
    s = re.sub(r"^\s*German:\s*-{3,}\s*", "", b.strip()).strip()
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n\s*\n+", "\n", s)
    if len(s) < 200:
        stat["short"] += 1; continue
    if re.search(r"\b(?:verb|noun|adjective), (?:verb|noun|adjective)\b", s):   # leaked generation prompt
        stat["leak"] += 1; continue
    h = hashlib.md5(s.encode()).hexdigest()
    if h in seen:
        stat["duplicate"] += 1; continue
    seen.add(h); stories.append(s)
random.Random(1234).shuffle(stories)
n_val = max(1000, len(stories) // 50)
val, train = stories[:n_val], stories[n_val:]
stat.update(stories=len(stories), train=len(train), val=len(val), chars=sum(map(len, stories)))

tok = Tokenizer(models.BPE())
tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tok.decoder = decoders.ByteLevel()
tok.train_from_iterator(train, trainers.BpeTrainer(vocab_size=8192, special_tokens=[EOS, PAD],
                                                   initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
assert tok.token_to_id(EOS) == 0 and tok.token_to_id(PAD) == 1
tok.save(f"{OUT}/bpe_de_8192.json")


def stream(xs, name):
    ids = []
    for enc in tok.encode_batch(xs):
        ids.extend(enc.ids); ids.append(0)
    a = np.array(ids, dtype=np.uint16); a.tofile(f"{OUT}/{name}_bpe_8192.bin")
    return len(a)


stat.update(train_tokens=stream(train, "train"), val_tokens=stream(val, "valid"))
stat["tokens_per_char"] = round(stat["train_tokens"] / sum(map(len, train)), 4)
json.dump(stat, open(f"{OUT}/text_meta.json", "w"), indent=1)
print(stat)
