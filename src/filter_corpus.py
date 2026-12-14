import json, sys, re
from pathlib import Path

src, out, min_words = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])

total = short = dup = kept = 0
seen = set()
with open(src, encoding="utf-8") as f, open(out, "w", encoding="utf-8") as o:
    for line in f:
        total += 1
        rec = json.loads(line)
        if len(rec["text"].split()) < min_words:
            short += 1
            continue
        key = re.sub(r"\s+", " ", rec["text"].lower()).strip()
        if key in seen:
            dup += 1
            continue
        seen.add(key)
        o.write(line)
        kept += 1

stats = {"min_words": min_words, "total": total, "removed_short": short,
         "removed_duplicate": dup, "kept": kept}
print(stats)
Path("results").mkdir(exist_ok=True)
Path("results/corpus_filter.json").write_text(json.dumps(stats, indent=2))