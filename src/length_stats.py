import json, sys
import numpy as np

lens = [len(json.loads(l)["text"].split()) for l in open(sys.argv[1], encoding="utf-8")]
lens = np.array(lens)
for p in [5, 10, 25, 50, 75, 90]:
    print(f"{p}th percentile: {np.percentile(lens, p):.0f} words")
for k in [5, 10, 15, 20, 30, 50]:
    print(f"shorter than {k} words: {(lens < k).mean():.1%}")