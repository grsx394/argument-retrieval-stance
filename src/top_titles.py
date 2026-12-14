import json, sys
from collections import Counter

c = Counter(json.loads(l)["title"].strip().lower() for l in open(sys.argv[1], encoding="utf-8"))
for t, n in c.most_common(int(sys.argv[2])):
    print(n, t)