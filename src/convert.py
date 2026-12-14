import ijson, json, sys
from pathlib import Path

src, out = Path(sys.argv[1]), Path(sys.argv[2])
n = 0
with open(src, "rb") as f, open(out, "w", encoding="utf-8") as o:
    for a in ijson.items(f, "arguments.item"):
        prem = a.get("premises", [])
        rec = {
            "id": a.get("id"),
            "title": a.get("context", {}).get("discussionTitle", ""),
            "text": " ".join(p.get("text", "") for p in prem),
            "stance": prem[0].get("stance") if prem else None,
            "url": a.get("context", {}).get("sourceUrl", ""),
        }
        o.write(json.dumps(rec) + "\n")
        n += 1
print("arguments written:", n)