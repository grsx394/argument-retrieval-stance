def rerank_order(g, lam):
    """g: one question's rows in BM25 order with columns bm25n, nli_stance.
    Greedy: each step picks max(bm25n + bonus), where bonus = lam if the
    result's stance is strictly underrepresented among those already picked."""
    remaining = list(g.index)
    cnt = {"pro": 0, "con": 0}
    picked = []
    while remaining:
        def val(i):
            s, b = g.at[i, "nli_stance"], g.at[i, "bm25n"]
            other = "con" if s == "pro" else "pro"
            bonus = lam if s in cnt and cnt[s] < cnt[other] else 0.0
            return b + bonus
        best = max(remaining, key=val)   # ties keep the BM25 order
        picked.append(best)
        remaining.remove(best)
        s = g.at[best, "nli_stance"]
        if s in cnt:
            cnt[s] += 1
    return picked