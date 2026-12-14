import math

def dcg(gains):
    return sum(g / math.log2(i + 2) for i, g in enumerate(gains))

def ndcg_at_k(gains, all_gains, k=10):
    """gains: relevance in ranked order. all_gains: every graded
    relevance for the question (used for the ideal ordering)."""
    ideal = sorted(all_gains, reverse=True)[:k]
    best = dcg(ideal)
    return dcg(gains[:k]) / best if best > 0 else 0.0

def stance_balance_at_k(rels, stances, k=10):
    pro = sum(1 for r, s in zip(rels[:k], stances[:k]) if r >= 1 and s == "pro")
    con = sum(1 for r, s in zip(rels[:k], stances[:k]) if r >= 1 and s == "con")
    return 0.0 if pro + con == 0 else 2 * min(pro, con) / (pro + con)

def both_sides_at_k(rels, stances, k=10):
    pro = any(r >= 1 and s == "pro" for r, s in zip(rels[:k], stances[:k]))
    con = any(r >= 1 and s == "con" for r, s in zip(rels[:k], stances[:k]))
    return 1.0 if pro and con else 0.0