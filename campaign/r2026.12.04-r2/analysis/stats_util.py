import itertools, numpy as np
def exact_wilcoxon_p(d):
    """Exact two-sided signed-rank p via full enumeration of sign flips; zeros dropped (Wilcoxon)."""
    d = np.asarray([x for x in d if abs(x) > 1e-12], float)
    n = len(d)
    if n == 0: return 1.0
    a = np.abs(d); order = a.argsort(); ranks = np.empty(n)
    # average ranks for ties
    sa = a[order]; i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(sa[j+1] - sa[i]) < 1e-12: j += 1
        ranks[order[i:j+1]] = (i + j) / 2 + 1; i = j + 1
    wplus = ranks[d > 0].sum(); tot = ranks.sum(); mu = tot / 2
    cnt = 0; ext = 0
    for signs in itertools.product((0, 1), repeat=n):
        w = sum(r for r, s in zip(ranks, signs) if s)
        cnt += 1; ext += abs(w - mu) >= abs(wplus - mu) - 1e-9
    return ext / cnt
def holm(ps):
    m = len(ps); idx = sorted(range(m), key=lambda i: ps[i]); adj = [0]*m; run = 0
    for k, i in enumerate(idx):
        run = max(run, min(1, (m - k) * ps[i])); adj[i] = run
    return adj
def boot_ci(d, B=10000, seed=0):
    rng = np.random.default_rng(seed); d = np.asarray(d, float)
    m = rng.choice(d, size=(B, len(d)), replace=True).mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))
