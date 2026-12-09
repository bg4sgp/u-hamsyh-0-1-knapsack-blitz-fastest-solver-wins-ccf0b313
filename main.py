"""Exact 0/1 knapsack solver (Python 3.13, standard library only).

Reads one test batch from /input/<id>.in and writes the answers to
/output/<id>.out.  For every case the solver picks, case by case, the
cheapest exact method among the four bounds the task guarantees:

  * every usable item fits            -> sum of values
  * n * W small                        -> DP over capacities (vectorised)
  * n * total value small              -> DP over values (vectorised)
  * n <= 30                            -> meet in the middle

Items heavier than the capacity never help and items of value 0 never
help, so both are dropped before any method runs; same-weight items
are then capped to the number that could ever fit together.
"""

import os
from bisect import bisect_right

INF = 10 ** 18  # above any possible total weight (<= 20000 * 10**12)


def cap_by_weight(items, W):
    """Keep, per weight, only the most valuable items that could ever
    be taken together.

    In any feasible set at most W // w items of weight w fit, and
    among same-weight items the highest-value ones are always at
    least as good as any others, so keeping the top W // w values
    per weight is exact.  This shrinks the big cases (thousands of
    items sharing a few small weights) to a handful before any DP.
    """
    items.sort(key=lambda p: p[0])
    kept = []
    i = 0
    n = len(items)
    while i < n:
        w = items[i][0]
        j = i
        while j < n and items[j][0] == w:
            j += 1
        group = items[i:j]
        k = W // w
        if len(group) > k:
            group = sorted(group, key=lambda p: -p[1])[:k]
        kept.extend(group)
        i = j
    return kept


def dp_capacity(items, W):
    """Max value with capacity W; items all have weight <= W, value > 0.

    dp[c] is the best value using capacity exactly up to c.  The update
    is done with C-level map/max so each item costs one pass over the
    array instead of a Python-level loop.  The add map reads dp lazily
    and stops where the max map stops, so only one slice copy is made.
    """
    dp = [0] * (W + 1)
    for w, v in items:
        add = v.__add__
        dp[w:] = list(map(max, dp[w:], map(add, dp)))
    return dp[W]


def dp_value(items, W, total_v):
    """Max value with capacity W via min-weight-for-value DP.

    dp[v] is the least weight reaching exactly value v.  The answer is
    the largest v whose least weight fits in W.
    """
    dp = [INF] * (total_v + 1)
    dp[0] = 0
    for w, v in items:
        add = w.__add__
        dp[v:] = list(map(min, dp[v:], map(add, dp)))
    for val in range(total_v, -1, -1):
        if dp[val] <= W:
            return val
    return 0


def meet_in_the_middle(items, W):
    """Exact meet in the middle for at most 30 items."""
    half = len(items) // 2
    left = items[:half]
    right = items[half:]

    def subsets(part):
        pairs = [(0, 0)]
        for w, v in part:
            pairs += [(pw + w, pv + v) for pw, pv in pairs if pw + w <= W]
        return pairs

    first = subsets(left)
    second = subsets(right)
    second.sort(key=lambda p: p[0])
    # Pareto frontier of the second half: increasing weight, and the
    # best value seen so far (strictly increasing).
    weights = []
    values = []
    best = -1
    for w, v in second:
        if v > best:
            best = v
            weights.append(w)
            values.append(v)
    ans = 0
    for w, v in first:
        i = bisect_right(weights, W - w) - 1
        if i >= 0:
            total = v + values[i]
            if total > ans:
                ans = total
    return ans


def pareto_frontier(items, W):
    """Exact fallback: keep the list of (weight, value) pairs no other
    pair beats, built item by item.  Used only if no bound applies."""
    frontier = [(0, 0)]
    for w, v in items:
        new = [(fw + w, fv + v) for fw, fv in frontier if fw + w <= W]
        merged = sorted(frontier + new)
        pruned = []
        best = -1
        for fw, fv in merged:
            if fv > best:
                best = fv
                pruned.append((fw, fv))
        frontier = pruned
    return frontier[-1][1]


def solve_case(n, W, items):
    usable = [(w, v) for w, v in items if w <= W and v > 0]
    if not usable:
        return 0
    total_w = 0
    total_v = 0
    for w, v in usable:
        total_w += w
        total_v += v
    if total_w <= W:
        return total_v
    # Cap each weight group to the items that could ever be taken
    # together, then re-check the totals on the reduced set.
    usable = cap_by_weight(usable, W)
    total_w = 0
    total_v = 0
    for w, v in usable:
        total_w += w
        total_v += v
    if total_w <= W:
        return total_v
    m = len(usable)
    cap_cost = m * (W + 1) if m * (W + 1) <= 2000000 else None
    val_cost = m * (total_v + 1) if m * (total_v + 1) <= 2000000 else None
    mitm_cost = (1 << (m // 2)) + (1 << (m - m // 2)) if m <= 30 else None
    costs = []
    if cap_cost is not None:
        costs.append((cap_cost, 0))
    if val_cost is not None:
        costs.append((val_cost, 1))
    if mitm_cost is not None:
        costs.append((mitm_cost, 2))
    if costs:
        _, method = min(costs)
        if method == 0:
            return dp_capacity(usable, W)
        if method == 1:
            return dp_value(usable, W, total_v)
        return meet_in_the_middle(usable, W)
    return pareto_frontier(usable, W)


def main():
    names = [f for f in os.listdir("/input") if f.endswith(".in")]
    name = names[0]
    case_id = name[:-3]
    with open(os.path.join("/input", name), "rb") as f:
        data = f.read().split()
    it = iter(map(int, data))
    t = next(it)
    out = []
    for _ in range(t):
        n = next(it)
        W = next(it)
        items = [(next(it), next(it)) for _ in range(n)]
        out.append(str(solve_case(n, W, items)))
    os.makedirs("/output", exist_ok=True)
    with open(os.path.join("/output", case_id + ".out"), "w") as f:
        f.write("\n".join(out))
        f.write("\n")


main()
