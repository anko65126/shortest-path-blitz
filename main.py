"""Single-source shortest paths on large sparse directed graphs.

Reads the one case in /input/<id>.in and writes answers to
/output/<id>.out. Queries are grouped by source; each source runs one
Dijkstra sweep that stops as soon as every target asked from that
source has been settled. All arithmetic stays in Python integers, so
answers past 2**53 come out exact.
"""

import os
import sys
from heapq import heappop, heappush

INF = 1 << 62


def solve(data):
    nums = list(map(int, data.split()))
    n, m, q = nums[0], nums[1], nums[2]
    adj = [[] for _ in range(n)]
    pos = 3
    for _ in range(m):
        u = nums[pos]
        v = nums[pos + 1]
        w = nums[pos + 2]
        pos += 3
        if u != v:  # a self-loop can never shorten a path (w >= 0)
            adj[u].append((v, w))

    # Group query indexes by source, keeping first-seen order.
    by_source = {}
    order = []
    for qi in range(q):
        s = nums[pos]
        t = nums[pos + 1]
        pos += 2
        bucket = by_source.get(s)
        if bucket is None:
            bucket = by_source[s] = []
            order.append(s)
        bucket.append((t, qi))

    answers = [0] * q
    dist = [INF] * n
    touched = []

    for s in order:
        pairs = by_source[s]
        pending = {}
        for t, qi in pairs:
            if t == s:
                answers[qi] = 0
            else:
                pending.setdefault(t, []).append(qi)
        if not pending:
            continue
        if not adj[s]:  # no way out: every target stays unreachable
            for idxs in pending.values():
                for qi in idxs:
                    answers[qi] = -1
            continue

        for node in touched:
            dist[node] = INF
        touched.clear()

        dist[s] = 0
        touched.append(s)
        heap = [(0, s)]
        remaining = len(pending)
        push = heappush
        pop = heappop
        while heap and remaining:
            d, u = pop(heap)
            if d != dist[u]:
                continue
            idxs = pending.pop(u, None)
            if idxs is not None:
                for qi in idxs:
                    answers[qi] = d
                remaining -= 1
                if not remaining:
                    break
            du = dist
            for v, w in adj[u]:
                nd = d + w
                if nd < du[v]:
                    if du[v] == INF:
                        touched.append(v)
                    du[v] = nd
                    push(heap, (nd, v))
        for t, idxs in pending.items():
            for qi in idxs:
                answers[qi] = -1

    return "\n".join(map(str, answers)) + "\n"


def main():
    if len(sys.argv) >= 3:
        src, dst = sys.argv[1], sys.argv[2]
    else:
        names = [f for f in os.listdir("/input") if f.endswith(".in")]
        src = os.path.join("/input", names[0])
        dst = os.path.join("/output", names[0][:-3] + ".out")
    with open(src, "rb") as fh:
        data = fh.read()
    out = solve(data)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(dst, "w", encoding="utf-8") as fh:
        fh.write(out)


if __name__ == "__main__":
    main()
