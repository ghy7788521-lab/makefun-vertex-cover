import os
import sys
sys.setrecursionlimit(10000)


def max_matching(left, adj, right_index):
    # Kuhn's algorithm on a bipartite component (Koenig: cover = matching).
    match_r = [-1] * len(right_index)

    def try_k(u, seen):
        m = adj[u]
        while m:
            b = m & -m
            v = b.bit_length() - 1
            m ^= b
            j = right_index.get(v)
            if j is None or seen[j]:
                continue
            seen[j] = True
            if match_r[j] < 0 or try_k(match_r[j], seen):
                match_r[j] = u
                return True
        return False

    total = 0
    for u in left:
        if try_k(u, [False] * len(right_index)):
            total += 1
    return total


def mis_branch(adj, mask, memo):
    # Maximum independent set size of the induced subgraph on mask.
    # A vertex of degree <= 1 can always be taken; otherwise branch on a
    # vertex of maximum degree: take it, or drop it.
    got = memo.get(mask)
    if got is not None:
        return got
    orig = mask
    taken = 0
    while mask:
        low_bit = 0
        low_adj = 0
        best_bit = 0
        best_deg = 1
        m = mask
        while m:
            b = m & -m
            v = b.bit_length() - 1
            m ^= b
            nb = adj[v] & mask
            d = nb.bit_count()
            if d <= 1:
                low_bit = b
                low_adj = nb
                break
            if d > best_deg:
                best_deg = d
                best_bit = b
        if low_bit:
            taken += 1
            mask &= ~(low_bit | low_adj)
            if not mask:
                memo[orig] = taken
                return taken
            continue
        v = best_bit.bit_length() - 1
        rest = mask & ~best_bit
        drop = mis_branch(adj, rest, memo)
        take = 1 + mis_branch(adj, rest & ~adj[v], memo)
        ans = taken + (take if take > drop else drop)
        memo[orig] = ans
        return ans
    memo[orig] = taken
    return taken


def max_clique(cadj_in, verts):
    # Tomita/BBMC maximum clique with greedy-coloring bound, on the graph
    # cadj_in restricted to verts. Called on the complement of a component:
    # a maximum independent set there is a maximum clique here.
    verts = sorted(verts, key=lambda v: -cadj_in[v].bit_count())
    k = len(verts)
    pos = {v: i for i, v in enumerate(verts)}
    cadj = [0] * k
    for i, v in enumerate(verts):
        m = cadj_in[v]
        cm = 0
        while m:
            b = m & -m
            u = b.bit_length() - 1
            m ^= b
            j = pos.get(u)
            if j is not None:
                cm |= 1 << j
        cadj[i] = cm
    # greedy incumbent from the highest-degree vertices
    best = 0
    for start in range(min(k, 4)):
        cand = (1 << k) - 1
        size = 0
        v = start
        while True:
            size += 1
            cand &= cadj[v]
            if not cand:
                break
            bv = -1
            bd = -1
            m = cand
            while m:
                b = m & -m
                u = b.bit_length() - 1
                m ^= b
                d = (cadj[u] & cand).bit_count()
                if d > bd:
                    bd = d
                    bv = u
            v = bv
        if size > best:
            best = size
    best_box = [best]

    def expand(size, p):
        # greedy coloring of p; colors bound what a branch can still add
        order = []
        colors = []
        pp = p
        color = 0
        while pp:
            color += 1
            q = pp
            while q:
                b = q & -q
                v = b.bit_length() - 1
                order.append(v)
                colors.append(color)
                pp &= ~b
                q &= ~b
                q &= ~cadj[v]
        for i in range(len(order) - 1, -1, -1):
            if size + colors[i] <= best_box[0]:
                return
            v = order[i]
            new_p = p & cadj[v]
            if new_p:
                expand(size + 1, new_p)
            elif size + 1 > best_box[0]:
                best_box[0] = size + 1
            p &= ~(1 << v)

    expand(0, (1 << k) - 1)
    return best_box[0]


def clique_cover_mis(adj, mask):
    # MIS size via maximum clique on the complement of the induced subgraph.
    verts = []
    m = mask
    while m:
        b = m & -m
        verts.append(b.bit_length() - 1)
        m ^= b
    cadj = [0] * 64
    for v in verts:
        cadj[v] = mask & ~adj[v] & ~(1 << v)
    return max_clique(cadj, verts)


def solve_component(adj, comp, verts, edges2, bip, side_a, side_b):
    k = len(verts)
    if k == 1:
        return 0
    if edges2 > 10 * k:
        # dense component: complement clique coloring prunes hardest
        return k - clique_cover_mis(adj, comp)
    if bip:
        left, right = side_a, side_b
        if len(left) > len(right):
            left, right = right, left
        right_index = {v: i for i, v in enumerate(right)}
        return max_matching(left, adj, right_index)
    # leaf reduction: take every vertex of degree <= 1 into the
    # independent set (with its neighbour removed), leaving a core
    mask = comp
    taken = 0
    while mask:
        low_bit = 0
        low_adj = 0
        m = mask
        while m:
            b = m & -m
            v = b.bit_length() - 1
            m ^= b
            nb = adj[v] & mask
            if nb.bit_count() <= 1:
                low_bit = b
                low_adj = nb
                break
        if not low_bit:
            break
        taken += 1
        mask &= ~(low_bit | low_adj)
    if not mask:
        return k - taken
    core_k = mask.bit_count()
    core_edges2 = 0
    m = mask
    while m:
        b = m & -m
        core_edges2 += (adj[b.bit_length() - 1] & mask).bit_count()
        m ^= b
    if core_k > 22 and core_edges2 > 3 * core_k:
        mis = clique_cover_mis(adj, mask)
    else:
        mis = mis_branch(adj, mask, {})
    return k - taken - mis


def solve_graph(n, adj):
    active = 0
    for v in range(n):
        if adj[v]:
            active |= 1 << v
    total = 0
    rest = active
    while rest:
        # one connected component, 2-colored layer by layer on the way
        seed = rest & -rest
        comp = seed
        frontier = seed
        side_a = seed
        side_b = 0
        bip = True
        turn_a = True
        while frontier:
            union = 0
            m = frontier
            while m:
                b = m & -m
                union |= adj[b.bit_length() - 1]
                m ^= b
            nxt = union & rest & ~comp
            if bip:
                # an edge inside one layer, or back to the same side,
                # means an odd cycle
                same = side_a if turn_a else side_b
                if union & same:
                    bip = False
                if turn_a:
                    side_b |= nxt
                else:
                    side_a |= nxt
            comp |= nxt
            frontier = nxt
            turn_a = not turn_a
        rest &= ~comp
        verts = []
        edges2 = 0
        m = comp
        while m:
            b = m & -m
            v = b.bit_length() - 1
            m ^= b
            verts.append(v)
            edges2 += (adj[v] & comp).bit_count()
        if bip:
            la = []
            m = side_a
            while m:
                b = m & -m
                la.append(b.bit_length() - 1)
                m ^= b
            lb = []
            m = side_b
            while m:
                b = m & -m
                lb.append(b.bit_length() - 1)
                m ^= b
        else:
            la = lb = []
        total += solve_component(adj, comp, verts, edges2, bip, la, lb)
    return total


def solve(data):
    nums = list(map(int, data.split()))
    if not nums:
        return []
    it = iter(nums)
    t = next(it)
    out = []
    for _ in range(t):
        n = next(it)
        m = next(it)
        adj = [0] * n
        for _ in range(m):
            u = next(it)
            v = next(it)
            adj[u] |= 1 << v
            adj[v] |= 1 << u
        out.append(str(solve_graph(n, adj)))
    return out


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = [f for f in os.listdir(in_dir) if f.endswith(".in")]
    except OSError:
        names = []
    if names:
        for name in names:
            with open(os.path.join(in_dir, name), "rb") as fh:
                data = fh.read()
            answers = solve(data)
            with open(os.path.join(out_dir, name[:-3] + ".out"), "w") as fh:
                fh.write("\n".join(answers) + "\n")
    else:
        answers = solve(sys.stdin.buffer.read())
        sys.stdout.write("\n".join(answers) + "\n")


if __name__ == "__main__":
    main()
