#!/usr/bin/env python3
"""
graph_battery.py -- one search engine, many graph conjectures.

Every conjecture here has the shape "for every graph G in class C, slack(G) >= 0".
The engine runs simulated annealing over graphs to drive slack(G) below zero, and any
candidate is then certified in EXACT arithmetic (integer characteristic polynomials,
Descartes' rule on real-rooted polynomials, exact square-root comparisons). Adding a
conjecture means writing one small class: score(), certify(), and the graph class.

The list (status checked Nov 2026; re-check before claiming anything):

  OPEN
    (none shipped -- see below; add your own with the template at the bottom)

  REFUTED -- rediscovery controls. A hit is NOT new mathematics; it shows the engine can
  find counterexamples of that size and shape.
    WAG   lambda1 + mu >= sqrt(n-1) + 1  (AutoGraphiX)                   refuted, Wagner 2021, n = 19
    INR   2 n+(G) <= n-(G)(n-(G)+1)  (Akbari et al.)                     refuted, Chen-Li May 2026, n = 15
    LSG   n+(L(G)) <= n-(L(G)) + 1 for connected G (line graphs)        refuted Jul 2026, 14-vertex cactus

  PROVED -- false-positive control. A "hit" here would mean a bug.
    TX1   alpha >= (a + R)/Delta  (TxGraffiti)                           proved 2026 (Kadrawi-Levit)

Why no open targets ship: the obvious catalogues (Graffiti / WOWII, AutoGraphiX, TxGraffiti)
were swept heavily in 2026, and most lightly tested graph conjectures were refuted within
weeks of being posed. The one older candidate checked (Jia-Song 2018, rho + d2 bound) is
not usable as published: its stated equality case K_n - 2e does not attain its bound, so the
statement is likely misprinted. The realistic edge is speed: add a conjecture from this
week's arXiv the day it appears, from the paper's exact statement. See ADDING A CONJECTURE.

Requirements: Python 3.9+, numpy, networkx.

Usage
  python graph_battery.py                        # 60 s per conjecture per round, until Ctrl-C
  python graph_battery.py --seconds 120 --rounds 5
  python graph_battery.py --only WAG,JS
  python graph_battery.py --tests-only
Output goes to ./battery_out/ (COUNTEREXAMPLES_FOUND.json, near_misses.json).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
import traceback
from fractions import Fraction

import networkx as nx
import numpy as np

# ============================================================================ exact algebra


def charpoly_int(M):
    """Exact characteristic polynomial det(xI - M) of an integer matrix (Faddeev-LeVerrier,
    all divisions exact). Returns coefficients c[0..n] with c[i] the coefficient of x^i."""
    A = np.array(M, dtype=object)
    n = A.shape[0]
    c = [0] * (n + 1)
    c[n] = 1
    Mk = np.zeros((n, n), dtype=object)
    I = np.identity(n, dtype=object)
    for k in range(1, n + 1):
        Mk = A.dot(Mk) + c[n - k + 1] * I
        tr = sum(A.dot(Mk)[i, i] for i in range(n))
        if tr % k:
            raise ArithmeticError("non-integer Faddeev-LeVerrier step")
        c[n - k] = -tr // k
    return c


def _sign_changes(seq):
    s = [x for x in seq if x != 0]
    return sum(1 for a, b in zip(s, s[1:]) if (a > 0) != (b > 0))


def inertia_exact(M):
    """(n+, n0, n-) of a real symmetric integer matrix, exactly. The characteristic polynomial
    is real-rooted, so Descartes' rule of signs counts positive/negative roots exactly."""
    c = charpoly_int(M)
    n = len(c) - 1
    n0 = next(i for i in range(n + 1) if c[i] != 0)
    npos = _sign_changes([c[i] for i in range(n, -1, -1)])
    nneg = _sign_changes([c[i] * (-1) ** i for i in range(n, -1, -1)])
    if npos + nneg + n0 != n:
        raise ArithmeticError("inertia does not add up; matrix not symmetric?")
    return npos, n0, nneg


def eig_count_at_least(M, q: Fraction):
    """Exact number of eigenvalues >= q of a symmetric integer matrix M."""
    p, d = q.numerator, q.denominator
    n = len(M)
    shifted = [[d * M[i][j] - (p if i == j else 0) for j in range(n)] for i in range(n)]
    npos, n0, _ = inertia_exact(shifted)
    return npos + n0


def sqrt_le(x: Fraction, b: int) -> bool:
    """x <= sqrt(b), exactly (b >= 0)."""
    return x <= 0 or x * x <= b


# ============================================================================ graph helpers


def adj_masks(A):
    n = A.shape[0]
    return [sum(1 << j for j in range(n) if A[i, j]) for i in range(n)]


def is_connected(A):
    n = A.shape[0]
    if n == 0:
        return False
    masks = adj_masks(A)
    seen, frontier = 1, 1
    while frontier:
        nxt = 0
        f = frontier
        while f:
            v = (f & -f).bit_length() - 1
            f &= f - 1
            nxt |= masks[v]
        frontier = nxt & ~seen
        seen |= nxt
    return seen == (1 << n) - 1


def independence_number(A):
    n = A.shape[0]
    masks = adj_masks(A)
    best = 0

    def rec(cand, size):
        nonlocal best
        if cand == 0:
            best = max(best, size)
            return
        if size + bin(cand).count("1") <= best:
            return
        # branch on the vertex of max degree inside cand (smaller tree)
        v, vd = -1, -1
        c = cand
        while c:
            u = (c & -c).bit_length() - 1
            c &= c - 1
            d = bin(masks[u] & cand).count("1")
            if d > vd:
                v, vd = u, d
        if vd == 0:
            best = max(best, size + bin(cand).count("1"))
            return
        rec(cand & ~masks[v] & ~(1 << v), size + 1)
        rec(cand & ~(1 << v), size)

    rec((1 << n) - 1, 0)
    return best


def matching_number(A):
    G = nx.from_numpy_array(A)
    return len(nx.max_weight_matching(G, maxcardinality=True))


def distance_matrix(A):
    n = A.shape[0]
    masks = adj_masks(A)
    D = [[0] * n for _ in range(n)]
    for s in range(n):
        seen, frontier, d = 1 << s, 1 << s, 0
        while frontier:
            d += 1
            nxt = 0
            f = frontier
            while f:
                v = (f & -f).bit_length() - 1
                f &= f - 1
                nxt |= masks[v]
            frontier = nxt & ~seen
            seen |= nxt
            f = frontier
            while f:
                v = (f & -f).bit_length() - 1
                f &= f - 1
                D[s][v] = d
        if seen != (1 << n) - 1:
            raise ValueError("disconnected")
    return D


def line_graph_adj(A):
    n = A.shape[0]
    edges = [(i, j) for i in range(n) for j in range(i + 1, n) if A[i, j]]
    m = len(edges)
    L = np.zeros((m, m), dtype=np.int64)
    for a in range(m):
        for b in range(a + 1, m):
            if set(edges[a]) & set(edges[b]):
                L[a, b] = L[b, a] = 1
    return L


def float_inertia(M, tol=1e-8):
    ev = np.linalg.eigvalsh(np.asarray(M, dtype=float))
    return int((ev > tol).sum()), int((np.abs(ev) <= tol).sum()), int((ev < -tol).sum())


def to_json_graph(A):
    n = int(A.shape[0])
    return {"n": n, "edges": [[i, j] for i in range(n) for j in range(i + 1, n) if A[i, j]]}


def from_json_graph(g):
    n = int(g["n"])
    A = np.zeros((n, n), dtype=np.int64)
    for i, j in g["edges"]:
        i, j = int(i), int(j)
        if i == j or not (0 <= i < n and 0 <= j < n):
            raise ValueError("bad edge")
        A[i, j] = A[j, i] = 1
    return A


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ============================================================================ conjectures


class GraphConjecture:
    """Subclass and fill these in. Conjecture: slack(G) >= 0 for every G in the class."""

    cid = "?"
    name = "?"
    status = "open"  # "open" | "refuted-control" | "proved-control"
    source = ""
    statement = ""
    graph_class = "connected"  # "connected" | "any"
    n_values = (10,)
    temperature = 0.5  # typical size of score changes
    margin = 1e-9  # float score must be below -margin before exact certification

    def score(self, A) -> float:
        """Float estimate of slack (want it < 0)."""
        raise NotImplementedError

    def certify(self, A) -> bool:
        """EXACT: True only if A satisfies the hypotheses and strictly violates the conjecture."""
        raise NotImplementedError

    def in_class(self, A) -> bool:
        if A.shape[0] < 1 or (A != A.T).any() or np.trace(A) != 0 or ((A != 0) & (A != 1)).any():
            return False
        return self.graph_class == "any" or is_connected(A)

    def seed(self, n, rng):
        return None  # optional structured starting graph


class Wagner(GraphConjecture):
    cid = "WAG"
    name = "AutoGraphiX: lambda1 + mu >= sqrt(n-1) + 1"
    status = "refuted-control"
    source = "Aouchiche-Hansen survey 2010; refuted by Wagner, arXiv:2104.14516 (n = 19)"
    statement = "Connected G, n >= 3: largest adjacency eigenvalue + matching number >= sqrt(n-1) + 1."
    n_values = (19, 20, 21, 22, 18)
    temperature = 0.3

    def score(self, A):
        n = A.shape[0]
        lam = float(np.linalg.eigvalsh(A.astype(float))[-1])
        return lam + matching_number(A) - math.sqrt(n - 1) - 1

    def certify(self, A):
        n = A.shape[0]
        if n < 3 or not self.in_class(A) or self.score(A) >= 0:  # float pre-filter (only ever says "no")
            return False
        mu = matching_number(A)
        lam = float(np.linalg.eigvalsh(A.astype(float))[-1])
        q = Fraction(lam + 1e-9).limit_denominator(10 ** 12)
        if eig_count_at_least(A.tolist(), q) != 0:  # need lambda1 < q
            return False
        # lambda1 < q (strict) and q <= sqrt(n-1) + 1 - mu  =>  lambda1 + mu < sqrt(n-1) + 1
        return sqrt_le(q - 1 + mu, n - 1)

    def seed(self, n, rng):
        # random caterpillar-like tree (trees do best for this score)
        A = np.zeros((n, n), dtype=np.int64)
        spine = int(rng.integers(2, max(3, n // 2)))
        for i in range(spine - 1):
            A[i, i + 1] = A[i + 1, i] = 1
        for v in range(spine, n):
            u = int(rng.integers(0, spine))
            A[u, v] = A[v, u] = 1
        return A


class Inertia(GraphConjecture):
    cid = "INR"
    name = "Akbari et al.: 2 n+ <= n-(n- + 1)"
    status = "refuted-control"
    source = "Akbari-Elphick-Kumar-Pragada-Tang, Discrete Math 349 (2026) 114953; refuted Chen-Li arXiv:2605.07196 (W_5, n=15)"
    statement = "Every graph: 2 n+(A) <= n-(A) (n-(A) + 1)."
    graph_class = "any"
    n_values = (15, 16, 17, 14, 18)
    temperature = 2.0

    def score(self, A):
        p, _, m = float_inertia(A)
        return m * (m + 1) - 2 * p

    def certify(self, A):
        if not self.in_class(A) or self.score(A) >= 1:  # float pre-filter (only ever says "no")
            return False
        p, _, m = inertia_exact(A.tolist())
        return 2 * p > m * (m + 1)


class LineSignature(GraphConjecture):
    cid = "LSG"
    name = "Line graphs: n+(L(G)) <= n-(L(G)) + 1"
    status = "refuted-control"
    source = "Akbari et al. (same paper); refuted arXiv:2607.22874 (14-vertex cactus, L(G) inertia (9,0,7))"
    statement = "Connected G: the line graph has at most one more positive than negative eigenvalue."
    n_values = (14, 12, 13, 15, 16)
    temperature = 1.0

    def score(self, A):
        if A.sum() == 0:
            return 99.0
        p, _, m = float_inertia(line_graph_adj(A))
        return m + 1 - p

    def certify(self, A):
        if not self.in_class(A) or A.sum() == 0 or self.score(A) >= 1:  # float pre-filter
            return False
        p, _, m = inertia_exact(line_graph_adj(A).tolist())
        return p > m + 1

    def seed(self, n, rng):
        # sparse connected graph: random tree plus a few extra edges (cactus-like region)
        A = np.zeros((n, n), dtype=np.int64)
        for v in range(1, n):
            u = int(rng.integers(0, v))
            A[u, v] = A[v, u] = 1
        for _ in range(int(rng.integers(1, 4))):
            i, j = rng.choice(n, 2, replace=False)
            A[i, j] = A[j, i] = 1
        return A


class JiaSong(GraphConjecture):
    cid = "JS"
    name = "Jia-Song: remoteness + second distance eigenvalue"
    status = "unusable-as-published"
    source = ("Jia & Song, J. Inequal. Appl. 2018:69, Conj. 1; listed open in Aouchiche-Rather survey "
              "(arXiv:2310.12777). Status not re-confirmed for 2026.")
    statement = ("Connected G on n >= 4 vertices, G not K_n or K_n - e: rho(G) + d2(G) >= n/(n-1) + "
                 "(n-1-sqrt((n-1)^2+8))/2, equality iff G = K_n - 2e (two disjoint edges removed).")
    n_values = tuple(range(5, 21))
    temperature = 0.05

    @staticmethod
    def _rho(D):
        n = len(D)
        return Fraction(max(sum(r) for r in D), n - 1)

    def _excluded(self, A):
        n = A.shape[0]
        return n < 4 or A.sum() // 2 >= n * (n - 1) // 2 - 1  # K_n or K_n - e

    def score(self, A):
        n = A.shape[0]
        if self._excluded(A):
            return 99.0
        D = np.array(distance_matrix(A), dtype=float)
        rho = D.sum(1).max() / (n - 1)
        d2 = float(np.linalg.eigvalsh(D)[-2])
        rhs = n / (n - 1) + (n - 1 - math.sqrt((n - 1) ** 2 + 8)) / 2
        return rho + d2 - rhs

    def certify(self, A):
        if not self.in_class(A) or self._excluded(A) or self.score(A) >= 0:  # float pre-filter
            return False
        n = A.shape[0]
        D = distance_matrix(A)
        rho = self._rho(D)
        d2 = float(np.linalg.eigvalsh(np.array(D, dtype=float))[-2])
        q = Fraction(d2 + 1e-9).limit_denominator(10 ** 12)
        if eig_count_at_least(D, q) > 1:  # need d2 < q
            return False
        # need q <= rhs - rho  <=>  t := q + rho - n/(n-1) - (n-1)/2 <= -sqrt((n-1)^2+8)/2
        t = q + rho - Fraction(n, n - 1) - Fraction(n - 1, 2)
        return t <= 0 and 4 * t * t >= (n - 1) ** 2 + 8


class TxGraffiti1(GraphConjecture):
    cid = "TX1"
    name = "TxGraffiti: alpha >= (a + R)/Delta"
    status = "proved-control"
    source = "Davila et al. arXiv:2507.17780 Conj. 1; proved by Kadrawi-Levit arXiv:2607.01438"
    statement = "Connected nontrivial G: alpha(G) * Delta(G) >= annihilation number + Havel-Hakimi residue."
    n_values = tuple(range(6, 17))
    temperature = 1.0

    @staticmethod
    def annihilation(A):
        deg = sorted(int(d) for d in A.sum(1))
        m = sum(deg) // 2
        s, k = 0, 0
        for d in deg:
            if s + d <= m:
                s += d
                k += 1
            else:
                break
        return k

    @staticmethod
    def residue(A):
        seq = sorted((int(d) for d in A.sum(1)), reverse=True)
        while seq and seq[0] > 0:
            d = seq.pop(0)
            for i in range(d):
                seq[i] -= 1
                if seq[i] < 0:
                    raise ValueError("not graphic")
            seq.sort(reverse=True)
        return len(seq)

    def _slack(self, A):
        return independence_number(A) * int(A.sum(1).max()) - self.annihilation(A) - self.residue(A)

    def score(self, A):
        return float(self._slack(A))

    def certify(self, A):
        return self.in_class(A) and A.shape[0] >= 2 and self._slack(A) < 0


ALL = [Wagner, Inertia, LineSignature, TxGraffiti1]  # JiaSong kept as an example, not run

# Conjectures added later (by hand or by the daily tracker task) live in conjectures_new.py.
# It is executed in this module's namespace, so it can use GraphConjecture and every helper directly.
_NEW = os.path.join(os.path.dirname(os.path.abspath(__file__)), "conjectures_new.py")
if os.path.exists(_NEW):
    _ns = dict(globals())
    exec(compile(open(_NEW).read(), _NEW, "exec"), _ns)
    ALL += list(_ns.get("CONJECTURES", []))

# ============================================================================ search engine


def random_graph(conj, n, rng):
    s = conj.seed(n, rng) if rng.random() < 0.5 else None
    if s is not None:
        return s
    p = rng.uniform(0.1, 0.7)
    A = np.triu((rng.random((n, n)) < p).astype(np.int64), 1)
    A = A + A.T
    if conj.graph_class == "connected":
        perm = rng.permutation(n)
        for k in range(1, n):  # add a random spanning tree
            u, v = perm[k], perm[int(rng.integers(0, k))]
            A[u, v] = A[v, u] = 1
    return A


def anneal(conj, n, deadline, rng, recorder=None, steps=4000):
    """Returns (best_score, best_graph, hits)."""
    best, best_A, hits = math.inf, None, 0
    while time.time() < deadline:
        A = random_graph(conj, n, rng)
        if not conj.in_class(A):
            continue
        s = conj.score(A)
        T0 = conj.temperature
        for k in range(steps):
            if (k & 31) == 0 and time.time() >= deadline:
                break
            T = T0 * (0.01 ** (k / steps))
            i, j = rng.choice(n, 2, replace=False)
            A[i, j] = A[j, i] = 1 - A[i, j]
            if conj.graph_class == "connected" and A[i, j] == 0 and not is_connected(A):
                A[i, j] = A[j, i] = 1
                continue
            s_new = conj.score(A)
            if s_new <= s or rng.random() < math.exp((s - s_new) / max(T, 1e-12)):
                s = s_new
                if s < best:
                    best, best_A = s, A.copy()
                    if recorder is not None:
                        recorder.offer(conj, n, s, best_A)
                if s < -conj.margin:
                    if recorder is not None:
                        if recorder.check(conj, n, s, A.copy()):
                            hits += 1
                            if conj.status != "open":  # a control only needs one rediscovery per slot
                                return best, best_A, hits
                    break  # restart after any candidate
            else:
                A[i, j] = A[j, i] = 1 - A[i, j]
        if recorder is not None:
            recorder.progress(conj.cid, f"n={n} best slack={best:.6g}")
    return best, best_A, hits


# ============================================================================ recorder


def atomic_write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, default=str)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


class Recorder:
    def __init__(self, outdir):
        os.makedirs(outdir, exist_ok=True)
        self.ce_path = os.path.join(outdir, "COUNTEREXAMPLES_FOUND.json")
        self.nm_path = os.path.join(outdir, "near_misses.json")
        self.found = self._load(self.ce_path, [])
        self.near = self._load(self.nm_path, {})
        self.last_flush = time.time()
        self.last_prog = {}
        self.new = []
        self.false_alarms = 0

    @staticmethod
    def _load(p, default):
        try:
            with open(p) as f:
                d = json.load(f)
            return d if isinstance(d, type(default)) else default
        except (FileNotFoundError, json.JSONDecodeError):
            return default

    def offer(self, conj, n, score, A):
        key = f"n={n}"
        cur = self.near.setdefault(conj.cid, {}).get(key)
        if cur is None or score < cur["score"]:
            self.near[conj.cid][key] = {"score": score, "status": conj.status, "graph": to_json_graph(A),
                                         "updated": time.strftime("%Y-%m-%dT%H:%M:%S")}
            if time.time() - self.last_flush > 5:
                self.flush()

    def check(self, conj, n, score, A) -> bool:
        try:
            ok = conj.certify(A) is True
        except Exception:
            traceback.print_exc()
            ok = False
        if not ok:
            self.false_alarms += 1
            return False
        if any(e["id"] == conj.cid and e["graph"] == to_json_graph(A) for e in self.found):
            return True
        entry = {"id": conj.cid, "name": conj.name, "status": conj.status, "source": conj.source,
                 "statement": conj.statement, "n": n, "float_slack": score, "certified_exactly": True,
                 "found_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "graph": to_json_graph(A)}
        self.found.append(entry)
        self.new.append(entry)
        atomic_write_json(self.ce_path, self.found)
        if conj.status == "open":
            msg = ("CERTIFIED COUNTEREXAMPLE TO AN OPEN CONJECTURE (as far as we know).\n"
                   "  Check the literature and re-verify independently before believing it.")
        elif conj.status == "refuted-control":
            msg = "Rediscovered a KNOWN counterexample (control): the engine works at this size. Not new."
        else:
            msg = "A PROVED statement was 'refuted': this is a BUG in the code. Please report it."
        bar = "!" * 78
        print(f"\n{bar}\n  [{conj.cid}] n={n}: {msg}\n  saved to {self.ce_path}\n{bar}\n", flush=True)
        return True

    def progress(self, cid, msg):
        t = time.time()
        if t - self.last_prog.get(cid, 0) > 5:
            self.last_prog[cid] = t
            log(f"[{cid}] {msg}")

    def flush(self):
        atomic_write_json(self.nm_path, self.near)
        self.last_flush = time.time()


# ============================================================================ sanity tests


def self_tests(rng):
    res = []

    def check(desc, ok, detail=""):
        res.append((desc, bool(ok), detail))

    # exact algebra vs numpy
    bad = 0
    for _ in range(40):
        n = int(rng.integers(2, 13))
        A = np.triu((rng.random((n, n)) < 0.4).astype(np.int64), 1)
        A = A + A.T
        c = charpoly_int(A.tolist())
        ref = np.poly(A.astype(float))[::-1]
        bad += not np.allclose(np.array(c, float), ref, atol=1e-6 * max(1, np.abs(ref).max()))
        bad += inertia_exact(A.tolist()) != float_inertia(A)
    check("exact char poly + Descartes inertia agree with numpy on 40 random graphs", bad == 0, f"{bad} mismatches")
    K6 = np.ones((6, 6), dtype=np.int64) - np.eye(6, dtype=np.int64)
    C5 = np.zeros((5, 5), dtype=np.int64)
    for i in range(5):
        C5[i, (i + 1) % 5] = C5[(i + 1) % 5, i] = 1
    check("inertia(K6) = (1,0,5), inertia(C5) = (3,0,2)",
          inertia_exact(K6.tolist()) == (1, 0, 5) and inertia_exact(C5.tolist()) == (3, 0, 2))
    check("eig_count_at_least: K6 has 1 eigenvalue >= 5 and 6 >= -1, none >= 5+1e-9",
          eig_count_at_least(K6.tolist(), Fraction(5)) == 1 and eig_count_at_least(K6.tolist(), Fraction(-1)) == 6
          and eig_count_at_least(K6.tolist(), Fraction(5) + Fraction(1, 10 ** 9)) == 0)
    # exact invariants vs networkx
    bad = 0
    for _ in range(30):
        n = int(rng.integers(3, 14))
        A = np.triu((rng.random((n, n)) < 0.35).astype(np.int64), 1)
        A = A + A.T
        G = nx.from_numpy_array(A)
        ref = len(max(nx.find_cliques(nx.complement(G)), key=len))
        bad += independence_number(A) != ref
        if nx.is_connected(G):
            D = distance_matrix(A)
            sp = dict(nx.all_pairs_shortest_path_length(G))
            bad += any(D[i][j] != sp[i][j] for i in range(n) for j in range(n))
        bad += is_connected(A) != nx.is_connected(G)
    check("independence number, distances, connectivity agree with networkx", bad == 0, f"{bad} mismatches")
    star = np.zeros((7, 7), dtype=np.int64)
    star[0, 1:] = star[1:, 0] = 1
    check("annihilation(K_1,6) = 6 and residue(K_1,6) = 6",
          TxGraffiti1.annihilation(star) == 6 and TxGraffiti1.residue(star) == 6)
    # each conjecture: certify never fires on random in-class graphs; equality/excluded cases rejected
    for cls in ALL:
        conj = cls()
        bad = 0
        for _ in range(60):
            n = int(rng.choice(conj.n_values))
            A = random_graph(conj, n, rng)
            if conj.in_class(A) and conj.score(A) >= 0:
                bad += conj.certify(A)
        check(f"[{conj.cid}] certify rejects 60 random graphs with nonnegative float slack", bad == 0, f"{bad}")
        if hasattr(conj, "known_checks"):  # paper's own verified cases, equality cases, etc.
            for desc, ok in conj.known_checks():
                check(f"[{conj.cid}] {desc}", ok)
    # hypothesis checks: disconnected graph rejected by connected-class conjectures
    dis = np.zeros((19, 19), dtype=np.int64)
    dis[0, 1] = dis[1, 0] = 1
    check("[WAG] disconnected graph rejected (hypothesis), though its score is very negative",
          Wagner().score(dis) < 0 and not Wagner().certify(dis))
    # positive controls for the exact certifiers
    # a graph violating the INR inequality must be certified: use small known violators found by brute search
    found = None
    for _ in range(3000):
        n = int(rng.integers(5, 9))
        A = np.triu((rng.random((n, n)) < rng.uniform(0.3, 0.9)).astype(np.int64), 1)
        A = A + A.T
        p, _, m = float_inertia(A)
        if 2 * p > m * (m + 1):  # tiny graphs with m <= 1 negative eigenvalue... check
            found = A
            break
    if found is not None:
        check("[INR] exact certifier agrees with float on a small violating graph", Inertia().certify(found))
    else:
        check("[INR] (no small violator found to test with; skipped)", True)
    # published counterexample (arXiv:2607.22874): two pentagons bridged to adjacent vertices of a square
    E = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 4), (1, 9)]
    for P in (list(range(4, 9)), list(range(9, 14))):
        E += [(P[i], P[(i + 1) % 5]) for i in range(5)]
    cac = np.zeros((14, 14), dtype=np.int64)
    for i, j in E:
        cac[i, j] = cac[j, i] = 1
    check("[LSG] control: published 14-vertex cactus certified (L(G) inertia (9,0,7))",
          LineSignature().certify(cac) and inertia_exact(line_graph_adj(cac).tolist()) == (9, 0, 7))
    # empty graph: n+ = n- = 0 -> slack 0, not a counterexample; edgeless + K2: (1,.,1): 2 <= 2
    check("[INR] K2 and edgeless graphs are not counterexamples",
          not Inertia().certify(np.array([[0, 1], [1, 0]])) and not Inertia().certify(np.zeros((4, 4), np.int64)))
    return res


# ============================================================================ driver

ADDING = """
ADDING A CONJECTURE
  class MyConj(GraphConjecture):
      cid, name, status, source, statement = "MY1", "...", "open", "arXiv:....", "..."
      graph_class = "connected"          # or "any"
      n_values = (10, 12, 14)
      temperature = 0.5                  # typical size of a score change
      def score(self, A):   return <float slack, conjecture says >= 0>
      def certify(self, A): return <EXACT check: hypotheses hold and slack < 0>
  then append MyConj to ALL. Exact helpers available: inertia_exact, eig_count_at_least,
  charpoly_int, sqrt_le, independence_number, matching_number, distance_matrix, line_graph_adj.
"""


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__ + ADDING, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--rounds", type=int, default=0, help="0 = until Ctrl-C")
    ap.add_argument("--only", type=str, default="")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--outdir", type=str, default="battery_out")
    ap.add_argument("--tests-only", action="store_true")
    args = ap.parse_args(argv)
    seed = args.seed if args.seed is not None else int(time.time()) % 2 ** 31
    rng = np.random.default_rng(seed)
    log(f"seed={seed}")

    print("=" * 78 + "\nSANITY CHECKS\n" + "=" * 78)
    results = self_tests(rng)
    for desc, ok, detail in results:
        print(f"  {'PASS' if ok else 'FAIL'}  {desc}" + (f"  ({detail})" if detail else ""))
    if not all(ok for _, ok, _ in results):
        sys.exit("\nsanity checks failed; refusing to search")
    if args.tests_only:
        return

    conjs = [c() for c in ALL]
    if args.only:
        want = {s.strip().upper() for s in args.only.split(",")}
        conjs = [c for c in conjs if c.cid in want]
    print("\nTargets:")
    for c in conjs:
        print(f"  {c.cid:<4} [{c.status}] {c.name}\n       {c.source}")
    rec = Recorder(args.outdir)
    cursor = {c.cid: 0 for c in conjs}
    rnd = 0
    try:
        while args.rounds == 0 or rnd < args.rounds:
            rnd += 1
            for c in conjs:
                n = c.n_values[cursor[c.cid] % len(c.n_values)]
                cursor[c.cid] += 1
                print(f"\n----- round {rnd} | {c.cid} [{c.status}] n={n} -----", flush=True)
                best, _, hits = anneal(c, n, time.time() + args.seconds, rng, rec)
                log(f"[{c.cid}] slot done: n={n} best slack={best:.6g} certified hits={hits}")
                rec.flush()
    except KeyboardInterrupt:
        print("\ninterrupted")
    finally:
        rec.flush()
        print("\n" + "=" * 78)
        for e in rec.new:
            print(f"  NEW CERTIFIED: {e['id']} [{e['status']}] n={e['n']}")
        print(f"  float candidates rejected by exact check: {rec.false_alarms}")
        for cid, d in rec.near.items():
            for k, v in sorted(d.items(), key=lambda kv: int(kv[0].split('=')[1])):
                print(f"  {cid:<4} {k:<6} best slack = {v['score']:.6g}   [{v['status']}]")
        print("=" * 78)


if __name__ == "__main__":
    main()
