#!/usr/bin/env python3
"""
counterexample_hunter.py -- time-boxed, round-robin counterexample search.

Targets (from conjecture_triage.md / the Master Candidate List):

  A5   Caccetta-Haggkvist, triangle case   (High)    tabu search + optional incremental SAT
  A24  Werner rho(4,-1/2) two-copy bound   (High)    Riemannian gradient ascent, multistart
  A6   Manickam-Miklos-Singhi              (Medium)  simulated annealing on integer vectors
  A4   Sidorenko for K_{5,5} minus C_10    (Medium)  Adam on step graphons

Not included, on purpose: A17 (needs Lutz's sphere list + nauty), A31 (needs the exact
level-2 generator set and NANUQ quartet formulas from the paper), A12 (the vincular
pattern notation and indexing must come from the paper). A verify() written from a
guessed definition could report false counterexamples. A28 (Lieb flux) is left out
because it has no exact verifier here, and a finite-lattice win would not disprove a
large-lattice statement anyway.

Contract for every module
  verify(candidate) -> bool   exact arithmetic (int / Fraction); True only if every
                              hypothesis holds AND the conclusion fails.
  loss(candidate)   -> float  heuristic; loss <= 0 means "counterexample" (a small
                              safety margin is built in where the conjecture has
                              equality cases, so float noise cannot trigger it).
  search(seconds, recorder)   the tailored solver; reports improvements to recorder.
  self_test()                 sanity checks; a module that fails any check is disabled.

Output
  COUNTEREXAMPLES_FOUND.json  written immediately (fsync) when loss <= 0 AND verify() is True.
  near_misses.json            best candidate per (conjecture, configuration); merged
                              with any previous file, so repeated runs accumulate.

Requirements: Python 3.9+, numpy.  Optional: python-sat (`pip install python-sat`)
for A5's SAT mode (an UNSAT answer proves no counterexample exists at that n).

Usage
  python counterexample_hunter.py                        # 120 s per target, loop until Ctrl-C
  python counterexample_hunter.py --seconds 60 --rounds 2
  python counterexample_hunter.py --only A5,A24 --seed 7
  python counterexample_hunter.py --tests-only
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import random
import sys
import threading
import time
import traceback
from collections import defaultdict
from fractions import Fraction
from math import comb

import numpy as np

try:  # optional
    from pysat.card import CardEnc, EncType
    from pysat.formula import CNF, IDPool
    from pysat.solvers import Solver as PySatSolver

    HAVE_PYSAT = True
except ImportError:  # pragma: no cover
    HAVE_PYSAT = False

SAT_SOLVER_NAME = "glucose4"  # supports interrupt(); learned clauses persist across slots


# ----------------------------------------------------------------------------- utilities


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def atomic_write_json(path: str, obj) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, default=str)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def to_frac(v) -> Fraction:
    if isinstance(v, bool):
        raise ValueError("bool is not a number here")
    if isinstance(v, (int, Fraction)):
        return Fraction(v)
    if isinstance(v, float):
        if not math.isfinite(v):
            raise ValueError("non-finite")
        return Fraction(v)
    if isinstance(v, str):
        return Fraction(v.strip())
    raise ValueError(f"cannot parse {v!r} as a rational")


def strict_int(v) -> int:
    if isinstance(v, bool) or not isinstance(v, (int, np.integer)):
        raise ValueError(f"expected int, got {v!r}")
    return int(v)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ----------------------------------------------------------------------------- recorder


class Recorder:
    """Owns the two JSON files. Searches call offer() whenever their best loss improves."""

    FLUSH_EVERY = 5.0
    PROGRESS_EVERY = 5.0

    def __init__(self, outdir: str):
        os.makedirs(outdir, exist_ok=True)
        self.ce_path = os.path.join(outdir, "COUNTEREXAMPLES_FOUND.json")
        self.nm_path = os.path.join(outdir, "near_misses.json")
        self.found = self._load(self.ce_path, [])
        self.near = self._load(self.nm_path, {})
        self.pending = {}  # (cid, config) -> (loss, builder, meta)
        self.false_alarms = defaultdict(int)
        self.new_found = 0
        self._last_flush = time.time()
        self._last_progress = {}

    @staticmethod
    def _load(path, default):
        try:
            with open(path) as f:
                data = json.load(f)
            return data if isinstance(data, type(default)) else default
        except (FileNotFoundError, json.JSONDecodeError):
            return default

    def _stored_loss(self, cid, config):
        entry = self.near.get(cid, {}).get(config)
        if isinstance(entry, dict) and isinstance(entry.get("loss"), (int, float)):
            return float(entry["loss"])
        return math.inf

    def best_loss(self, cid, config):
        p = self.pending.get((cid, config))
        return min(p[0] if p else math.inf, self._stored_loss(cid, config))

    def offer(self, conj, config, loss, builder, meta=None) -> bool:
        """builder() -> JSON-serialisable candidate (built lazily). Returns True iff a
        verified counterexample was saved."""
        loss = float(loss)
        if loss <= 0:
            cand = builder()
            try:
                ok = conj.verify(cand) is True
            except Exception:
                ok = False
                traceback.print_exc()
            if ok:
                self._save_counterexample(conj, config, loss, cand, meta)
                return True
            self.false_alarms[conj.cid] += 1
            log(f"[{conj.cid}] loss {loss:.3e} <= 0 but exact verify() rejected it "
                f"(float artefact #{self.false_alarms[conj.cid]}); stored as flagged near-miss")
            self._write_near(conj.cid, config + " #verify_failed", loss, cand,
                             dict(meta or {}, verify_failed=True))
            return False
        if loss < self.best_loss(conj.cid, config):
            self.pending[(conj.cid, config)] = (loss, builder, meta)
        self.maybe_flush()
        return False

    def note_status(self, cid, config, status: str) -> None:
        self.near.setdefault(cid, {}).setdefault(config, {})["status"] = status
        self.near[cid][config]["status_at"] = now_iso()
        atomic_write_json(self.nm_path, self.near)

    def _write_near(self, cid, config, loss, cand, meta):
        entry = self.near.setdefault(cid, {}).get(config, {})
        entry.update({"loss": loss, "candidate": cand, "meta": meta or {}, "updated": now_iso()})
        self.near[cid][config] = entry
        atomic_write_json(self.nm_path, self.near)

    def flush(self) -> None:
        for (cid, config), (loss, builder, meta) in list(self.pending.items()):
            if loss < self._stored_loss(cid, config):
                try:
                    cand = builder()
                except Exception:
                    traceback.print_exc()
                    continue
                entry = self.near.setdefault(cid, {}).get(config, {})
                entry.update({"loss": loss, "candidate": cand, "meta": meta or {}, "updated": now_iso()})
                self.near[cid][config] = entry
        self.pending.clear()
        atomic_write_json(self.nm_path, self.near)
        self._last_flush = time.time()

    def maybe_flush(self) -> None:
        if time.time() - self._last_flush > self.FLUSH_EVERY:
            self.flush()

    def progress(self, cid, msg, force=False) -> None:
        t = time.time()
        if force or t - self._last_progress.get(cid, 0) > self.PROGRESS_EVERY:
            self._last_progress[cid] = t
            log(f"[{cid}] {msg}")

    def _save_counterexample(self, conj, config, loss, cand, meta):
        entry = {
            "id": conj.cid,
            "conjecture": conj.name,
            "statement": conj.statement,
            "config": config,
            "found_at": now_iso(),
            "loss": loss,
            "verified_exactly": True,
            "candidate": cand,
            "meta": meta or {},
        }
        self.found.append(entry)
        atomic_write_json(self.ce_path, self.found)
        self.new_found += 1
        bar = "!" * 78
        print(f"\n{bar}\n  VERIFIED COUNTEREXAMPLE: {conj.cid} {conj.name} [{config}]\n"
              f"  saved to {self.ce_path}\n  Re-check it independently before believing it.\n{bar}\n",
              flush=True)
        self._write_near(conj.cid, config, loss, cand, dict(meta or {}, verified=True))


# ----------------------------------------------------------------------------- base class


class Conjecture:
    cid = "?"
    name = "?"
    statement = "?"

    def __init__(self, seed: int):
        self.rng = np.random.default_rng(seed)
        self.pyrng = random.Random(seed)

    def verify(self, cand) -> bool:
        raise NotImplementedError

    def loss(self, cand) -> float:
        raise NotImplementedError

    def search(self, time_limit: float, rec: Recorder) -> None:
        raise NotImplementedError

    def self_test(self):
        """Return a list of (description, passed: bool, detail: str)."""
        raise NotImplementedError


# ============================================================================ A5
# Caccetta-Haggkvist, triangle case


class CaccettaHaggkvistTriangle(Conjecture):
    cid = "A5"
    name = "Caccetta-Haggkvist (triangle case)"
    statement = ("Every simple digraph on n vertices with minimum outdegree >= n/3 has a directed "
                 "cycle of length <= 3. Counterexample: min outdegree >= n/3, no directed 2-cycle, "
                 "no directed 3-cycle.")

    HKN_NUM, HKN_DEN = 3465, 10000  # Hladky-Kral'-Norin: outdeg >= 0.3465 n forces a triangle

    def __init__(self, seed, use_sat=True, n_values=None, sat_share=0.5):
        super().__init__(seed)
        self.sat_share = sat_share
        self.n_values = n_values or [n for n in range(16, 33) if self.is_open_case(n)]
        self.use_sat = use_sat and HAVE_PYSAT
        self._cursor = 0
        self._sat = {}
        self.settled = {}

    @staticmethod
    def r_of(n):
        return -(-n // 3)

    @classmethod
    def is_open_case(cls, n):
        """Exactly-r-out-regular digraphs suffice (deleting arcs never creates cycles).
        Skip n already covered by theorems: r <= 5 (Hoang-Reed etc.), r >= 0.3465 n (HKN)."""
        r = cls.r_of(n)
        if r <= 5:
            return False
        if cls.HKN_DEN * r >= cls.HKN_NUM * n:
            return False
        return True

    # ---- exact verification

    @staticmethod
    def _parse(cand):
        n = strict_int(cand["n"])
        out = cand["out"]
        if n < 1 or len(out) != n:
            raise ValueError("bad n / out length")
        sets = []
        for v, row in enumerate(out):
            s = set()
            for u in row:
                u = strict_int(u)
                if not 0 <= u < n or u == v or u in s:
                    raise ValueError("loop, duplicate arc or vertex out of range")
                s.add(u)
            sets.append(s)
        return n, sets

    @staticmethod
    def _has_cycle_at_most(n, sets, cap):
        """BFS from every vertex; True iff a directed cycle of length <= cap exists."""
        for s in range(n):
            dist = {s: 0}
            frontier = [s]
            for depth in range(1, cap):
                nxt = []
                for x in frontier:
                    for y in sets[x]:
                        if y not in dist:
                            dist[y] = depth
                            nxt.append(y)
                frontier = nxt
            for u, du in dist.items():
                if s in sets[u] and du + 1 <= cap:
                    return True
        return False

    def verify_general(self, cand, r, cap=3) -> bool:
        """True iff min outdegree >= r and no directed cycle of length <= cap."""
        try:
            n, sets = self._parse(cand)
        except (ValueError, KeyError, TypeError):
            return False
        if any(len(s) < r for s in sets):
            return False
        return not self._has_cycle_at_most(n, sets, cap)

    def verify(self, cand) -> bool:
        try:
            n, sets = self._parse(cand)
        except (ValueError, KeyError, TypeError):
            return False
        if any(3 * len(s) < n for s in sets):  # hypothesis: outdeg >= n/3, exact
            return False
        return not self._has_cycle_at_most(n, sets, 3)

    # ---- heuristic loss

    @staticmethod
    def _short_cycles(A):
        A2 = A @ A
        return int(np.trace(A2)) // 2 + int(np.sum(A2 * A.T)) // 3, A2

    def loss(self, cand, r=None) -> float:
        try:
            n, sets = self._parse(cand)
        except (ValueError, KeyError, TypeError):
            return 1e9
        r = self.r_of(n) if r is None else r
        A = np.zeros((n, n), dtype=np.int64)
        for v, s in enumerate(sets):
            A[v, list(s)] = 1
        cyc, _ = self._short_cycles(A)
        deficit = sum(max(0, r - len(s)) for s in sets)
        return float(cyc + deficit)

    @staticmethod
    def _cand_from_matrix(A):
        n = A.shape[0]
        return {"n": int(n), "out": [[int(u) for u in np.flatnonzero(A[v])] for v in range(n)]}

    # ---- tabu search over exactly-r-out-regular digraphs

    def _random_out(self, n, r):
        A = np.zeros((n, n), dtype=np.int64)
        for v in range(n):
            others = np.array([u for u in range(n) if u != v])
            A[v, self.rng.choice(others, size=r, replace=False)] = 1
        return A

    def _tabu(self, n, r, deadline, rec=None, config=None, check_delta=False):
        """Minimise #2-cycles + #3-cycles. Move: replace one out-arc v->u by v->w.
        Exact delta = C[w,v] - C[u,v], where C = A + A^2 (cycles through the new / old arc).
        Returns (best_loss, best_matrix, iterations, delta_mismatches)."""
        rng = self.rng
        eye = np.eye(n, dtype=bool)
        ar = np.arange(n)
        best_overall, best_A = math.inf, None
        it = mismatches = 0
        stall_limit = 40 * n
        while time.time() < deadline:
            A = self._random_out(n, r)
            tabu = np.zeros((n, n), dtype=np.int64)
            cur, A2 = self._short_cycles(A)
            best_run, stall = cur, 0
            while stall < stall_limit:
                it += 1
                if (it & 63) == 0 and time.time() >= deadline:
                    break
                Ct = (A + A2).T.astype(float)  # Ct[v,u] = A[u,v] + A2[u,v]
                remv = np.where(A == 1, Ct + 0.5 * rng.random((n, n)), -np.inf)
                u_sel = remv.argmax(1)
                rem = Ct[ar, u_sel]
                addable = (A == 0) & ~eye
                noise = 0.5 * rng.random((n, n))
                add_all_m = np.where(addable, Ct + noise, np.inf)
                add_nt_m = np.where(addable & (tabu <= it), Ct + noise, np.inf)
                w_all, w_nt = add_all_m.argmin(1), add_nt_m.argmin(1)
                d_all = Ct[ar, w_all] - rem
                d_nt = np.where(np.isfinite(add_nt_m[ar, w_nt]), Ct[ar, w_nt] - rem, np.inf)
                aspire = cur + d_all < best_run
                delta = np.where(aspire, d_all, d_nt)
                w_sel = np.where(aspire, w_all, w_nt)
                if not np.isfinite(delta).any():
                    break
                v = int(np.argmin(delta + 0.1 * rng.random(n)))
                u, w = int(u_sel[v]), int(w_sel[v])
                predicted = cur + int(round(delta[v]))
                A[v, u] = 0
                A[v, w] = 1
                tabu[v, u] = it + int(rng.integers(3, 4 + n // 2))
                cur, A2 = self._short_cycles(A)
                if check_delta and cur != predicted:
                    mismatches += 1
                if cur < best_run:
                    best_run, stall = cur, 0
                else:
                    stall += 1
                if cur < best_overall:
                    best_overall, best_A = cur, A.copy()
                    if rec is not None:
                        snap = A.copy()
                        rec.offer(self, config, float(cur), lambda s=snap: self._cand_from_matrix(s),
                                  {"method": "tabu", "n": n, "r": r, "short_cycles": int(cur)})
                if cur == 0:
                    if rec is not None and best_overall == 0:
                        # offer() above already verified + saved it; restart to look for more
                        pass
                    break
                if rec is not None:
                    rec.progress(self.cid, f"tabu n={n} r={r} it={it} current={cur} "
                                           f"best={best_overall} (short cycles)")
        return best_overall, best_A, it, mismatches

    # ---- SAT (python-sat), incremental across slots

    @staticmethod
    def _sat_build(n, r):
        pool = IDPool()

        def x(i, j):
            return pool.id(("x", i, j))

        cnf = CNF()
        for i in range(n):
            for j in range(i + 1, n):
                cnf.append([-x(i, j), -x(j, i)])  # no 2-cycles (also creates every x id)
        for i in range(n):
            for j in range(i + 1, n):
                for k in range(i + 1, n):
                    if j != k:
                        cnf.append([-x(i, j), -x(j, k), -x(k, i)])  # no 3-cycle i->j->k->i, i minimal
        for i in range(n):
            lits = [x(i, j) for j in range(n) if j != i]
            cnf.extend(CardEnc.atleast(lits=lits, bound=r, vpool=pool, encoding=EncType.seqcounter).clauses)
        for j in range(1, r + 1):  # WLOG {1..r} is contained in N+(0)
            cnf.append([x(0, j)])
        return cnf, x

    def _sat_run(self, n, r, budget):
        """Returns ('SAT', cand) / ('UNSAT', None) / ('UNKNOWN', None)."""
        st = self._sat.get((n, r))
        if st is None:
            cnf, x = self._sat_build(n, r)
            st = {"solver": PySatSolver(name=SAT_SOLVER_NAME, bootstrap_with=cnf.clauses), "x": x, "spent": 0.0}
            self._sat[(n, r)] = st
        solver = st["solver"]
        timer = threading.Timer(max(0.05, budget), solver.interrupt)
        t0 = time.time()
        timer.start()
        try:
            res = solver.solve_limited(expect_interrupt=True)
        finally:
            timer.cancel()
            solver.clear_interrupt()
        st["spent"] += time.time() - t0
        if res is True:
            pos = {l for l in solver.get_model() if l > 0}
            out = [[j for j in range(n) if j != i and st["x"](i, j) in pos] for i in range(n)]
            return "SAT", {"n": n, "out": out}
        if res is False:
            solver.delete()
            del self._sat[(n, r)]
            return "UNSAT", None
        return "UNKNOWN", None

    # ---- search driver

    def search(self, time_limit, rec):
        t_end = time.time() + time_limit
        open_ns = [n for n in self.n_values if n not in self.settled]
        if not open_ns:
            rec.progress(self.cid, "every configured n is settled; nothing to do", force=True)
            return
        n = open_ns[self._cursor % len(open_ns)]
        self._cursor += 1
        r = self.r_of(n)
        config = f"n={n}"
        rec.progress(self.cid, f"slot: n={n}, r=ceil(n/3)={r}; open n list = {open_ns}"
                               f"{' (SAT on)' if self.use_sat else ''}", force=True)
        if self.use_sat:
            status, cand = self._sat_run(n, r, self.sat_share * time_limit)
            spent = self._sat.get((n, r), {}).get("spent", 0.0)
            if status == "SAT":
                rec.offer(self, config, self.loss(cand), lambda: cand, {"method": "SAT", "n": n, "r": r})
            elif status == "UNSAT":
                self.settled[n] = "UNSAT"
                msg = (f"SAT solver: UNSAT -> no digraph on {n} vertices with min outdegree >= {r} "
                       f"and no 2/3-cycles. The conjecture holds at n={n}.")
                rec.note_status(self.cid, config, msg)
                rec.progress(self.cid, msg, force=True)
            else:
                rec.progress(self.cid, f"SAT n={n}: undecided after {spent:.0f}s total "
                                       f"(solver state kept for the next round)", force=True)
        best, _, iters, _ = self._tabu(n, r, t_end, rec, config)
        rec.progress(self.cid, f"slot done: n={n} tabu iterations={iters}, best #short cycles={best}", force=True)

    # ---- sanity tests

    def self_test(self):
        res = []
        # 1. proven region: random 4-out digraphs on 12 vertices (r=4 <= 5 is a theorem)
        bad = sum(self.verify(self._cand_from_matrix(self._random_out(12, 4))) for _ in range(300))
        res.append(("verify rejects 300 random 4-out digraphs on n=12 (theorem r<=5)", bad == 0, f"{bad} accepted"))
        # 2. vertex-transitive (Hamidoune): random circulants at n=18, r=6
        bad = 0
        for _ in range(300):
            S = self.pyrng.sample(range(1, 18), 6)
            bad += self.verify({"n": 18, "out": [[(v + s) % 18 for s in S] for v in range(18)]})
        res.append(("verify rejects 300 random circulants on n=18, r=6 (Hamidoune)", bad == 0, f"{bad} accepted"))
        # 3. hypothesis check: a DAG has no cycles at all but fails the outdegree hypothesis
        dag = {"n": 9, "out": [list(range(v + 1, 9)) for v in range(9)]}
        res.append(("verify rejects a transitive tournament (no cycles, outdegree hypothesis fails)",
                    self.verify(dag) is False, ""))
        # 4. malformed input
        res.append(("verify rejects loops / duplicate arcs",
                    not self.verify({"n": 3, "out": [[0, 1], [2], [0]]})
                    and not self.verify({"n": 3, "out": [[1, 1], [2], [0]]}), ""))
        # 5. positive control: circulant {1,2,3} on Z_12 has girth 4 and outdegree 3 = n/4
        circ = {"n": 12, "out": [[(v + s) % 12 for s in (1, 2, 3)] for v in range(12)]}
        res.append(("control: circulant Z12{1,2,3} accepted by relaxed check (r=3, no cycle <= 3)",
                    self.verify_general(circ, r=3, cap=3) and not self.verify(circ), ""))
        # 6. loss/verify agreement
        ok = self.loss(circ, r=3) == 0 and self.loss(circ) > 0 and all(
            (self.loss(c) <= 0) == self.verify(c)
            for c in (self._cand_from_matrix(self._random_out(18, 6)) for _ in range(50)))
        res.append(("loss <= 0 exactly when verify() is True (spot checks)", ok, ""))
        # 7. tabu delta formula exact; tabu in proven region never reaches 0
        best, _, _, mism = self._tabu(12, 4, time.time() + 1.5, check_delta=True)
        res.append(("tabu: predicted move delta == recomputed loss", mism == 0, f"{mism} mismatches"))
        res.append(("tabu on n=12, r=4 (proven) never reaches loss 0", best > 0, f"best={best}"))
        # 8. tabu positive control: should find the relaxed object (r=3 on 12 vertices)
        best, A, _, _ = self._tabu(12, 3, time.time() + 3.0)
        ok = best == 0 and self.verify_general(self._cand_from_matrix(A), r=3)
        res.append(("control: tabu finds a 3-out digraph on 12 vertices with girth >= 4", ok, f"best={best}"))
        # 9. SAT encoding (if available): (9,3) UNSAT by theorem; (12,3) SAT
        if self.use_sat:
            s1, _ = self._sat_run(9, 3, 20)
            s2, cand = self._sat_run(12, 3, 20)
            ok = s1 == "UNSAT" and s2 == "SAT" and self.verify_general(cand, r=3)
            res.append(("SAT encoding: (n=9,r=3) UNSAT and (n=12,r=3) SAT with a valid model", ok, f"{s1}, {s2}"))
            self._sat.clear()
        return res


# ============================================================================ A24
# Werner rho(4, -1/2) two-copy inequality


class WernerTwoCopy(Conjecture):
    cid = "A24"
    name = "Werner rho(4,-1/2) two-copy undistillability inequality"
    statement = ("Traceless A,B in C^{4x4} with ||A||_F^2+||B||_F^2 = 1/4; s1>=s2 the top singular values "
                 "of M = A(x)I + I(x)B. Conjecture: s1^2+s2^2 <= 1/2. Homogenised (used here): "
                 "rho = (s1^2+s2^2) / (2(||A||^2+||B||^2)) <= 1.")
    MARGIN = 1e-10
    I4 = np.eye(4)

    # ---- float core

    @classmethod
    def _M(cls, A, B):
        return np.kron(A, cls.I4) + np.kron(cls.I4, B)

    @classmethod
    def _rho(cls, A, B):
        s = np.linalg.svd(cls._M(A, B), compute_uv=False)
        n2 = float(np.sum(np.abs(A) ** 2) + np.sum(np.abs(B) ** 2))
        return float((s[0] ** 2 + s[1] ** 2) / (2 * n2))

    @classmethod
    def _f_grad(cls, A, B):
        """f = s1^2 + s2^2 and its gradient w.r.t. A, B (real inner product Re tr X^H Y)."""
        U, s, Vh = np.linalg.svd(cls._M(A, B))
        f = s[0] ** 2 + s[1] ** 2
        GM = 2 * (s[0] * np.outer(U[:, 0], Vh[0]) + s[1] * np.outer(U[:, 1], Vh[1]))
        G4 = GM.reshape(4, 4, 4, 4)
        return f, np.einsum("ibjb->ij", G4), np.einsum("aiaj->ij", G4)

    @staticmethod
    def _traceless(X):
        return X - np.trace(X) / 4 * np.eye(4)

    @staticmethod
    def _normalise(A, B):
        n = math.sqrt(float(np.sum(np.abs(A) ** 2) + np.sum(np.abs(B) ** 2)))
        return A / (2 * n), B / (2 * n)  # ||A||^2+||B||^2 = 1/4

    # ---- exact arithmetic on Gaussian rationals (tuples of Fractions)

    @staticmethod
    def _parse_mat(m):
        if len(m) != 4 or any(len(row) != 4 for row in m):
            raise ValueError("need 4x4")
        return [[(to_frac(e[0]), to_frac(e[1])) for e in row] for row in m]

    @staticmethod
    def _cmul(x, y):
        return (x[0] * y[0] - x[1] * y[1], x[0] * y[1] + x[1] * y[0])

    @classmethod
    def _inner(cls, x, y):  # sum conj(x_i) y_i
        re = im = Fraction(0)
        for (a, b), (c, d) in zip(x, y):
            re += a * c + b * d
            im += a * d - b * c
        return re, im

    @classmethod
    def _apply_M(cls, A, B, v):
        out = []
        for a in range(4):
            for b in range(4):
                re = im = Fraction(0)
                for k in range(4):
                    p = cls._cmul(A[a][k], v[k * 4 + b])
                    q = cls._cmul(B[b][k], v[a * 4 + k])
                    re += p[0] + q[0]
                    im += p[1] + q[1]
                out.append((re, im))
        return out

    @classmethod
    def _kyfan_lower_bound(cls, A, B, V):
        """Exact lower bound on lambda1+lambda2 of M^H M via Ky Fan:
        lambda1+lambda2 >= tr(G^{-1} W), G = V^H V, W = (MV)^H (MV), for any rank-2 frame V."""
        v1, v2 = V
        g11, g22 = cls._inner(v1, v1)[0], cls._inner(v2, v2)[0]
        g12 = cls._inner(v1, v2)
        m1, m2 = cls._apply_M(A, B, v1), cls._apply_M(A, B, v2)
        w11, w22 = cls._inner(m1, m1)[0], cls._inner(m2, m2)[0]
        w12 = cls._inner(m1, m2)
        det = g11 * g22 - (g12[0] ** 2 + g12[1] ** 2)
        if det <= 0:
            return None
        re_g12_conj_w12 = g12[0] * w12[0] + g12[1] * w12[1]
        return (g22 * w11 + g11 * w22 - 2 * re_g12_conj_w12) / det

    @classmethod
    def _frame_from_floats(cls, A, B):
        Af = np.array([[complex(float(e[0]), float(e[1])) for e in row] for row in A])
        Bf = np.array([[complex(float(e[0]), float(e[1])) for e in row] for row in B])
        _, _, Vh = np.linalg.svd(cls._M(Af, Bf))
        V = Vh[:2].conj()
        lim = 10 ** 12
        return [[(Fraction(float(z.real)).limit_denominator(lim), Fraction(float(z.imag)).limit_denominator(lim))
                 for z in V[i]] for i in range(2)]

    @classmethod
    def certified_ratio_lb(cls, A, B, frame=None):
        """Exact rational lower bound on rho (no trace check). None if no certificate."""
        n2 = sum(e[0] ** 2 + e[1] ** 2 for M in (A, B) for row in M for e in row)
        if n2 == 0:
            return None
        V = frame if frame is not None else cls._frame_from_floats(A, B)
        lb = cls._kyfan_lower_bound(A, B, V)
        return None if lb is None else lb / (2 * n2)

    def verify(self, cand) -> bool:
        try:
            A = self._parse_mat(cand["A"])
            B = self._parse_mat(cand["B"])
            for M in (A, B):
                if sum(M[i][i][0] for i in range(4)) != 0 or sum(M[i][i][1] for i in range(4)) != 0:
                    return False  # hypothesis: traceless, exactly
            frame = None
            if cand.get("frame") is not None:
                frame = [[(to_frac(e[0]), to_frac(e[1])) for e in vec] for vec in cand["frame"]]
                if len(frame) != 2 or any(len(v) != 16 for v in frame):
                    return False
            lb = self.certified_ratio_lb(A, B, frame)
        except (ValueError, KeyError, TypeError, ZeroDivisionError):
            return False
        return lb is not None and lb > 1  # strict: rho > 1 proven by an exact lower bound

    def loss(self, cand) -> float:
        try:
            A = self._parse_mat(cand["A"])
            B = self._parse_mat(cand["B"])
        except (ValueError, KeyError, TypeError):
            return 1e9
        penalty = 0.0
        for M in (A, B):
            if sum(M[i][i][0] for i in range(4)) != 0 or sum(M[i][i][1] for i in range(4)) != 0:
                penalty = 1.0
        Af = np.array([[complex(float(e[0]), float(e[1])) for e in row] for row in A])
        Bf = np.array([[complex(float(e[0]), float(e[1])) for e in row] for row in B])
        return 1.0 - self._rho(Af, Bf) + self.MARGIN + penalty

    @staticmethod
    def _cand(A, B):
        """Rationalise, then make the traces exactly zero in exact arithmetic."""
        lim = 10 ** 12
        out = {}
        for name, M in (("A", A), ("B", B)):
            q = [[[Fraction(float(M[i, j].real)).limit_denominator(lim),
                   Fraction(float(M[i, j].imag)).limit_denominator(lim)] for j in range(4)] for i in range(4)]
            tr_re = sum(q[i][i][0] for i in range(4))
            tr_im = sum(q[i][i][1] for i in range(4))
            for i in range(4):
                q[i][i][0] -= tr_re / 4
                q[i][i][1] -= tr_im / 4
            out[name] = [[[str(e[0]), str(e[1])] for e in row] for row in q]
        return out

    # ---- search: Riemannian gradient ascent on the sphere of traceless pairs

    def _seed(self):
        rng = self.rng
        g = lambda: rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))  # noqa: E731
        kind = int(rng.integers(5))
        if kind == 0:
            A, B = g(), g()
        elif kind == 1:  # nilpotent + noise (the equality cases are non-normal)
            eps = 10 ** rng.uniform(-3, -0.5)
            A, B = np.triu(g(), 1) + eps * g(), np.triu(g(), 1) + eps * g()
        elif kind == 2:  # Jordan-like block + random partner
            J = np.diag(np.ones(3), 1) * rng.uniform(0.5, 2)
            A, B = J + 0.1 * g(), rng.uniform(0, 1) * g()
        elif kind == 3:
            A = np.triu(g(), 1) + 0.05 * g()
            B = A.T.copy() if rng.random() < 0.5 else -A.conj()
        else:
            A, B = g(), np.zeros((4, 4), complex) + 0.01 * g()
        return self._normalise(self._traceless(A), self._traceless(B))

    def _ascend(self, A, B, deadline, max_iter=600):
        eta = 0.05
        f, GA, GB = self._f_grad(A, B)
        for _ in range(max_iter):
            if time.time() >= deadline or eta < 1e-9:
                break
            gA, gB = self._traceless(GA), self._traceless(GB)
            c = (np.vdot(A, gA).real + np.vdot(B, gB).real) / (np.vdot(A, A).real + np.vdot(B, B).real)
            gA, gB = gA - c * A, gB - c * B  # tangent to the sphere
            nA, nB = self._normalise(self._traceless(A + eta * gA), self._traceless(B + eta * gB))
            f_new, GA_new, GB_new = self._f_grad(nA, nB)
            if f_new >= f:
                A, B, f, GA, GB = nA, nB, f_new, GA_new, GB_new
                eta *= 1.3
            else:
                eta *= 0.5
        return A, B, f / 0.5  # rho, since ||A||^2+||B||^2 = 1/4

    def search(self, time_limit, rec):
        t_end = time.time() + time_limit
        config = "d=4"
        best = -math.inf
        starts = 0
        while time.time() < t_end:
            A, B = self._seed()
            A, B, rho = self._ascend(A, B, t_end)
            starts += 1
            loss = 1.0 - rho + self.MARGIN
            if rho > best:
                best = rho
                a, b = A.copy(), B.copy()
                normal = bool(np.allclose(a @ a.conj().T, a.conj().T @ a, atol=1e-6)
                              and np.allclose(b @ b.conj().T, b.conj().T @ b, atol=1e-6))
                rec.offer(self, config, loss, lambda a=a, b=b: self._cand(a, b),
                          {"rho_float": rho, "both_normal": normal, "start": starts})
            if loss <= 0:
                rec.offer(self, config, loss, lambda a=A.copy(), b=B.copy(): self._cand(a, b), {"rho_float": rho})
            rec.progress(self.cid, f"starts={starts} best rho={best:.12f} (conjecture: rho <= 1; "
                                   f"rho = 1 is attained by nilpotent pairs)")
        rec.progress(self.cid, f"slot done: {starts} multistarts, best rho={best:.12f}", force=True)

    # ---- sanity tests

    def self_test(self):
        res = []
        Z = [["0", "0"]] * 4
        zero = [list(r) for r in [Z] * 4]
        E12 = [[["1" if (i, j) == (0, 1) else "0", "0"] for j in range(4)] for i in range(4)]
        c1 = {"A": E12, "B": [[["0", "0"] for _ in range(4)] for _ in range(4)]}
        res.append(("verify rejects the equality case A=E12, B=0 (rho exactly 1)",
                    self.verify(c1) is False and self.loss(c1) > 0, ""))
        A = self._parse_mat(E12)
        lb = self.certified_ratio_lb(A, self._parse_mat(zero))
        res.append(("control: exact certificate proves rho >= 0.999999 for E12 (machinery works)",
                    lb is not None and lb >= Fraction(999999, 1000000), f"lb={float(lb) if lb else None}"))
        c2 = {"A": E12, "B": E12}
        res.append(("verify rejects A=B=E12", self.verify(c2) is False, f"rho={1 - self.loss(c2) + self.MARGIN:.6f}"))
        # hypothesis check: non-traceless pair with rho = 5/4 must be rejected
        D = [[["1" if i == j == 0 else "0", "0"] for j in range(4)] for i in range(4)]
        Dq = self._parse_mat(D)
        lbD = self.certified_ratio_lb(Dq, Dq)
        res.append(("verify rejects non-traceless A=B=diag(1,0,0,0) although rho=5/4",
                    self.verify({"A": D, "B": D}) is False and lbD is not None and lbD > 1,
                    f"certified rho >= {float(lbD) if lbD else None}"))
        # random normal (Hermitian) pairs: proved case
        bad = 0
        for _ in range(100):
            H1 = self.rng.normal(size=(4, 4)) + 1j * self.rng.normal(size=(4, 4))
            H2 = self.rng.normal(size=(4, 4)) + 1j * self.rng.normal(size=(4, 4))
            a, b = self._normalise(self._traceless(H1 + H1.conj().T), self._traceless(H2 + H2.conj().T))
            bad += self.verify(self._cand(a, b))
        res.append(("verify rejects 100 random Hermitian traceless pairs (proved case)", bad == 0, f"{bad} accepted"))
        # random general pairs; also: exact bound agrees with float rho
        bad, worst = 0, 0.0
        for _ in range(100):
            a, b = self._seed()
            cand = self._cand(a, b)
            bad += self.verify(cand)
            lb = self.certified_ratio_lb(self._parse_mat(cand["A"]), self._parse_mat(cand["B"]))
            worst = max(worst, abs(float(lb) - self._rho(a, b)))
        res.append(("verify rejects 100 random/seeded pairs", bad == 0, f"{bad} accepted"))
        res.append(("exact Ky Fan bound matches float rho (|diff| < 1e-9)", worst < 1e-9, f"max diff {worst:.2e}"))
        # gradient check (directional finite difference)
        a, b = self._seed()
        da, db = self._traceless(self.rng.normal(size=(4, 4)) + 0j), self._traceless(self.rng.normal(size=(4, 4)) + 0j)
        f0, GA, GB = self._f_grad(a, b)
        h = 1e-6
        fd = (self._f_grad(a + h * da, b + h * db)[0] - self._f_grad(a - h * da, b - h * db)[0]) / (2 * h)
        an = np.vdot(GA, da).real + np.vdot(GB, db).real
        res.append(("analytic singular-value gradient matches finite differences",
                    abs(fd - an) < 1e-4 * max(1, abs(an)), f"fd={fd:.6f} analytic={an:.6f}"))
        return res


# ============================================================================ A6
# Manickam-Miklos-Singhi


class ManickamMiklosSinghi(Conjecture):
    cid = "A6"
    name = "Manickam-Miklos-Singhi"
    statement = ("For n >= 4k and reals x_1..x_n with sum >= 0, at least C(n-1,k-1) of the k-subsets have "
                 "nonnegative sum. Counterexample: sum >= 0 and fewer than C(n-1,k-1) nonnegative k-sums.")
    COMB_LIMIT = 250_000

    def __init__(self, seed, configs=None):
        super().__init__(seed)
        self.configs = configs or self.open_configs()
        self._cursor = 0
        self._tables = {}

    @staticmethod
    def is_open_case(n, k):
        # proved: k <= 3, k | n, n >= 8k^2 (Chowdhury-Sarkis-Shahriari). Hartke-Stolee (2014) checked
        # some small cases by LP -- consult it and skip those (n,k) if you have the list.
        return k >= 4 and 4 * k <= n < 8 * k * k and n % k != 0

    @classmethod
    def open_configs(cls):
        out = [(n, k) for k in range(4, 8) for n in range(4 * k, 8 * k * k)
               if cls.is_open_case(n, k) and comb(n, k) <= cls.COMB_LIMIT]
        out.sort(key=lambda t: (t[0] - 4 * t[1], t[1]))
        return out

    # ---- exact

    @staticmethod
    def _parse(cand):
        n, k = strict_int(cand["n"]), strict_int(cand["k"])
        x = [to_frac(v) for v in cand["x"]]
        if len(x) != n or not 1 <= k <= n:
            raise ValueError("bad sizes")
        return n, k, x

    @staticmethod
    def _to_ints(x):
        L = 1
        for q in x:
            L = L * q.denominator // math.gcd(L, q.denominator)
        return [int(q * L) for q in x]

    def verify(self, cand) -> bool:
        try:
            n, k, x = self._parse(cand)
        except (ValueError, KeyError, TypeError, ZeroDivisionError):
            return False
        if n < 4 * k or sum(x) < 0:
            return False
        xi = self._to_ints(x)
        thr = comb(n - 1, k - 1)
        count = 0
        for S in itertools.combinations(xi, k):
            if sum(S) >= 0:
                count += 1
                if count >= thr:
                    return False
        return count < thr

    # ---- loss

    def _table(self, n, k):
        key = (n, k)
        if key not in self._tables:
            combos = np.array(list(itertools.combinations(range(n), k)), dtype=np.int64)
            memT = np.zeros((n, len(combos)), dtype=np.int64)
            for j in range(k):
                memT[combos[:, j], np.arange(len(combos))] = 1
            self._tables[key] = memT
        return self._tables[key]

    @staticmethod
    def _loss_from_sums(sums, x, k, thr):
        """count - thr + soft, soft in [1/2, 1). loss <= 0 iff count <= thr - 1."""
        nonneg = sums >= 0
        count = int(nonneg.sum())
        scale = k * int(np.max(np.abs(x))) + 1
        m = float(sums[nonneg].sum()) / (scale * len(sums))
        return count - thr + (1 + m) / (2 + m), count

    def loss(self, cand) -> float:
        try:
            n, k, x = self._parse(cand)
        except (ValueError, KeyError, TypeError):
            return 1e9
        xi = np.array(self._to_ints(x), dtype=object)
        if max(abs(int(v)) for v in xi) * k < 2 ** 62:
            xi = xi.astype(np.int64)
        sums = xi @ self._table(n, k)
        L, count = self._loss_from_sums(np.asarray(sums), xi, k, comb(n - 1, k - 1))
        s = int(sum(int(v) for v in xi))
        if s < 0:  # hypothesis violated
            return max(L, 0) + 1.0 + (-s) / (k * int(np.max(np.abs(xi))) + 1)
        return L

    # ---- simulated annealing with sum(x) = 0 fixed

    def _init_vector(self, n, R):
        pr = self.pyrng
        kind = pr.randrange(3)
        if kind == 0:  # near the extremal configuration (n-1, -1, ..., -1), scaled
            c = max(1, R // (2 * n))
            x = [-c] * n
            x[0] = c * (n - 1)
        elif kind == 1:  # t equal positives, the rest equal negatives, sum 0
            t = pr.randint(1, max(1, n // 4))
            p, q = n - t, t
            g = math.gcd(p, q)
            p, q = p // g, q // g
            c = max(1, R // (2 * max(p, q)))
            x = [c * p] * t + [-c * q] * (n - t)
        else:  # random
            x = [pr.randint(-R // 4, R // 4) for _ in range(n)]
            x[-1] -= sum(x)
            if abs(x[-1]) > R:
                x = [0] * n
        for _ in range(pr.randint(0, 3 * n)):  # sum-preserving jitter
            i, j = pr.randrange(n), pr.randrange(n)
            if i != j and abs(x[i] + 1) <= R and abs(x[j] - 1) <= R:
                x[i] += 1
                x[j] -= 1
        return np.array(x, dtype=np.int64)

    def _anneal(self, n, k, deadline, rec=None, config=None):
        pr = self.pyrng
        memT = self._table(n, k)
        thr = comb(n - 1, k - 1)
        R = 8 * n
        best = (math.inf, None, None)
        steps_total = 0
        while time.time() < deadline:
            x = self._init_vector(n, R)
            sums = x @ memT
            E, cnt = self._loss_from_sums(sums, x, k, thr)
            steps, T0, T1 = 20000, 2.0, 0.02
            for s in range(steps):
                if (s & 255) == 0 and time.time() >= deadline:
                    break
                T = T0 * (T1 / T0) ** (s / steps)
                i, j = pr.randrange(n), pr.randrange(n)
                if i == j:
                    continue
                d = pr.randint(1, max(1, R // 16))
                if abs(x[i] + d) > R or abs(x[j] - d) > R:
                    continue
                new_sums = sums + d * (memT[i] - memT[j])
                x[i] += d
                x[j] -= d
                E_new, cnt_new = self._loss_from_sums(new_sums, x, k, thr)
                if E_new <= E or pr.random() < math.exp((E - E_new) / T):
                    sums, E, cnt = new_sums, E_new, cnt_new
                    if E < best[0]:
                        best = (E, x.copy(), cnt)
                        if rec is not None:
                            snap = x.copy()
                            rec.offer(self, config, E,
                                      lambda s_=snap: {"n": n, "k": k, "x": [int(v) for v in s_]},
                                      {"nonneg_k_sums": cnt, "threshold": thr})
                    if E <= 0:
                        break
                else:
                    x[i] -= d
                    x[j] += d
            steps_total += steps
            if rec is not None:
                rec.progress(self.cid, f"(n={n},k={k}) best #nonneg k-sums={best[2]} vs threshold {thr} "
                                       f"(loss {best[0]:.4f})")
        return best

    def search(self, time_limit, rec):
        n, k = self.configs[self._cursor % len(self.configs)]
        self._cursor += 1
        config = f"n={n},k={k}"
        rec.progress(self.cid, f"slot: (n,k)=({n},{k}), C(n,k)={comb(n, k)}, threshold C(n-1,k-1)="
                               f"{comb(n - 1, k - 1)}; {len(self.configs)} open configs in rotation", force=True)
        best = self._anneal(n, k, time.time() + time_limit, rec, config)
        rec.progress(self.cid, f"slot done: best #nonneg={best[2]} (threshold {comb(n - 1, k - 1)}; "
                               f"equality is attained by (n-1,-1,...,-1))", force=True)

    # ---- sanity tests

    def self_test(self):
        res = []
        pr = self.pyrng
        bad = 0
        for (n, k) in [(12, 3), (16, 4), (20, 5), (17, 4)]:  # first three proved (k<=3 / k|n)
            for _ in range(60):
                x = [pr.randint(-50, 50) for _ in range(n)]
                x[0] -= min(0, sum(x))  # make sum >= 0
                bad += self.verify({"n": n, "k": k, "x": x})
        res.append(("verify rejects 240 random vectors incl. proved (n,k)", bad == 0, f"{bad} accepted"))
        ext = {"n": 17, "k": 4, "x": [16] + [-1] * 16}
        res.append(("verify rejects the equality case (n-1,-1,...,-1)", self.verify(ext) is False
                    and 0 < self.loss(ext) < 1, f"loss={self.loss(ext):.3f}"))
        neg = {"n": 17, "k": 4, "x": [15] + [-1] * 16}  # sum -1: hypothesis fails, count = threshold
        neg2 = {"n": 17, "k": 4, "x": [-1] * 17}  # sum < 0, zero nonneg sums
        res.append(("verify rejects vectors with negative sum (hypothesis)", not self.verify(neg)
                    and not self.verify(neg2) and self.loss(neg2) > 0, ""))
        # positive control: the exact counter sees count == threshold for the extremal vector
        xi = self._to_ints([Fraction(v) for v in ext["x"]])
        cnt = sum(1 for S in itertools.combinations(xi, 4) if sum(S) >= 0)
        res.append(("control: exact count for extremal vector equals C(n-1,k-1)", cnt == comb(16, 3),
                    f"{cnt} vs {comb(16, 3)}"))
        res.append(("verify accepts Fractions and agrees with ints",
                    not self.verify({"n": 17, "k": 4, "x": ["16/3"] + ["-1/3"] * 16}), ""))
        # fast loss path == loss(cand)
        x = self._init_vector(17, 136)
        memT = self._table(17, 4)
        fast, _ = self._loss_from_sums(x @ memT, x, 4, comb(16, 3))
        res.append(("fast incremental loss equals loss(candidate)",
                    abs(fast - self.loss({"n": 17, "k": 4, "x": [int(v) for v in x]})) < 1e-12, ""))
        # SA in proved regions must never produce a verified counterexample
        hits = 0
        for (n, k) in [(12, 3), (16, 4)]:
            b = self._anneal(n, k, time.time() + 1.0)
            if b[1] is not None and self.verify({"n": n, "k": k, "x": [int(v) for v in b[1]]}):
                hits += 1
        res.append(("annealing in proved regions (12,3),(16,4) yields no verified counterexample", hits == 0, ""))
        return res


# ============================================================================ A4
# Sidorenko for H = K_{5,5} minus a Hamiltonian cycle


class SidorenkoK55C10(Conjecture):
    cid = "A4"
    name = "Sidorenko's conjecture for K_{5,5} minus C_10"
    statement = ("For H = K_{5,5} minus a Hamiltonian cycle (3-regular, 10 vertices, 15 edges) and every "
                 "symmetric W:[N]^2->[0,1], t(H,W) >= t(K2,W)^15. Counterexample: a step graphon with "
                 "t(H,W) < t(K2,W)^15.")
    MARGIN = 1e-9
    E_H = 15
    TRIPLES = [((j + 2) % 5, (j + 3) % 5, (j + 4) % 5) for j in range(5)]  # neighbours of right vertex j
    H_EDGES = [(l, 5 + j) for j in range(5) for l in ((j + 2) % 5, (j + 3) % 5, (j + 4) % 5)]
    N_VALUES = (3, 4, 5, 6, 7, 8)
    DEN = 10 ** 6

    def __init__(self, seed):
        super().__init__(seed)
        self._idx = {}

    # ---- exact

    @staticmethod
    def _parse(cand):
        N, D = strict_int(cand["N"]), strict_int(cand["D"])
        Z = [[strict_int(v) for v in row] for row in cand["Z"]]
        if N < 1 or D < 1 or len(Z) != N or any(len(r) != N for r in Z):
            raise ValueError("bad shape")
        return N, D, Z

    @classmethod
    def exact_IH_IK(cls, N, Z):
        T3 = [[[sum(Z[a][m] * Z[b][m] * Z[c][m] for m in range(N)) for c in range(N)]
               for b in range(N)] for a in range(N)]
        IH = 0
        for l in itertools.product(range(N), repeat=5):
            p = 1
            for (a, b, c) in cls.TRIPLES:
                p *= T3[l[a]][l[b]][l[c]]
                if p == 0:
                    break
            IH += p
        IK = sum(map(sum, Z))
        return IH, IK

    def verify(self, cand) -> bool:
        """W = Z/D. t(H) = IH/(N^10 D^15), t(K2)^15 = IK^15/(N^30 D^15). Violation iff IH*N^20 < IK^15."""
        try:
            N, D, Z = self._parse(cand)
        except (ValueError, KeyError, TypeError):
            return False
        for a in range(N):
            for b in range(N):
                if not 0 <= Z[a][b] <= D or Z[a][b] != Z[b][a]:
                    return False  # hypothesis: symmetric, values in [0,1]
        IH, IK = self.exact_IH_IK(N, Z)
        if IK == 0:
            return False
        return IH * N ** 20 < IK ** 15

    @staticmethod
    def brute_t(edges, nv, N, D, Z):
        """Exact homomorphism density by brute force over all maps (tests only)."""
        S = 0
        for phi in itertools.product(range(N), repeat=nv):
            p = 1
            for (u, v) in edges:
                p *= Z[phi[u]][phi[v]]
                if p == 0:
                    break
            S += p
        return Fraction(S, N ** nv * D ** len(edges))

    # ---- float core with analytic gradient

    def _index(self, N):
        if N not in self._idx:
            L = np.array(list(itertools.product(range(N), repeat=5)), dtype=np.int64)
            self._idx[N] = np.stack([L[:, a] * N * N + L[:, b] * N + L[:, c] for (a, b, c) in self.TRIPLES])
        return self._idx[N]

    def _L(self, W, grad=False):
        """L = log t(H,W) - 15 log t(K2,W) (>= 0 conjecturally; 0 for constant W)."""
        N = W.shape[0]
        idx = self._index(N)
        T3 = np.einsum("am,bm,cm->abc", W, W, W).ravel()
        P = T3[idx]
        F = P.prod(0).sum()
        SK = W.sum()
        L = math.log(F) - 15 * math.log(SK) + 20 * math.log(N)
        if not grad:
            return L
        pre, suf = np.ones_like(P), np.ones_like(P)
        for j in range(1, 5):
            pre[j] = pre[j - 1] * P[j - 1]
        for j in range(3, -1, -1):
            suf[j] = suf[j + 1] * P[j + 1]
        G3 = np.bincount(idx.ravel(), weights=(pre * suf).ravel(), minlength=N ** 3).reshape(N, N, N)
        GW = (np.einsum("xbc,bm,cm->xm", G3, W, W) + np.einsum("axc,am,cm->xm", G3, W, W)
              + np.einsum("abx,am,bm->xm", G3, W, W))
        return L, GW / F - 15.0 / SK

    def loss(self, cand) -> float:
        try:
            N, D, Z = self._parse(cand)
        except (ValueError, KeyError, TypeError):
            return 1e9
        W = np.array(Z, dtype=float) / D
        if W.min() < 0 or W.max() > 1 or not np.array_equal(W, W.T) or W.sum() == 0:
            return 1e9
        return self._L(W) + self.MARGIN

    def _cand(self, W):
        Zf = np.clip(np.rint(W * self.DEN), 0, self.DEN).astype(np.int64)
        Zf = np.triu(Zf) + np.triu(Zf, 1).T
        return {"N": int(W.shape[0]), "D": self.DEN, "Z": Zf.tolist()}

    # ---- search: Adam on W = sigmoid(sym(Y))

    def search(self, time_limit, rec):
        t_end = time.time() + time_limit
        best = {}
        restarts = 0
        while time.time() < t_end:
            N = int(self.rng.choice(self.N_VALUES))
            Y = self.rng.normal(0, self.rng.uniform(0.5, 4.0), (N, N))
            m, v = np.zeros_like(Y), np.zeros_like(Y)
            lr, b1, b2 = 0.05, 0.9, 0.999
            restarts += 1
            for it in range(1, 1501):
                if (it & 15) == 0 and time.time() >= t_end:
                    break
                W = 1 / (1 + np.exp(-(Y + Y.T) / 2))
                L, G = self._L(W, grad=True)
                cv = float(W.std() / W.mean())
                for config in (f"N={N}",) + ((f"N={N}|nonconstant(cv>0.1)",) if cv > 0.1 else ()):
                    if L < best.get(config, math.inf):
                        best[config] = L
                        snap = W.copy()
                        rec.offer(self, config, L + self.MARGIN, lambda s=snap: self._cand(s),
                                  {"L_float": L, "W_cv": cv, "iter": it})
                if L + self.MARGIN <= 0:
                    rec.offer(self, f"N={N}", L + self.MARGIN, lambda s=W.copy(): self._cand(s), {"L_float": L})
                gY = G * W * (1 - W)
                gY = (gY + gY.T) / 2
                if np.abs(gY).max() < 1e-12:
                    break
                m = b1 * m + (1 - b1) * gY
                v = b2 * v + (1 - b2) * gY * gY
                Y -= lr * (m / (1 - b1 ** it)) / (np.sqrt(v / (1 - b2 ** it)) + 1e-12)
            overall = min(best.values()) if best else math.inf
            nonc = min((val for k, val in best.items() if "nonconstant" in k), default=math.inf)
            rec.progress(self.cid, f"restarts={restarts} best L={overall:.3e}, best non-constant L={nonc:.3e} "
                                   f"(counterexample needs L<0; constant W gives L=0)")
        rec.progress(self.cid, f"slot done: {restarts} restarts", force=True)

    # ---- sanity tests

    def self_test(self):
        res = []
        pr = self.pyrng
        # fast exact formula == brute force exact density
        ok = True
        for N in (2, 3):
            D = 7
            Z = [[0] * N for _ in range(N)]
            for a in range(N):
                for b in range(a, N):
                    Z[a][b] = Z[b][a] = pr.randint(0, D)
            if sum(map(sum, Z)) == 0:
                Z[0][0] = 1
            IH, _ = self.exact_IH_IK(N, Z)
            ok &= Fraction(IH, N ** 10 * D ** 15) == self.brute_t(self.H_EDGES, 10, N, D, Z)
        res.append(("fast exact t(H,W) equals brute-force homomorphism count (N=2,3)", ok, ""))
        H = self.H_EDGES
        degs = [sum(1 for e in H if v in e) for v in range(10)]
        res.append(("H is 3-regular bipartite with 15 edges", len(H) == 15 and set(degs) == {3}, ""))
        # equality case: constant W
        cst = {"N": 4, "D": 10, "Z": [[3] * 4 for _ in range(4)]}
        res.append(("verify rejects constant W (equality case)", self.verify(cst) is False, ""))
        # random symmetric W
        bad = 0
        for _ in range(40):
            N = pr.randint(2, 4)
            Z = [[0] * N for _ in range(N)]
            for a in range(N):
                for b in range(a, N):
                    Z[a][b] = Z[b][a] = pr.randint(0, 20)
            bad += self.verify({"N": N, "D": 20, "Z": Z})
        res.append(("verify rejects 40 random symmetric step graphons", bad == 0, f"{bad} accepted"))
        # hypothesis checks
        asym = {"N": 2, "D": 1, "Z": [[0, 1], [0, 0]]}
        big = {"N": 2, "D": 1, "Z": [[0, 2], [2, 0]]}
        res.append(("verify rejects non-symmetric or >1 entries", not self.verify(asym) and not self.verify(big), ""))
        # proved class: C4 is Sidorenko; brute verification never violates
        C4 = [(0, 1), (1, 2), (2, 3), (3, 0)]
        bad = 0
        for _ in range(30):
            N = 3
            Z = [[0] * N for _ in range(N)]
            for a in range(N):
                for b in range(a, N):
                    Z[a][b] = Z[b][a] = pr.randint(0, 9)
            if sum(map(sum, Z)) == 0:
                continue
            bad += self.brute_t(C4, 4, N, 9, Z) < self.brute_t([(0, 1)], 2, N, 9, Z) ** 4
        res.append(("exact density machinery: C4 (proved Sidorenko) never violated", bad == 0, f"{bad} violations"))
        # positive control: triangle (not bipartite) on the complete bipartite graphon violates
        Kb = [[0, 1], [1, 0]]
        viol = self.brute_t([(0, 1), (1, 2), (2, 0)], 3, 2, 1, Kb) < self.brute_t([(0, 1)], 2, 2, 1, Kb) ** 3
        res.append(("control: K3 on the K_{1,1} graphon is detected as a violation", viol, ""))
        # float L agrees with exact; gradient check
        W = 1 / (1 + np.exp(-self.rng.normal(0, 2, (5, 5))))
        W = (W + W.T) / 2
        cand = self._cand(W)
        IH, IK = self.exact_IH_IK(5, cand["Z"])
        L_exact = math.log(IH) + 20 * math.log(5) - 15 * math.log(IK)
        res.append(("float L agrees with exact log-ratio", abs(self.loss(cand) - self.MARGIN - L_exact) < 1e-9,
                    f"{self.loss(cand) - self.MARGIN:.12f} vs {L_exact:.12f}"))
        L0, G = self._L(W, grad=True)
        E = np.zeros_like(W)
        E[1, 3] = E[3, 1] = 1.0
        h = 1e-6
        fd = (self._L(W + h * E) - self._L(W - h * E)) / (2 * h)
        an = G[1, 3] + G[3, 1]
        res.append(("analytic gradient matches finite differences", abs(fd - an) < 1e-5 * max(1, abs(an)),
                    f"fd={fd:.8f} analytic={an:.8f}"))
        return res


# ============================================================================ driver


def run_self_tests(modules):
    print("=" * 78 + "\nSANITY CHECKS (a module with any failure is disabled)\n" + "=" * 78, flush=True)
    passed_modules = []
    for mod in modules:
        t0 = time.time()
        try:
            results = mod.self_test()
        except Exception as e:
            traceback.print_exc()
            results = [("self_test raised " + type(e).__name__, False, str(e))]
        all_ok = all(ok for _, ok, _ in results)
        for desc, ok, detail in results:
            print(f"  [{mod.cid:>3}] {'PASS' if ok else 'FAIL'}  {desc}" + (f"  ({detail})" if detail else ""))
        print(f"  [{mod.cid:>3}] -> {'ENABLED' if all_ok else 'DISABLED'}  ({time.time() - t0:.1f}s)\n", flush=True)
        if all_ok:
            passed_modules.append(mod)
    return passed_modules


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seconds", type=float, default=120.0, help="time slot per conjecture per round (default 120)")
    ap.add_argument("--rounds", type=int, default=0, help="number of round-robin rounds (0 = until Ctrl-C)")
    ap.add_argument("--only", type=str, default="", help="comma-separated ids, e.g. A5,A24")
    ap.add_argument("--seed", type=int, default=None, help="random seed (default: time-based)")
    ap.add_argument("--outdir", type=str, default=".", help="where the JSON files go")
    ap.add_argument("--no-sat", action="store_true", help="disable A5's SAT mode even if python-sat is installed")
    ap.add_argument("--a5-n", type=str, default="", help="comma-separated n values for A5, e.g. 18 or 18,21")
    ap.add_argument("--a5-sat-share", type=float, default=0.5, help="fraction of each A5 slot given to SAT (default 0.5)")
    ap.add_argument("--tests-only", action="store_true", help="run the sanity checks and exit")
    args = ap.parse_args(argv)

    seed = args.seed if args.seed is not None else int(time.time()) % 2 ** 31
    log(f"seed={seed}  numpy={np.__version__}  python-sat={'yes' if HAVE_PYSAT else 'no'}")
    modules = [
        CaccettaHaggkvistTriangle(seed + 1, use_sat=not args.no_sat,
                                  n_values=[int(x) for x in args.a5_n.split(",") if x.strip()] or None,
                                  sat_share=min(max(args.a5_sat_share, 0.0), 1.0)),
        WernerTwoCopy(seed + 2),
        ManickamMiklosSinghi(seed + 3),
        SidorenkoK55C10(seed + 4),
    ]
    if args.only:
        wanted = {s.strip().upper() for s in args.only.split(",") if s.strip()}
        modules = [m for m in modules if m.cid in wanted]
        if not modules:
            sys.exit(f"--only matched nothing (known ids: A5, A24, A6, A4)")

    active = run_self_tests(modules)
    if args.tests_only:
        sys.exit(0 if len(active) == len(modules) else 1)
    if not active:
        sys.exit("every module failed its sanity checks; refusing to search")

    rec = Recorder(args.outdir)
    log(f"writing {rec.ce_path} and {rec.nm_path}; {args.seconds:.0f}s per target; "
        f"rounds={'until Ctrl-C' if args.rounds == 0 else args.rounds}")
    rnd = 0
    try:
        while args.rounds == 0 or rnd < args.rounds:
            rnd += 1
            for mod in active:
                print(f"\n----- round {rnd} | {mod.cid}: {mod.name} -----", flush=True)
                try:
                    mod.search(args.seconds, rec)
                except KeyboardInterrupt:
                    raise
                except Exception:
                    traceback.print_exc()
                    log(f"[{mod.cid}] search crashed this slot; continuing with the next target")
                rec.flush()
    except KeyboardInterrupt:
        print("\ninterrupted", flush=True)
    finally:
        rec.flush()
        print("\n" + "=" * 78)
        print(f"verified counterexamples this run: {rec.new_found}  (file holds {len(rec.found)})")
        if any(rec.false_alarms.values()):
            print(f"float false alarms rejected by exact verify: {dict(rec.false_alarms)}")
        for cid, configs in rec.near.items():
            for cfg, e in sorted(configs.items()):
                status = f"  [{e['status']}]" if e.get("status") else ""
                loss = e.get("loss")
                print(f"  {cid:>3} {cfg:<34} best loss = "
                      f"{loss if loss is None else f'{loss:.6g}'}{status}")
        print("=" * 78, flush=True)


if __name__ == "__main__":
    main()
