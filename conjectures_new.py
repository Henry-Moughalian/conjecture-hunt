# New conjectures for graph_battery.py. This file is exec'd inside graph_battery's namespace:
# GraphConjecture, np, math, Fraction, nx and all exact helpers (inertia_exact, eig_count_at_least,
# charpoly_int, sqrt_le, independence_number, matching_number, distance_matrix, line_graph_adj,
# is_connected) are available without imports.
#
# Rules for every entry (the daily tracker task follows these too):
#   * Write it from the paper's EXACT statement. Put the arXiv ID and the conjecture number in `source`.
#   * cid: short, uppercase letters/digits only (used on the command line and in the nightly matrix).
#   * certify() must be exact and must return True only when every hypothesis holds and the
#     inequality fails strictly. A float pre-filter that only ever says "no" is fine.
#   * known_checks() must reproduce what the paper says it verified (e.g. "holds for all graphs on
#     <= 8 vertices" -> brute-force all small graphs and assert certify() is False for each) and
#     its stated equality cases. If these fail, the transcription is wrong; fix it before searching.
#   * Then add the cid to targets.json -> "battery" so the nightly GitHub run picks it up.
#
# Template:
#
# class MY1(GraphConjecture):
#     cid = "MY1"
#     name = "Short name"
#     status = "open"
#     source = "Author et al., arXiv:XXXX.XXXXX, Conjecture N"
#     statement = "Exact statement copied from the paper."
#     graph_class = "connected"        # or "any"
#     n_values = (10, 12, 14)
#     temperature = 0.5
#     def score(self, A):   return <float slack; the conjecture says >= 0>
#     def certify(self, A): return <exact check>
#     def known_checks(self):
#         return [("holds on all connected graphs with <= 7 vertices (paper's claim)", <bool>)]

CONJECTURES = []
