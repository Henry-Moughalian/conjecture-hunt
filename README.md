# Conjecture hunt

Automated counterexample searches on freshly posed, computable conjectures.

- `graph_battery.py` - one search engine over graphs, exact certification. Controls in `ALL`; new targets in `conjectures_new.py`.
- `counterexample_hunter.py` - the original four targets (A5 Caccetta-Haggkvist SAT/tabu is the one still worth running).
- `targets.json` - what the nightly run searches: `battery` (conjecture ids) and `a5` (values of n).
- `.github/workflows/nightly.yml` - every night, one 5.5-hour job per target, in parallel. Results land in `results/` (`latest.json`, `history/`, `LOG.md`, and `HITS.json` if anything certifies).

Privacy: the repo is public, but every search result is encrypted (AES-256, key = the `HIT_PASSWORD` repo secret) before it leaves the runner. Public files hold only scores and the fact that a hit exists; the full data is in `results/private/<date>.tgz.enc`. Unlock it locally with `./decrypt.sh results/private/<date>.tgz.enc`. Without the secret set, the nightly jobs refuse to run.

A certified hit means the exact check passed against our transcription of the statement. Re-check the statement against the paper and verify the graph independently before claiming anything.

Run locally: `pip install -r requirements.txt`, then `python graph_battery.py --tests-only`.
