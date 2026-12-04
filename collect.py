"""Merge one night's decrypted results into PUBLIC summaries (run by the workflow's collect job).

Public files never contain a graph, matrix or other candidate object -- only scores and the fact
that a certified hit exists. The full data goes into results/private/<date>.tgz.enc (encrypted)."""
import glob, json, os, sys, time

date = time.strftime("%Y-%m-%d", time.gmtime())
src = sys.argv[1] if len(sys.argv) > 1 else "decrypted"
os.makedirs("results/history", exist_ok=True)
night = {"date_utc": date, "runs": {}, "certified_hits": []}
for nm in glob.glob(os.path.join(src, "**", "near_misses.json"), recursive=True):
    for cid, configs in json.load(open(nm)).items():
        for cfg, e in configs.items():
            if "#verify_failed" in cfg:
                continue
            v = e.get("score", e.get("loss"))
            night["runs"].setdefault(cid, {})[cfg] = {"best": v, "status": e.get("status", "")}
for ce in glob.glob(os.path.join(src, "**", "COUNTEREXAMPLES_FOUND.json"), recursive=True):
    for e in json.load(open(ce)):
        night["certified_hits"].append({"id": e.get("id"), "status": e.get("status", ""),
                                        "config": e.get("config", e.get("n")), "found_at": e.get("found_at")})
json.dump(night, open("results/latest.json", "w"), indent=2, default=str)
json.dump(night, open(f"results/history/{date}.json", "w"), indent=2, default=str)
if night["certified_hits"]:
    path = "results/HITS.json"
    hits = json.load(open(path)) if os.path.exists(path) else []
    hits += [dict(h, night=date, data=f"results/private/{date}.tgz.enc") for h in night["certified_hits"]]
    json.dump(hits, open(path, "w"), indent=2, default=str)
with open("results/LOG.md", "a") as f:
    f.write(f"\n## {date}\n")
    for cid, cfgs in sorted(night["runs"].items()):
        vals = [c["best"] for c in cfgs.values() if isinstance(c["best"], (int, float))]
        f.write(f"- {cid}: best {min(vals) if vals else 'n/a'} over {len(cfgs)} configs\n")
    for h in night["certified_hits"]:
        f.write(f"- CERTIFIED HIT: {h['id']} [{h['status']}], encrypted in results/private/{date}.tgz.enc\n")
print(json.dumps({"date": date, "targets": sorted(night["runs"]), "certified_hits": len(night["certified_hits"])}))
