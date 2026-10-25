"""Run logging. Every pipeline.py invocation that writes a run file leaves:
  * <runfile>.meta.json         - self-contained record next to the run file
  * runs/runlog.jsonl           - append-only log, one JSON object per line (type: run | eval)
`python pipeline.py compare` prints a table of all logged runs with their metrics."""
import hashlib, json, os, platform, subprocess, sys, uuid
from datetime import datetime, timezone
from importlib import metadata

DEFAULT_LOG = "runs/runlog.jsonl"
_SECRET = ("token", "secret", "password", "key")


def _clean(o):
    """Drop anything that looks like a credential before it is written to disk."""
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items() if not any(s in k.lower() for s in _SECRET)}
    return o


def _sha1(path):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


def _ver(pkg):
    try:
        return metadata.version(pkg)
    except metadata.PackageNotFoundError:
        return None


def _git():
    try:
        c = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=3)
        if c.returncode:
            return None
        d = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, timeout=3)
        return c.stdout.strip() + ("+dirty" if d.stdout.strip() else "")
    except Exception:
        return None


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _append(cfg, rec):
    path = cfg.get("runlog", DEFAULT_LOG)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")


def _params(cmd, cfg, args, out_k):
    c = cfg.get("corpus", {})
    if cmd == "bm25":
        return {"corpus": _clean(c), "bm25": cfg.get("bm25"), "bm25_stage": cfg.get("bm25_stage")}
    if cmd == "rerank":
        rr = dict(cfg.get("rerank", {}))
        if args.depth:
            rr["depth"] = args.depth  # CLI override is what actually ran
        return {"rerank": rr, "output_depth": out_k,
                "corpus": {k: c[k] for k in ("backend", "index", "prebuilt", "index_path", "jsonl") if k in c}}
    if cmd == "rrf":
        return {"rrf": cfg.get("rrf"), "output_depth": out_k}
    return {}


def log_run(cmd, cfg, args, run, out_k, seconds):
    out = os.path.abspath(args.out)
    inputs = [os.path.abspath(p) for p in (args.inp or [])]
    parents = []
    for p in inputs:
        side = p + ".meta.json"
        if os.path.exists(side):
            parents.append(json.load(open(side)).get("id"))
    env = {"python": platform.python_version(), "git": _git()}
    if cmd == "rerank":
        env["sentence-transformers"] = _ver("sentence-transformers")
        env["torch"] = _ver("torch")
        try:
            import torch
            env["cuda_available"] = torch.cuda.is_available()
        except ImportError:
            pass
    rec = {
        "type": "run", "id": uuid.uuid4().hex[:8], "time": _now(), "cmd": cmd,
        "argv": " ".join(sys.argv), "config_file": os.path.abspath(args.config),
        "out": out, "sha1": _sha1(out), "inputs": inputs, "parent_ids": parents,
        "topics": cfg.get("topics"), "n_queries": len(run),
        "config": _clean(cfg),  # full config snapshot (credentials stripped), so custom keys are kept too
        "n_lines": sum(1 for _ in open(out)), "params": _params(cmd, cfg, args, out_k),
        "seconds": round(seconds, 1), "env": env,
    }
    json.dump(rec, open(out + ".meta.json", "w"), indent=2)
    _append(cfg, rec)
    print(f"logged run {rec['id']} -> {out}.meta.json and {cfg.get('runlog', DEFAULT_LOG)}")


def log_eval(run_path, cfg, results):
    path = os.path.abspath(run_path)
    metrics = {str(k): v for k, v in results.items()}
    rec = {"type": "eval", "time": _now(), "run": path, "run_sha1": _sha1(path),
           "qrels": cfg.get("qrels"), "eval_doc_level": cfg.get("eval_doc_level", "auto"),
           "metrics": metrics}
    side = path + ".meta.json"
    if os.path.exists(side):  # keep the sidecar self-contained
        meta = json.load(open(side))
        meta["eval"] = {k: rec[k] for k in ("time", "qrels", "eval_doc_level", "metrics")}
        json.dump(meta, open(side, "w"), indent=2)
    _append(cfg, rec)


def _summary(r):
    p = r["params"]
    if r["cmd"] == "bm25":
        c = p.get("corpus", {})
        return f"{c.get('backend')}:{c.get('index') or c.get('prebuilt') or ''} k={(p.get('bm25_stage') or {}).get('k')}"
    if r["cmd"] == "rerank":
        rr = p["rerank"]
        return f"{str(rr.get('model')).split('/')[-1]} depth={rr.get('depth')} len={rr.get('max_length')}"
    if r["cmd"] == "rrf":
        return f"k={p['rrf'].get('k')} of " + "+".join(os.path.basename(i) for i in r["inputs"])
    return ""


def compare(cfg):
    path = cfg.get("runlog", DEFAULT_LOG)
    if not os.path.exists(path):
        print("no runlog yet:", path); return
    recs = [json.loads(l) for l in open(path) if l.strip()]
    evals = {}
    for r in recs:
        if r["type"] == "eval":
            evals[r["run"]] = r  # latest eval per run file wins
    rows = []
    for r in recs:
        if r["type"] != "run":
            continue
        m = evals.get(r["out"], {}).get("metrics", {})
        f = lambda k: f"{m[k]:.4f}" if k in m else "-"
        rows.append([r["id"], r["time"][5:16].replace("T", " "), r["cmd"], os.path.basename(r["out"]),
                     _summary(r), f("nDCG@10"), f("P(rel=2)@20"), f("R@100"), f"{r['seconds']}s"])
    head = ["id", "when(UTC)", "cmd", "run file", "params", "nDCG@10", "P@20", "R@100", "time"]
    w = [max(len(str(x[i])) for x in rows + [head]) for i in range(len(head))]
    for row in [head] + rows:
        print("  ".join(str(x).ljust(w[i]) for i, x in enumerate(row)))
