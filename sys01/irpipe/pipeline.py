#!/usr/bin/env python
"""Modular IR pipeline. Every command reads run file(s) and writes a run file.

  python pipeline.py check                       # one-shot REST health check
  python pipeline.py bm25   --out runs/bm25.run
  python pipeline.py rerank --in runs/bm25.run --out runs/bm25_ce.run
  python pipeline.py rrf    --in runs/a.run runs/b.run --out runs/fused.run
  python pipeline.py eval   runs/bm25.run runs/bm25_ce.run
  python pipeline.py compare                     # Compares each previous run
"""
import argparse, os, yaml, time
from irpipe.runio import read_run, write_run, read_topics
from irpipe.corpus import load_backend
from irpipe import stages
from irpipe.evaluate import evaluate
from irpipe import runlog


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "bm25", "rerank", "rrf", "eval", "compare","dense","mxbai"])
    ap.add_argument("files", nargs="*", help="run files (eval only)")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--in", dest="inp", nargs="+")
    ap.add_argument("--out")
    ap.add_argument("--depth", type=int, help="rerank depth override")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))

    t0 = time.time()

    if a.cmd == "compare":
        runlog.compare(cfg)
        return

    if a.cmd == "check":
        load_backend(cfg).check()
        return

    if a.cmd == "eval":
        for f in a.files:
            res = evaluate(cfg["qrels"], f, cfg.get("eval_doc_level", "auto"))
            print(os.path.basename(f), res)
            runlog.log_eval(f, cfg, res)
            # print(os.path.basename(f), evaluate(cfg["qrels"], f, cfg.get("eval_doc_level", "auto")))
        return

    tag = os.path.splitext(os.path.basename(a.out))[0]
    out_k = cfg.get("output_depth", 100)

    if a.cmd == "rrf":
        run = stages.rrf([read_run(f) for f in a.inp], **cfg.get("rrf", {}))
    else:
        topics = read_topics(cfg["topics"])
        if a.cmd == "bm25":
            run = stages.bm25(topics, load_backend(cfg), **cfg.get("bm25_stage", {}))
        elif a.cmd == "dense":
            kw = dict(cfg.get("dense_stage", {}))
            if a.depth:
                kw["depth"] = a.depth
            backend = None if kw.get("docs_file", "bm25_1000_docs.json") else load_backend(cfg)
            run = stages.rerank_dense(topics, read_run(a.inp[0]), backend, **kw)
        elif a.cmd == "mxbai":
            kw = dict(cfg.get("mxbai_stage", {}))
            if a.depth:
                kw["depth"] = a.depth
            backend = None if kw.get("docs_file", "bm25_1000_docs.json") else load_backend(cfg)
            run = stages.rerank_mxbai(topics, read_run(a.inp[0]), backend, **kw)
        else:
            kw = dict(cfg.get("rerank", {}))
            if a.depth:
                kw["depth"] = a.depth
            backend = None if kw.get("docs_file") else load_backend(cfg)
            run = stages.rerank_ce(topics, read_run(a.inp[0]), backend, **kw)

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    # keep deep runs for intermediate stages; truncate only the final deliverable
    write_run(a.out, run, tag, k=None if a.cmd == "bm25" else out_k)
    print("wrote", a.out)
    runlog.log_run(a.cmd, cfg, a, run, out_k, time.time() - t0)


if __name__ == "__main__":
    main()
