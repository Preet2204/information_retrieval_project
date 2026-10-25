import ir_measures
from ir_measures import nDCG, P, R, ScoredDoc
from .runio import read_run, read_qrels, collapse_to_doc

MEASURES = [nDCG @ 10, P(rel=2) @ 20, R @ 100, R @ 1000]


def evaluate(qrels_spec, run_path, collapse="auto"):
    """collapse: True / False / "auto".
    "auto" collapses run segments to parent docs (MaxP) only when the qrels are
    doc-level (no '#' in their docids) but the run holds segment ids."""
    run = read_run(run_path)
    qrels = read_qrels(qrels_spec)
    if collapse == "auto":
        qrels_seg = any("#" in q.doc_id for q in qrels)
        run_seg = any("#" in d for h in run.values() for d, _ in h)
        collapse = run_seg and not qrels_seg
    if collapse:
        run = collapse_to_doc(run)
    scored = [ScoredDoc(q, d, s) for q, h in run.items() for d, s in h]
    return ir_measures.calc_aggregate(MEASURES, qrels, scored)
