"""Read/write TREC run files and topics. A run file is the unit of hand-off
between stages: every stage reads one (or more) and writes one."""
from collections import defaultdict


def read_run(path):
    """-> {qid: [(docid, score), ...]} sorted by score desc."""
    run = defaultdict(list)
    with open(path) as f:
        for line in f:
            p = line.split()
            if len(p) < 6:
                continue
            run[p[0]].append((p[2], float(p[4])))
    return {q: sorted(v, key=lambda x: -x[1]) for q, v in run.items()}


def write_run(path, run, tag, k=None):
    """Writes the 6-column format: qid Q0 docid rank score tag."""
    with open(path, "w") as f:
        for qid, hits in run.items():
            hits = sorted(hits, key=lambda x: -x[1])[:k]
            for rank, (docid, score) in enumerate(hits, 1):
                f.write(f"{qid} Q0 {docid} {rank} {score:.6f} {tag}\n")


def collapse_to_doc(run, delim="#"):
    """Segment ids look like msmarco_v2.1_doc_38_123#2_456; keep the best
    segment score per parent doc (MaxP), as Pyserini's --max-passage does."""
    out = {}
    for qid, hits in run.items():
        best = {}
        for d, s in hits:
            doc = d.split(delim)[0]
            if doc not in best or s > best[doc]:
                best[doc] = s
        out[qid] = list(best.items())
    return out


def read_topics(path):
    """'pyserini:<name>' (e.g. pyserini:rag24.raggy-dev) or a TSV: qid<TAB>query."""
    if path.startswith("pyserini:"):
        from pyserini.search import get_topics
        t = get_topics(path.split(":", 1)[1])
        return {str(q): (v["title"] if isinstance(v, dict) else v) for q, v in t.items()}
    topics = {}
    with open(path) as f:
        for line in f:
            if line.strip():
                qid, q = line.rstrip("\n").split("\t", 1)
                topics[qid] = q
    return topics


def read_qrels(spec):
    """'pyserini:<name>' or a TREC qrels file -> list of ir_measures Qrel."""
    from ir_measures import Qrel
    if spec.startswith("pyserini:"):
        from pyserini.search import get_qrels
        q = get_qrels(spec.split(":", 1)[1])
        return [Qrel(str(qid), str(d), int(r)) for qid, ds in q.items() for d, r in ds.items()]
    import ir_measures
    return list(ir_measures.read_trec_qrels(spec))
