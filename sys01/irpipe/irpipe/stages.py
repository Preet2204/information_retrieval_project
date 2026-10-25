"""Each stage is a function: (inputs, cfg) -> run dict. No hidden state, so any
stage can be re-run, swapped, or chained after any saved run file."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm


def bm25(topics, backend, k=1000):
    """BM25 first-stage retrieval. Backends with workers > 1 (REST) run a small
    fixed pool; each worker keeps at most one request in flight."""
    def one(item):
        qid, q = item
        return qid, backend.search(q, k, qid=qid)

    items = list(topics.items())
    if getattr(backend, "workers", 1) > 1:
        with ThreadPoolExecutor(backend.workers) as ex:
            return dict(tqdm(ex.map(one, items), total=len(items), desc="bm25"))
    return dict(tqdm(map(one, items), total=len(items), desc="bm25"))


def rerank_ce(topics, run, backend, model="cross-encoder/ms-marco-MiniLM-L-6-v2",
              depth=100, batch_size=32, max_length=384, device=None):
    """Cross-encoder rerank of the top-`depth` of an existing run."""
    from sentence_transformers import CrossEncoder
    ce = CrossEncoder(model, max_length=max_length, device=device)  # None -> cuda if available, else cpu
    out = {}
    for qid, hits in tqdm(run.items(), desc="rerank"):
        cand = hits[:depth]
        if hasattr(backend, "prefetch"):
            backend.prefetch([d for d, _ in cand])  # no-op when texts are already cached
        pairs = [(topics[qid], backend.text(d)) for d, _ in cand]
        scores = ce.predict(pairs, batch_size=batch_size, show_progress_bar=False)
        out[qid] = [(d, float(s)) for (d, _), s in zip(cand, scores)]
    return out


def rrf(runs, k=60, depth=1000):
    """Reciprocal rank fusion over any number of runs."""
    fused = {}
    for qid in set().union(*[r.keys() for r in runs]):
        score = defaultdict(float)
        for r in runs:
            for rank, (d, _) in enumerate(r.get(qid, [])[:depth], 1):
                score[d] += 1.0 / (k + rank)
        fused[qid] = list(score.items())
    return fused
