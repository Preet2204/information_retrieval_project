"""Each stage is a function: (inputs, cfg) -> run dict. No hidden state, so any
stage can be re-run, swapped, or chained after any saved run file."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm
import torch
from sentence_transformers import SentenceTransformer, util
import json
import os
import numpy as np

def _load_local_docs(docs_file):
    """Load local JSON mapping {topic_id: [{'id': ..., 'text': ...}, ...]}."""
    if not docs_file:
        return None
    if not os.path.exists(docs_file):
        raise FileNotFoundError(f"Local docs file not found: {docs_file}")
    print(f"Loading local document cache from {docs_file}...")
    with open(docs_file, "r", encoding="utf-8") as f:
        raw = json.load(f)
    # Convert to {topic_id: {doc_id: text}} for O(1) lookup
    return {
        qid: {doc["id"]: doc.get("text", "") for doc in doc_list}
        for qid, doc_list in raw.items()
    }

def _minmax(arr):
    arr = np.asarray(arr, dtype=np.float32)
    lo, hi = arr.min(), arr.max()
    if hi - lo < 1e-12:
        return np.zeros_like(arr)
    return (arr - lo) / (hi - lo)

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



def rerank_dense(
    topics,
    run,
    backend,
    model_name="sentence-transformers/sentence-t5-base",
    depth=1000,
    alpha=0.5,
    docs_file="bm25_1000_docs.json",
    batch_size=16,
):
    local_docs = _load_local_docs(docs_file)

    print(f"Loading dense model: {model_name} (alpha={alpha})...")
    model = SentenceTransformer(model_name)
    model.max_seq_length = 384
    if torch.cuda.is_available():
        model = model.half()

    new_run = {}

    for topic_id, doc_scores in run.items():
        if topic_id not in topics:
            continue

        query_text = topics[topic_id]
        print(f"Processing Topic {topic_id}: {query_text}")

        # 1. Grab the top documents AND their original BM25 scores
        doc_list = doc_scores[:depth]
        doc_ids = []
        bm25_scores = []

        for item in doc_list:
            if isinstance(item, (tuple, list)):
                doc_ids.append(item[0])
                bm25_scores.append(float(item[1]))
            elif isinstance(item, dict):
                doc_ids.append(item.get("doc_id", item))
                bm25_scores.append(float(item.get("score", 0.0)))
            else:
                doc_ids.append(item)
                bm25_scores.append(0.0)

        if not doc_ids:
            new_run[topic_id] = []
            continue

        # 2. Fetch document text from local JSON (fallback to backend if docs_file is None)
        if local_docs is not None:
            topic_map = local_docs.get(str(topic_id), {})
            documents = [topic_map.get(did, "") for did in doc_ids]
        else:
            if hasattr(backend, "prefetch"):
                try:
                    backend.prefetch(doc_ids)
                except Exception:
                    pass
            documents = []
            for did in doc_ids:
                try:
                    documents.append(backend.text(did))
                except Exception:
                    documents.append("")

        # 3. Generate Embeddings
        query_embedding = model.encode(query_text, convert_to_tensor=True, show_progress_bar=False)
        doc_embeddings = model.encode(
            documents,
            batch_size=batch_size,
            convert_to_tensor=True,
            show_progress_bar=False,
        )

        # 4. Calculate Cosine Similarity
        cosine_scores = util.cos_sim(query_embedding, doc_embeddings)[0]

        # 5. Normalize and Blend (Hybrid Search)
        bm25_min, bm25_max = min(bm25_scores), max(bm25_scores)
        dense_min, dense_max = float(torch.min(cosine_scores)), float(torch.max(cosine_scores))

        hit_list = []
        for idx, doc_id in enumerate(doc_ids):
            norm_bm25 = (bm25_scores[idx] - bm25_min) / (bm25_max - bm25_min + 1e-9)
            norm_dense = (float(cosine_scores[idx]) - dense_min) / (dense_max - dense_min + 1e-9)

            hybrid_score = ((1.0 - alpha) * norm_bm25) + (alpha * norm_dense)
            hit_list.append((doc_id, hybrid_score))

        hit_list.sort(key=lambda x: x[1], reverse=True)
        new_run[topic_id] = hit_list

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return new_run


def rerank_mxbai(topics,run,backend,model_name="mixedbread-ai/mxbai-embed-large-v1",depth=1000,docs_file="bm25_1000_docs.json",batch_size=16):
    local_docs = _load_local_docs(docs_file)

    print(f"Loading MXBAI model: {model_name}...")
    model = SentenceTransformer(model_name)
    model.max_seq_length = 384
    if torch.cuda.is_available():
        model = model.half()

    new_run = {}
    query_prefix = "Represent this sentence for searching relevant passages: "

    for topic_id, doc_scores in run.items():
        if topic_id not in topics:
            continue

        query_text = query_prefix + topics[topic_id]
        print(f"Processing Topic {topic_id}: {query_text}")

        # 1. Grab the top documents
        doc_list = doc_scores[:depth]
        doc_ids = []
        for item in doc_list:
            if isinstance(item, (tuple, list)):
                doc_ids.append(item[0])
            elif isinstance(item, dict):
                doc_ids.append(item.get("doc_id", item))
            else:
                doc_ids.append(item)

        if not doc_ids:
            new_run[topic_id] = []
            continue

        # 2. Fetch document text from local JSON (fallback to backend if docs_file is None)
        if local_docs is not None:
            topic_map = local_docs.get(str(topic_id), {})
            documents = [topic_map.get(did, "") for did in doc_ids]
        else:
            if hasattr(backend, "prefetch"):
                try:
                    backend.prefetch(doc_ids)
                except Exception:
                    pass
            documents = []
            for did in doc_ids:
                try:
                    documents.append(backend.text(did))
                except Exception:
                    documents.append("")

        # 3. Generate Vectors (1024-dimensional for MXBAI)
        query_embedding = model.encode(query_text, convert_to_tensor=True, show_progress_bar=False)
        doc_embeddings = model.encode(
            documents,
            batch_size=batch_size,
            convert_to_tensor=True,
            show_progress_bar=False,
        )

        # 4. Calculate Cosine Similarity
        cosine_scores = util.cos_sim(query_embedding, doc_embeddings)[0]

        # 5. Format correctly for write_run()
        hit_list = []
        for idx, doc_id in enumerate(doc_ids):
            score = float(cosine_scores[idx])
            hit_list.append((doc_id, score))

        hit_list.sort(key=lambda x: x[1], reverse=True)
        new_run[topic_id] = hit_list

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return new_run