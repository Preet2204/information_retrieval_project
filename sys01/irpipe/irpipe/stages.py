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

import torch
from sentence_transformers import SentenceTransformer, util

def rerank_dense(topics, run, backend, model_name="sentence-transformers/sentence-t5-base", depth=1000):
    print(f"Loading dense model: {model_name}...")
    # This automatically detects your local RTX GPU and loads the model into VRAM
    model = SentenceTransformer(model_name) 
    
    new_run = {}
    
    # Iterate through only the queries present in the BM25 run file
    for topic_id, doc_scores in run.items():
        if topic_id not in topics:
            continue
            
        query_text = topics[topic_id]
        print(f"Processing Topic {topic_id}: {query_text}")
        
        doc_list = doc_scores[:depth]
        
        doc_ids = []
        for item in doc_list:
            if isinstance(item, tuple) or isinstance(item, list):
                doc_ids.append(item[0])  # If parser returns (doc_id, score)
            elif isinstance(item, dict):
                doc_ids.append(item.get("doc_id", item)) # If parser returns {"doc_id":...}
            else:
                doc_ids.append(item)     # If parser just returns a flat list of 'doc_id' strings

        if not doc_ids:
            new_run[topic_id] = {}
            continue

        # 2. Fetch the raw text for these specific 1,000 documents via the API
        documents = []
        for did in doc_ids:
            try:
                raw_doc = backend[did]
                # Pyserini usually returns a dict. Extract the text safely.
                if isinstance(raw_doc, dict):
                    text = raw_doc.get("contents", "") or raw_doc.get("text", "")
                else:
                    text = str(raw_doc)
                documents.append(text)
            except Exception as e:
                documents.append("") # Fallback for missing docs to maintain tensor shape
        
        # 3. Generate the Dense Vectors (Embeddings)
        query_embedding = model.encode(query_text, convert_to_tensor=True)
        # Encodes the 1000 docs in batches on your GPU
        doc_embeddings = model.encode(documents, convert_to_tensor=True, show_progress_bar=False)
        
        # 4. Calculate Cosine Similarity
        # Returns a matrix of scores. [0] extracts the array for our single query.
        cosine_scores = util.cos_sim(query_embedding, doc_embeddings)[0] 

        # 5. Format and map the new scores back to their Document IDs
        # The pipeline expects a list of (doc_id, score) tuples, not a nested dict
        hit_list = []
        for idx, doc_id in enumerate(doc_ids):
            # Convert PyTorch tensor float back to standard Python float for saving
            score = float(cosine_scores[idx])
            hit_list.append((doc_id, score))
            
        new_run[topic_id] = hit_list
            
    return new_run