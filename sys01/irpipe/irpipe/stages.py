"""Each stage is a function: (inputs, cfg) -> run dict. No hidden state, so any
stage can be re-run, swapped, or chained after any saved run file."""
import gc
import json
import os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F
from sentence_transformers import CrossEncoder, SentenceTransformer
from tqdm import tqdm


# --------------------------------------------------------------------------- #
# Generic helpers
# --------------------------------------------------------------------------- #
def _load_local_docs(docs_file):
    if not docs_file:
        return None
    if not os.path.exists(docs_file):
        raise FileNotFoundError(f"Local docs file not found: {docs_file}")
    print(f"Loading local docs from {docs_file}...")
    with open(docs_file, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return {
        str(qid): {doc["id"]: doc.get("text", "") for doc in doc_list}
        for qid, doc_list in raw.items()
    }


def _load_hyde_answers(hyde_file):
    if not hyde_file:
        return None
    if not os.path.exists(hyde_file):
        raise FileNotFoundError(f"HyDE file not found: {hyde_file}")
    print(f"Loading HyDE answers from {hyde_file}...")
    with open(hyde_file, "r", encoding="utf-8") as f:
        return {str(k): v for k, v in json.load(f).items()}


def _torch_dtype(name):
    if name is None or isinstance(name, torch.dtype):
        return name
    table = {
        "bf16": torch.bfloat16, "bfloat16": torch.bfloat16,
        "fp16": torch.float16, "half": torch.float16, "float16": torch.float16,
        "fp32": torch.float32, "float32": torch.float32,
    }
    if str(name).lower() not in table:
        raise ValueError(f"Unknown dtype '{name}' (use bf16 / fp16 / fp32)")
    return table[str(name).lower()]


def _free_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _parse_candidates(doc_scores, depth):
    """Return (doc_ids, first-stage scores) for the top-`depth` of a run entry."""
    doc_ids, scores = [], []
    for item in doc_scores[:depth]:
        if isinstance(item, (tuple, list)):
            doc_ids.append(item[0])
            scores.append(float(item[1]))
        elif isinstance(item, dict):
            doc_ids.append(item.get("doc_id", item))
            scores.append(float(item.get("score", 0.0)))
        else:
            doc_ids.append(item)
            scores.append(0.0)
    return doc_ids, scores


def _get_documents(local_docs, backend, topic_id, doc_ids):
    """Document texts from the local JSON cache (preferred) or the backend."""
    if local_docs is not None:
        topic_map = local_docs.get(str(topic_id), {})
        return [topic_map.get(did, "") for did in doc_ids]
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
    return documents


# --------------------------------------------------------------------------- #
# First-stage / fusion
# --------------------------------------------------------------------------- #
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


def rrf(runs, k=60, depth=1000):
    """Reciprocal rank fusion over any number of runs."""
    fused = {}
    for qid in set().union(*[r.keys() for r in runs]):
        score = defaultdict(float)
        for r in runs:
            hits = sorted(r.get(qid, []), key=lambda x: x[1], reverse=True)  # rank by score
            for rank, (d, _) in enumerate(hits[:depth], 1):
                score[d] += 1.0 / (k + rank)
        fused[qid] = sorted(score.items(), key=lambda x: x[1], reverse=True)
    return fused


# --------------------------------------------------------------------------- #
# Cross-encoder / LLM reranker
# --------------------------------------------------------------------------- #
QWEN3_RERANK_INSTRUCTION = "Given a web search query, retrieve relevant passages that answer the query"
_QWEN3_PREFIX = ("<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and "
                 "the Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n"
                 "<|im_start|>user\n")
_QWEN3_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def _load_qwen3_reranker(model_name, max_length, dtype, instruction, device):
    """Official Qwen3-Reranker scoring: P('yes') from the last-token logits of the
    causal LM. Used when the checkpoint is the original CausalLM release."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name, padding_side="left")
    mdl = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=_torch_dtype(dtype) or torch.bfloat16
    ).to(device).eval()
    yes_id = tok.convert_tokens_to_ids("yes")
    no_id = tok.convert_tokens_to_ids("no")
    pre = tok.encode(_QWEN3_PREFIX, add_special_tokens=False)
    suf = tok.encode(_QWEN3_SUFFIX, add_special_tokens=False)

    @torch.inference_mode()
    def score(query, docs, batch_size):
        texts = [f"<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {d}" for d in docs]
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))  # similar lengths per batch
        out = [0.0] * len(texts)
        for s in range(0, len(order), batch_size):
            idx = order[s:s + batch_size]
            enc = tok([texts[i] for i in idx], padding=False, truncation=True,
                      return_attention_mask=False, max_length=max_length - len(pre) - len(suf))
            enc["input_ids"] = [pre + ids + suf for ids in enc["input_ids"]]
            enc = tok.pad(enc, padding=True, return_tensors="pt")
            enc = {k: v.to(mdl.device) for k, v in enc.items()}
            logits = mdl(**enc, logits_to_keep=1).logits[:, -1, :]
            two = torch.stack([logits[:, no_id], logits[:, yes_id]], dim=1).float()
            p_yes = torch.log_softmax(two, dim=1)[:, 1].exp().cpu().tolist()
            for i, p in zip(idx, p_yes):
                out[i] = p
        return out

    return mdl, score


def rerank_ce(topics, run, backend, model="cross-encoder/ms-marco-MiniLM-L-6-v2",
              depth=100, batch_size=32, max_length=384, device=None,
              docs_file=None, dtype=None, impl="auto",
              instruction=QWEN3_RERANK_INSTRUCTION):
    """Rerank the top-`depth` of an existing run.

    impl:
      "crossencoder" -> sentence_transformers.CrossEncoder (MiniLM, ettin, seq-cls checkpoints, ...)
      "qwen3_hf"     -> official yes/no-logit scoring for the original Qwen3-Reranker CausalLM weights
      "auto"         -> qwen3_hf for names containing 'qwen3-reranker' (and not 'seq-cls'), else crossencoder
    docs_file: local {topic: [{"id","text"}]} cache; None -> backend.text() as before.
    """
    local_docs = _load_local_docs(docs_file)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    low = model.lower()
    if impl == "auto":
        impl = "qwen3_hf" if ("qwen3-reranker" in low and "seq-cls" not in low) else "crossencoder"
    print(f"Loading reranker: {model} (impl={impl}, dtype={dtype}, max_length={max_length}, bs={batch_size})")

    if impl == "qwen3_hf":
        mdl, qwen_score = _load_qwen3_reranker(model, max_length, dtype or "bf16", instruction, device)
    else:
        kw = {}
        td = _torch_dtype(dtype)
        if td is not None:
            kw["model_kwargs"] = {"torch_dtype": td}
        mdl = CrossEncoder(model, max_length=max_length, device=device, **kw)

    out, n_missing = {}, 0
    for qid, hits in tqdm(run.items(), desc="rerank"):
        hits = sorted(hits, key=lambda x: x[1], reverse=True)  # guarantee rank order before slicing
        cand = hits[:depth]
        doc_ids = [d for d, _ in cand]
        documents = _get_documents(local_docs, backend, qid, doc_ids)
        n_missing += sum(1 for t in documents if not t)
        if impl == "qwen3_hf":
            scores = qwen_score(topics[qid], documents, batch_size)
        else:
            pairs = [(topics[qid], t) for t in documents]
            scores = mdl.predict(pairs, batch_size=batch_size, show_progress_bar=False)
        ranked = [(d, float(s)) for d, s in zip(doc_ids, scores)]
        ranked.sort(key=lambda x: x[1], reverse=True)
        out[qid] = ranked
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if n_missing:
        print(f"WARNING: {n_missing} candidate docs had empty text (not in docs_file) - check your pool.")
    del mdl
    _free_gpu()
    return out


# --------------------------------------------------------------------------- #
# Dense retrieval with (calibrated adaptive) HyDE Vector Mix
# --------------------------------------------------------------------------- #
def _load_st(model_name, max_seq_length, dtype):
    cuda = torch.cuda.is_available()
    kw = {}
    td = _torch_dtype(dtype) if cuda else None
    if td is not None and td != torch.float32:
        kw["model_kwargs"] = {"torch_dtype": td}
    if "qwen3" in model_name.lower():
        kw["tokenizer_kwargs"] = {"padding_side": "left"}  # recommended for Qwen3-Embedding
    model = SentenceTransformer(model_name, device="cuda" if cuda else "cpu", **kw)
    model.max_seq_length = max_seq_length
    return model


def _adaptive_mode(v):
    if v is None or v is False or v in (0, "", "none", "off", "false"):
        return None
    if v is True or v == "legacy":
        return "legacy"  # old uncalibrated rule: clip(1 - cos, 0.3, 0.8)
    if v in ("gap", "anti_drift"):
        return v
    raise ValueError(f"hyde_adaptive must be false / 'gap' / 'anti_drift' (or true=legacy), got {v!r}")


def _alpha_schedule(sims, mode, fixed_alpha, alpha_0, delta, gamma):
    """Per-query HyDE weights from s_i = cos(q_i, h_i).
    gap:        alpha = a0 - delta*tanh(gamma*z)   (low cos / big gap  -> trust HyDE more)
    anti_drift: alpha = a0 + delta*tanh(gamma*z)   (low cos / drift    -> trust HyDE less)
    z = (s - mean) / (std + 1e-9) over all queries; alpha stays in [a0-delta, a0+delta]."""
    if mode is None:
        return np.full_like(sims, float(fixed_alpha), dtype=np.float64)
    if mode == "legacy":
        return np.clip(1.0 - sims, 0.3, 0.8)
    z = (sims - sims.mean()) / (sims.std() + 1e-9)
    t = np.tanh(gamma * z)
    return alpha_0 - delta * t if mode == "gap" else alpha_0 + delta * t


def _encode_queries(model, texts, batch_size, use_query_prompt):
    kw = {}
    if use_query_prompt and "query" in (getattr(model, "prompts", None) or {}):
        kw["prompt_name"] = "query"  # e.g. Qwen3-Embedding instruction prompt
    e = model.encode(texts, batch_size=batch_size, convert_to_tensor=True,
                     normalize_embeddings=True, show_progress_bar=False, **kw)
    return e.float()


def _encode_passages(model, texts, batch_size):
    """Passage-style text (documents, HyDE answers): never uses a query prompt."""
    e = model.encode(texts, batch_size=batch_size, convert_to_tensor=True,
                     normalize_embeddings=True, show_progress_bar=False)
    return e.float()


def _build_query_vectors(model, topics, topic_ids, hyde_answers, hyde_alpha, mode,
                         query_prefix, use_query_prompt, alpha_0, delta, gamma, batch_size):
    """Return ({topic: L2-normalised query vector}, {topic: alpha} or None).
    All 301 q_i and h_i are encoded up front so mu_s / sigma_s are dataset-level."""
    Q = _encode_queries(model, [query_prefix + topics[t] for t in topic_ids], batch_size, use_query_prompt)
    vecs = {t: Q[i] for i, t in enumerate(topic_ids)}
    if not hyde_answers or (mode is None and float(hyde_alpha) <= 0.0):
        return vecs, None
    with_h = [i for i, t in enumerate(topic_ids) if hyde_answers.get(str(t))]
    if not with_h:
        return vecs, None

    H = _encode_passages(model, [hyde_answers[str(topic_ids[i])] for i in with_h], batch_size)
    sims = (Q[with_h] * H).sum(-1).cpu().numpy().astype(np.float64)
    alphas = _alpha_schedule(sims, mode, hyde_alpha, alpha_0, delta, gamma)

    alpha_by_topic = {}
    for j, i in enumerate(with_h):
        a = float(alphas[j])
        vecs[topic_ids[i]] = F.normalize((1.0 - a) * Q[i] + a * H[j], p=2, dim=-1)
        alpha_by_topic[topic_ids[i]] = a

    hist, _ = np.histogram(alphas, bins=np.linspace(0.5, 0.9, 5))
    print(f"[HyDE] mode={mode or 'fixed'} n={len(with_h)}/{len(topic_ids)} | cos(q,h): mean={sims.mean():.4f} "
          f"std={sims.std():.4f} min={sims.min():.4f} max={sims.max():.4f}")
    print(f"[HyDE] alpha: mean={alphas.mean():.4f} min={alphas.min():.4f} max={alphas.max():.4f} "
          f"| counts in [.5,.6),[.6,.7),[.7,.8),[.8,.9]: {hist.tolist()}")
    return vecs, alpha_by_topic


def _encode_docs(model, documents, doc_ids, topic_id, batch_size, cache_dir, cache_tag):
    """Encode candidate docs; optionally cache per topic so repeated runs (different HyDE
    settings, same model) skip the expensive document pass."""
    path = None
    if cache_dir:
        path = os.path.join(cache_dir, cache_tag, f"{topic_id}.pt")
        if os.path.exists(path):
            blob = torch.load(path, map_location="cpu")
            if blob["ids"] == list(doc_ids):
                return blob["emb"].float().to(model.device)
    emb = _encode_passages(model, documents, batch_size)
    if path:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({"ids": list(doc_ids), "emb": emb.half().cpu()}, path)
    return emb


def _dense_rank(topics, run, backend, *, model_name, depth, docs_file, batch_size, hyde_file,
                hyde_alpha, hyde_adaptive, max_seq_length, dtype, emb_cache_dir,
                alpha_0, delta, gamma, query_prefix, use_query_prompt, bm25_blend_alpha, tag):
    local_docs = _load_local_docs(docs_file)
    hyde_answers = _load_hyde_answers(hyde_file)
    mode = _adaptive_mode(hyde_adaptive)
    print(f"Loading dense model: {model_name} (hyde_alpha={hyde_alpha}, adaptive={mode}, "
          f"max_seq_length={max_seq_length}, dtype={dtype})...")
    model = _load_st(model_name, max_seq_length, dtype)
    cache_tag = f"{model_name.replace('/', '__')}_L{max_seq_length}"

    topic_ids = [t for t in run if t in topics]
    qvecs, _ = _build_query_vectors(model, topics, topic_ids, hyde_answers, hyde_alpha, mode,
                                    query_prefix, use_query_prompt, alpha_0, delta, gamma, batch_size)

    new_run = {}
    for topic_id in tqdm(topic_ids, desc=tag):
        doc_ids, bm25_scores = _parse_candidates(run[topic_id], depth)
        if not doc_ids:
            new_run[topic_id] = []
            continue
        documents = _get_documents(local_docs, backend, topic_id, doc_ids)
        d = _encode_docs(model, documents, doc_ids, topic_id, batch_size, emb_cache_dir, cache_tag)
        cos = (d @ qvecs[topic_id].to(d.device)).cpu().numpy().astype(np.float64)

        if bm25_blend_alpha is None:
            final = cos
        else:  # hybrid min-max blend (alpha=1.0 -> pure dense ordering)
            b = np.asarray(bm25_scores, dtype=np.float64)
            nb = (b - b.min()) / (b.max() - b.min() + 1e-9)
            nd = (cos - cos.min()) / (cos.max() - cos.min() + 1e-9)
            final = (1.0 - bm25_blend_alpha) * nb + bm25_blend_alpha * nd

        hit_list = [(did, float(s)) for did, s in zip(doc_ids, final)]
        hit_list.sort(key=lambda x: x[1], reverse=True)
        new_run[topic_id] = hit_list
        del d
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    del model
    _free_gpu()
    return new_run


def rerank_dense(
    topics,
    run,
    backend,
    model_name="sentence-transformers/sentence-t5-base",
    depth=1000,
    alpha=0.5,
    docs_file="bm25_1000_docs.json",
    batch_size=16,
    hyde_file=None,
    hyde_alpha=0.0,
    hyde_adaptive=False,
    max_seq_length=384,
    dtype="fp16",
    emb_cache_dir=None,
    alpha_0=0.7,
    delta=0.2,
    gamma=0.75,
):
    """Dense rerank (SentenceTransformer, incl. Qwen/Qwen3-Embedding-4B) with HyDE Vector Mix.
    `alpha` = weight of dense vs BM25 in the hybrid blend (1.0 -> pure dense).
    hyde_adaptive: false | "gap" | "anti_drift" | true (legacy uncalibrated rule)."""
    return _dense_rank(
        topics, run, backend, model_name=model_name, depth=depth, docs_file=docs_file,
        batch_size=batch_size, hyde_file=hyde_file, hyde_alpha=hyde_alpha,
        hyde_adaptive=hyde_adaptive, max_seq_length=max_seq_length, dtype=dtype,
        emb_cache_dir=emb_cache_dir, alpha_0=alpha_0, delta=delta, gamma=gamma,
        query_prefix="", use_query_prompt=True, bm25_blend_alpha=alpha, tag="dense",
    )


def rerank_mxbai(
    topics,
    run,
    backend,
    model_name="mixedbread-ai/mxbai-embed-large-v1",
    depth=1000,
    docs_file="bm25_1000_docs.json",
    batch_size=16,
    hyde_file=None,
    hyde_alpha=0.0,
    hyde_adaptive=False,
    max_seq_length=384,
    dtype="fp16",
    emb_cache_dir=None,
    alpha_0=0.7,
    delta=0.2,
    gamma=0.75,
):
    """Pure-cosine mxbai rerank. The query prefix is applied manually (as before), so the
    model's own query prompt is NOT used here (avoids double prefixing)."""
    return _dense_rank(
        topics, run, backend, model_name=model_name, depth=depth, docs_file=docs_file,
        batch_size=batch_size, hyde_file=hyde_file, hyde_alpha=hyde_alpha,
        hyde_adaptive=hyde_adaptive, max_seq_length=max_seq_length, dtype=dtype,
        emb_cache_dir=emb_cache_dir, alpha_0=alpha_0, delta=delta, gamma=gamma,
        query_prefix="Represent this sentence for searching relevant passages: ",
        use_query_prompt=False, bm25_blend_alpha=None, tag="mxbai",
    )
