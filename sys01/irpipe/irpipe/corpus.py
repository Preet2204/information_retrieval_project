"""Interchangeable retrieval backends behind one small interface:
  search(query, k, qid=None) -> [(docid, score)]     text(docid) -> str
  - 'rest'     : the official Pyserini REST API (no local index, no Java)  <- default
  - 'pyserini' : local Lucene index (84 GB for msmarco-v2.1-doc-segmented), needs Java
  - 'local'    : tiny JSONL corpus searched with bm25s (plumbing tests)"""
import json, os, re, threading, time, uuid
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote


def segment_text(raw):
    """Accepts a JSON string or an already-parsed dict (REST returns parsed JSON)."""
    d = raw
    if isinstance(raw, str):
        try:
            d = json.loads(raw)
        except json.JSONDecodeError:
            return raw
    if not isinstance(d, dict):
        return str(d)
    return d.get("segment") or d.get("contents") or d.get("text") or d.get("body") or ""


class LocalBackend:
    workers = 1

    def __init__(self, jsonl_path, k1=0.9, b=0.4):
        import bm25s
        self.bm25s = bm25s
        self.ids, self.texts = [], {}
        with open(jsonl_path) as f:
            for line in f:
                d = json.loads(line)
                self.ids.append(d["id"])
                self.texts[d["id"]] = d.get("segment") or d.get("contents") or d.get("text", "")
        tok = bm25s.tokenize([self.texts[i] for i in self.ids], stopwords="en", show_progress=False)
        self.r = bm25s.BM25(k1=k1, b=b)
        self.r.index(tok, show_progress=False)

    def search(self, query, k, qid=None):
        k = min(k, len(self.ids))
        qt = self.bm25s.tokenize(query, stopwords="en", show_progress=False)
        idx, sc = self.r.retrieve(qt, k=k, show_progress=False)
        return [(self.ids[i], float(s)) for i, s in zip(idx[0], sc[0])]

    def text(self, docid):
        return self.texts[docid]


class PyseriniBackend:
    workers = 1

    def __init__(self, prebuilt=None, index_path=None, k1=0.9, b=0.4):
        from pyserini.search.lucene import LuceneSearcher
        self.s = (LuceneSearcher.from_prebuilt_index(prebuilt) if prebuilt
                  else LuceneSearcher(index_path))
        self.s.set_bm25(k1, b)

    def search(self, query, k, qid=None):
        return [(h.docid, float(h.score)) for h in self.s.search(query, k)]

    def text(self, docid):
        return segment_text(self.s.doc(docid).raw())


def _auth_header(token_file, env_file):
    """Build the auth header WITHOUT ever printing it. Preference order:
    1) the header line in .curlrc.pyserini-rest  2) $PYSERINI_API_TOKEN  3) .env.local."""
    if os.path.exists(token_file):
        m = re.search(r'header\s*=\s*"([^"]+)"', open(token_file).read())
        if m and ":" in m.group(1):
            name, val = m.group(1).split(":", 1)
            return {name.strip(): val.strip()}
    tok = os.environ.get("PYSERINI_API_TOKEN")
    if not tok and os.path.exists(env_file):
        m = re.search(r"^PYSERINI_API_TOKEN=(.+)$", open(env_file).read(), re.M)
        tok = m.group(1).strip().strip("'\"") if m else None
    if tok:
        return {"Authorization": f"Bearer {tok}"}  # ASSUMED scheme; .curlrc is used instead when present
    raise RuntimeError("No Pyserini token found (.curlrc.pyserini-rest, $PYSERINI_API_TOKEN or .env.local).")


class RestBackend:
    """Pyserini REST API client. Follows the service's pacing rules: each worker has at
    most one request in flight, a small fixed pool, and backoff on 429/5xx/timeouts."""

    def __init__(self, base_url, index, cache="cache/texts.jsonl", workers=4,
                 agent="irpipe/0.1", token_file=".curlrc.pyserini-rest",
                 env_file=".env.local", max_retries=5, timeout=30, **_ignored):
        import requests
        self.requests = requests
        self.base = base_url.rstrip("/")
        self.index = index
        self.workers = workers
        self.agent = agent
        self.max_retries = max_retries
        self.timeout = timeout
        self.run_id = uuid.uuid4().hex[:12]
        self._headers = _auth_header(token_file, env_file)
        self._tl = threading.local()  # one Session per worker thread
        self._lock = threading.Lock()
        self._warned = False
        self.cache_path = cache
        self.texts = {}
        if os.path.exists(cache):
            with open(cache) as f:
                for line in f:
                    d = json.loads(line)
                    self.texts[d["id"]] = d["text"]

    # ---- HTTP with bounded backoff ----
    def _session(self):
        if not hasattr(self._tl, "s"):
            s = self.requests.Session()
            s.headers.update(self._headers)
            self._tl.s = s
        return self._tl.s

    def _get(self, path, params):
        delay = 1.0
        for _ in range(self.max_retries + 1):
            r = None
            try:
                r = self._session().get(self.base + path, params=params, timeout=self.timeout)
            except self.requests.RequestException:
                pass
            if r is not None and r.status_code == 200:
                return r.json()
            if r is not None and r.status_code in (401, 403):
                raise RuntimeError("Authorization failed: the local token looks missing, expired or invalid.")
            if r is not None and r.status_code != 429 and r.status_code < 500:
                raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
            wait = delay
            if r is not None and "Retry-After" in r.headers:
                try:
                    wait = float(r.headers["Retry-After"])
                except ValueError:
                    pass
            time.sleep(min(wait, 60))
            delay = min(delay * 2, 60)
        raise RuntimeError(f"Retries exhausted for {path}")

    # ---- text cache (so the rerank stage needs no refetch) ----
    def _remember(self, docid, doc):
        t = segment_text(doc)
        if not t and not self._warned and isinstance(doc, dict):
            self._warned = True
            print(f"[rest] no text field recognised in doc; fields = {list(doc)}")
        with self._lock:
            if docid in self.texts:
                return
            self.texts[docid] = t
            os.makedirs(os.path.dirname(self.cache_path) or ".", exist_ok=True)
            with open(self.cache_path, "a") as f:
                f.write(json.dumps({"id": docid, "text": t}) + "\n")

    # ---- backend interface ----
    def search(self, query, k, qid=None):
        params = {"query": query, "hits": k, "run_id": self.run_id,
                  "agent": self.agent, "step": 0}
        if qid is not None:
            params["qid"], params["question"] = qid, query
        data = self._get(f"/v1/{self.index}/search", params)
        hits = []
        for c in data.get("candidates", []):
            hits.append((c["docid"], float(c["score"])))
            if c.get("doc") is not None:
                self._remember(c["docid"], c["doc"])
        return hits

    def _fetch(self, docid):
        params = {"run_id": self.run_id, "agent": self.agent, "step": 1}
        data = self._get(f"/v1/{self.index}/doc/{quote(docid, safe='')}", params)  # '#' must be %23
        doc = data.get("doc", data) if isinstance(data, dict) else data
        self._remember(docid, doc)
        return self.texts.get(docid, "")

    def prefetch(self, docids):
        missing = [d for d in docids if d not in self.texts]
        if missing:
            with ThreadPoolExecutor(self.workers) as ex:
                list(ex.map(self._fetch, missing))

    def text(self, docid):
        return self.texts[docid] if docid in self.texts else self._fetch(docid)

    def check(self):
        """One-shot health check. Prints status and field names only, never credentials."""
        r = self.requests.get(self.base + "/", timeout=10)
        print("root endpoint:", r.status_code)
        data = self._get(f"/v1/{self.index}/search",
                         {"query": "Albert Einstein", "hits": 1, "agent": self.agent,
                          "run_id": self.run_id, "step": 0})
        c = (data.get("candidates") or [None])[0]
        if not c:
            print("search returned no candidates"); return
        doc = c.get("doc")
        print("search ok:", {"rank": c.get("rank"), "docid": c.get("docid"), "score": c.get("score")})
        print("doc fields:", list(doc) if isinstance(doc, dict) else type(doc).__name__)
        print("text extracted:", len(segment_text(doc)), "chars")


def load_backend(cfg):
    c = cfg["corpus"]
    bm = cfg.get("bm25", {})
    kind = c["backend"]
    if kind == "rest":
        return RestBackend(**{k: v for k, v in c.items() if k != "backend"})
    if kind == "local":
        return LocalBackend(c["jsonl"], **bm)
    return PyseriniBackend(prebuilt=c.get("prebuilt"), index_path=c.get("index_path"), **bm)
