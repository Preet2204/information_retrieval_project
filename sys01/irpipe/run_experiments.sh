#!/usr/bin/env bash
# Usage (from sys01/irpipe):  bash run_experiments.sh step1 | step2 | step3 | step4
# Each experiment gets its own temp config (configs_tmp/<tag>.yaml = config.yaml + overrides),
# so config.yaml is never edited between runs and runlog.jsonl records the exact parameters.
set -euo pipefail
mkdir -p configs_tmp runs

mk() {  # mk <tag> key.path=yamlvalue ...
  local tag=$1; shift
  python - "$tag" "$@" <<'PY'
import sys, yaml
tag = sys.argv[1]
cfg = yaml.safe_load(open("config.yaml"))
for kv in sys.argv[2:]:
    k, v = kv.split("=", 1)
    ks = k.split("."); d = cfg
    for x in ks[:-1]:
        d = d.setdefault(x, {})
    d[ks[-1]] = yaml.safe_load(v)
yaml.safe_dump(cfg, open(f"configs_tmp/{tag}.yaml", "w"))
PY
}

dense_run() {  # dense_run <cmd: dense|mxbai> <out_name> <overrides...>
  local cmd=$1 out=$2; shift 2
  mk "$out" "$@"
  python pipeline.py "$cmd" --config "configs_tmp/$out.yaml" --in runs/bm25_1000.run --out "runs/$out.run"
  python pipeline.py eval "runs/$out.run"
}

step1_qwen() {
  local Q=dense_stage.model_name=Qwen/Qwen3-Embedding-4B
  dense_run dense qwen3_4b_no_hyde            $Q dense_stage.hyde_alpha=0.0 dense_stage.hyde_adaptive=false
  dense_run dense qwen3_4b_hyde_0.7           $Q dense_stage.hyde_alpha=0.7 dense_stage.hyde_adaptive=false
  dense_run dense qwen3_4b_hyde_adapt_gap       $Q dense_stage.hyde_adaptive=gap
  dense_run dense qwen3_4b_hyde_adapt_antidrift $Q dense_stage.hyde_adaptive=anti_drift
}

step1_mxbai() {
  dense_run mxbai mxbai_hyde_0.7 mxbai_stage.hyde_alpha=0.7
}

step1() {
  step1_qwen
  step1_mxbai
}

best_run() {
  python - "$@" <<'PY'
import json
import sys
from pathlib import Path

def ndcg_at_10(name):
    metadata = json.loads(Path(f"runs/{name}.run.meta.json").read_text())
    return metadata["eval"]["metrics"]["nDCG@10"]

print(max(sys.argv[1:], key=ndcg_at_10))
PY
}

best_qwen() {
  best_run qwen3_4b_hyde_0.7 qwen3_4b_no_hyde qwen3_4b_hyde_adapt_gap qwen3_4b_hyde_adapt_antidrift
}

step2() {  # BEST=qwen3_4b_hyde_adapt_gap bash run_experiments.sh step2
  local best
  best=${BEST:-$(best_qwen)}
  printf 'Embedding run selected for fusion: %s\n' "$best"
  mk rrf_stage12_pool rrf.k=60 rrf.depth=1000
  python pipeline.py rrf --config configs_tmp/rrf_stage12_pool.yaml \
    --in runs/bm25_1000.run "runs/$best.run" runs/mxbai_hyde_0.7.run runs/t5_ft_hyde_0.7.run \
    --out runs/rrf_stage12_pool.run
  python pipeline.py eval runs/rrf_stage12_pool.run
}

step3() {
  python adaptive_step3.py
}

step4() {  # RERANK=qwen3_rerank_8b_top200 BEST=... bash run_experiments.sh step4
  local rerank best
  rerank=${RERANK:-$(cat runs/selected-reranker.txt)}
  best=${BEST:-$(best_qwen)}
  printf 'Reranker selected for fusion: %s\n' "$rerank"
  mk final rrf.k=60 rrf.depth=1000
  python pipeline.py rrf --config configs_tmp/final.yaml \
    --in "runs/$rerank.run" runs/rrf_stage12_pool.run runs/bm25_ce_1000.run --out runs/final_ensemble_rrf.run
  python pipeline.py rrf --config configs_tmp/final.yaml \
    --in "runs/$rerank.run" "runs/$best.run" --out runs/final_qwen_rrf.run
  python pipeline.py eval runs/final_ensemble_rrf.run runs/final_qwen_rrf.run
  python pipeline.py compare
}

"${1:?usage: bash run_experiments.sh step1|step2|step3|step4}"
