# gather_evidence.py  — run once, then delete or keep for your own reference
import json
import numpy as np
import weaviate
from functools import partial
from sentence_transformers import SentenceTransformer
from retrieval import bm25_search, dense_search, hybrid_search, evaluate_retriever

client = weaviate.Client("http://localhost:8080")
embedder = SentenceTransformer("all-MiniLM-L6-v2")

bm25_fn = partial(bm25_search, client)
dense_fn = partial(dense_search, client, embedder=embedder)
hybrid_fn = partial(hybrid_search, client, embedder=embedder, alpha=0.5)

EVAL_PATH = "data/retrieval_eval.jsonl"

# ── Step 1: metrics ──────────────────────────────────────────────
for name, fn in [("bm25", bm25_fn), ("dense", dense_fn), ("hybrid", hybrid_fn)]:
    r = evaluate_retriever(EVAL_PATH, fn)
    print(f"\n{name.upper()}")
    print(f"  recall@5:  {r['recall@5']}")
    print(f"  recall@10: {r['recall@10']}")
    print(f"  mrr:       {r['mrr']}")
    print(f"  by_type:   {json.dumps(r['by_type'], indent=4)}")

# ── Step 2: BM25 wins ────────────────────────────────────────────
eval_rows = [json.loads(l) for l in open(EVAL_PATH) if l.strip()]

bm25_wins = []
for row in eval_rows:
    gold, query = row["gold_doc_id"], row["query"]
    b = bm25_search(client, query, k=10)
    d = dense_search(client, query, k=10, embedder=embedder)
    if gold in b and gold not in d:
        bm25_wins.append({"query": query, "gold": gold, "bm25_rank": b.index(gold) + 1})

print(f"\nBM25 wins: {len(bm25_wins)}")
for w in bm25_wins[:5]:
    print(w)

# ── Step 3: Dense wins ───────────────────────────────────────────
dense_wins = []
for row in eval_rows:
    gold, query = row["gold_doc_id"], row["query"]
    b = bm25_search(client, query, k=10)
    d = dense_search(client, query, k=10, embedder=embedder)
    if gold in d and gold not in b:
        dense_wins.append(
            {"query": query, "gold": gold, "dense_rank": d.index(gold) + 1}
        )

print(f"\nDense wins: {len(dense_wins)}")
for w in dense_wins[:5]:
    print(w)

# ── Step 4: vector norm check ────────────────────────────────────
test_vec = embedder.encode("test sentence")
print(f"\nVector norm: {np.linalg.norm(test_vec):.6f}")
