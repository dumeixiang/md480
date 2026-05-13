import os, json, numpy as np
from typing import Dict, List
from sentence_transformers import SentenceTransformer, CrossEncoder

# ---------- Load saved index ----------
def load_index(outdir="rag_index_test"):
    recs_path = os.path.join(outdir, "index_records.jsonl")
    emb_path  = os.path.join(outdir, "embeddings.npy")

    # one JSON per chunk: {id, text, metadata}
    records = [json.loads(l) for l in open(recs_path, "r", encoding="utf-8")]
    ids     = [r["id"]       for r in records]
    texts   = [r["text"]     for r in records]
    metas   = [r["metadata"] for r in records]

    # memory-map to avoid loading all into RAM
    embs = np.load(emb_path, mmap_mode="r")  # shape [N, d], float32
    assert embs.shape[0] == len(texts), "embeddings and records length mismatch"
    return ids, texts, metas, embs

# ---------- Simple metadata filter ----------
def _passes(meta: Dict, where: Dict) -> bool:
    if not where: return True
    for k, cond in where.items():
        v = meta.get(k)
        if isinstance(cond, dict):
            if "$contains" in cond:
                if not (isinstance(v, str) and cond["$contains"] in v): return False
            elif "$in" in cond:
                if v not in cond["$in"]: return False
            elif "$eq" in cond:
                if v != cond["$eq"]: return False
            else:
                return False
        else:
            if v != cond: return False
    return True

# ---------- Retrieve: dense → rerank (batch safe) ----------
def retrieve(query: str,
             ids: List[str], texts: List[str], metas: List[Dict], embs: np.memmap,
             embed_model: SentenceTransformer, reranker: CrossEncoder,
             k: int = 3, overfetch: int = 50, where: Dict = None, ce_batch: int = 64):
    # 1) Filter candidate pool via metadata (optional)
    pool = [i for i, m in enumerate(metas) if _passes(m, where)]
    if not pool: pool = list(range(len(texts)))

    # 2) Dense retrieval
    q = embed_model.encode([query], prompt_name="query", normalize_embeddings=True)[0].astype(np.float32)
    sims = np.dot(np.asarray(embs[pool]), q)  # shape [|pool|]

    top_rel = np.argpartition(sims, -overfetch)[-overfetch:]
    top_rel = top_rel[np.argsort(sims[top_rel])][::-1]         # sort by sim desc

    sel_idx = [pool[i] for i in top_rel]                       # indices in full corpus
    cands   = [texts[i] for i in sel_idx]

    # 3) CrossEncoder rerank (primary), similarity as tie-breaker
    ce_scores = np.empty(len(cands), dtype=np.float32)
    for a in range(0, len(cands), ce_batch):
        b = a + ce_batch
        ce_scores[a:b] = reranker.predict([[query, c] for c in cands[a:b]], convert_to_numpy=True)

    # similarity for the chosen rows (tie-break)
    sim_sel = np.array([np.dot(np.asarray(embs[i]), q) for i in sel_idx], dtype=np.float32)

    # np.lexsort sorts ascending; use negatives to get descending
    # last key is primary → make -ce_scores the primary
    order = np.lexsort((-sim_sel, -ce_scores))[:k]

    results = [{
        "id": ids[sel_idx[i]],
        "text": texts[sel_idx[i]],
        "metadata": metas[sel_idx[i]],
        "score_ce": float(ce_scores[i]),
        "score_sim": float(sim_sel[i]),
    } for i in order]

    return results

# ---------- Example usage ----------
# Load artifacts
ids, texts, metas, embs = load_index("rag_index_test")

# Models
embed_model = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B")
reranker = CrossEncoder("BAAI/bge-reranker-large", device="cuda")

# Query
query = "谁把机器学习划分为“机械学习”“示教学习”“类比学习”和“归纳学习？"
hits = retrieve(query, ids, texts, metas, embs, embed_model, reranker,
                k=3, overfetch=50, where={"language": "zh"})

# Inspect
for r in hits:
    m = r["metadata"]
    print(f"[CE {r['score_ce']:.3f} | SIM {r['score_sim']:.3f}] "
          f"{(m.get('title') or os.path.basename(m['source']))} §{m['chunk_index']} "
          f"[{m['span_start']}–{m['span_end']}]  → {r['id']}\n{r['text']}\n")
