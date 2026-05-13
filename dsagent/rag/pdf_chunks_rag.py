import re, uuid, datetime as dt
from typing import List, Dict, Tuple
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from txt_chunking import clean_pdf_text

import os, json, uuid, hashlib, datetime as dt
import numpy as np

from sentence_transformers import SentenceTransformer
import json
from transformers import pipeline
from sentence_transformers import CrossEncoder

embed_model = SentenceTransformer('Qwen/Qwen3-Embedding-0.6B')
outdir="rag_index_test"

# (unchanged) your heading regex:
HEADING_RE = re.compile(
    r"^\s*(第\s*[一二三四五六七八九十零百千万\d]+\s*章|(\d+(?:\.\d+){0,3})\s+|^\d+\s*)"
)

def split_sentences_with_offsets(text: str) -> List[Tuple[str, int, int, bool]]:
    """
    Return list of (sentence_text, start, end, is_heading).
    Uses your sentence logic but also records char offsets in the cleaned text.
    """
    ZH_END = "。！？；"
    paragraphs = [p for p in text.split("\n\n") if p.strip()]
    out: List[Tuple[str, int, int, bool]] = []
    cursor = 0

    # Build a map of paragraph start offsets to later locate sentence spans
    parts = []
    i = 0
    for raw_p in paragraphs:
        p = raw_p.strip()
        # find p in text starting from cursor (robust to repeated paras)
        pos = text.find(p, cursor)
        if pos == -1:  # fallback (should rarely happen)
            pos = cursor
        parts.append((p, pos))
        cursor = pos + len(p) + 2  # +2 to skip the double-newline we normalized

    for p, p_start in parts:
        if HEADING_RE.match(p) and len(p) <= 80:
            out.append((p, p_start, p_start + len(p), True))
            continue

        s = p
        # protect enumerations 1.2.3 → placeholder to avoid splitting inside
        ENUM_PLACEHOLDER = "§§ENUMDOT§§"
        s = re.sub(r"(?<!\d)(\d+(?:\.\d+){1,})(?!\d)", lambda m: m.group(1).replace(".", ENUM_PLACEHOLDER), s)

        # insert <eos> after end punctuation (ZH + EN without decimals)
        s_marked = re.sub(f"([{ZH_END}])", r"\1<eos>", s)
        s_marked = re.sub(r"([\.!\?;])(?!\d)", r"\1<eos>", s_marked)

        pieces = [x.strip() for x in s_marked.split("<eos>") if x.strip()]
        # restore dots in enumerations
        pieces = [x.replace(ENUM_PLACEHOLDER, ".") for x in pieces]

        # find each piece offset within the paragraph using incremental search
        local = 0
        for t in pieces:
            idx = p.find(t, local)
            if idx == -1:
                idx = local  # fallback
            start = p_start + idx
            end = start + len(t)
            out.append((t, start, end, bool(HEADING_RE.match(t) and len(t) <= 80)))
            local = idx + len(t)

    # merge a heading with its immediate following sentence (keep context)
    merged: List[Tuple[str, int, int, bool]] = []
    k = 0
    while k < len(out):
        sent, s0, s1, is_head = out[k]
        if is_head and k + 1 < len(out):
            nxt, n0, n1, _ = out[k + 1]
            merged.append((sent + "\n" + nxt, s0, n1, False))
            k += 2
        else:
            merged.append((sent, s0, s1, False))
            k += 1
    return merged

def chunk_by_sentences_with_meta(
    sents_with_spans: List[Tuple[str,int,int,bool]],
    max_chars: int = 1200,
    overlap_sents: int = 2, ) -> List[Dict]:
    """
    Emit chunk records with sentence ranges + char spans + section hint.
    Each record: {"text": ..., "sent_start": i0, "sent_end": i1, "span_start": s, "span_end": e, "section_hint": "..."}
    """
    chunks = []
    i = 0
    n = len(sents_with_spans)

    # track latest heading-like line as a section hint
    latest_heading = None

    # precompute a simple heading detector for section hints
    def section_of(idx: int) -> str:
        # search backwards for the closest heading-ish sentence
        for j in range(idx, -1, -1):
            t, _, _, _ = sents_with_spans[j]
            if HEADING_RE.match(t) and len(t) <= 80:
                return t.strip()
        return latest_heading or ""

    while i < n:
        cur_texts, cur_len, j = [], 0, i
        while j < n:
            t, s0, s1, _ = sents_with_spans[j]
            add_len = (1 if cur_len > 0 else 0) + len(t)
            if cur_texts and cur_len + add_len > max_chars:
                break
            cur_texts.append(t)
            cur_len += add_len
            j += 1

        text = "\n".join(cur_texts)
        span_start = sents_with_spans[i][1]
        span_end   = sents_with_spans[j-1][2]
        section_hint = section_of(i)

        chunks.append({
            "text": text,
            "sent_start": i,
            "sent_end": j,          # exclusive
            "span_start": span_start,
            "span_end": span_end,
            "section_hint": section_hint,
        })

        if j >= n: break
        i = max(j - overlap_sents, i + 1)

    return chunks

def structure_aware_chunk_records(
    raw_text: str,
    source: str,
    title: str = None,
    language: str = "zh",
    max_chars: int = 1200,
    overlap_sents: int = 2,
) -> List[Dict]:
    """
    Full pipeline: clean → sentence spans → chunks → records with metadata.
    """
    cleaned = clean_pdf_text(raw_text)
    sents = split_sentences_with_offsets(cleaned)
    chunks = chunk_by_sentences_with_meta(sents, max_chars=max_chars, overlap_sents=overlap_sents)

    doc_id = str(uuid.uuid4())  # or a stable hash if you want deterministic IDs
    now = dt.datetime.utcnow().isoformat()+"Z"

    records = []
    for i, ch in enumerate(chunks):
        records.append({
            "id": f"{doc_id}:{i}",
            "text": ch["text"],
            "metadata": {
                "doc_id": doc_id,
                "source": source,
                "title": title,
                "language": language,
                "chunk_index": i,
                "section_path": [ch["section_hint"]] if ch["section_hint"] else [],
                "span_start": ch["span_start"],
                "span_end": ch["span_end"],
                "sent_start": ch["sent_start"],
                "sent_end": ch["sent_end"],
                "ingested_at": now,
            }
        })
    return records
with open("../data_processing/output_ml_zzh.txt","r",encoding="utf-8") as f:
    raw = f.read()

records = structure_aware_chunk_records(
    raw, source="./data_processing/output_ml_zzh.txt",
    title="机器学习——周志华（清洗后）",
    max_chars=600, overlap_sents=2
)

# For compatibility with your current code:
chunks = [r["text"] for r in records]
metas  = [r["metadata"] for r in records]
ids    = [r["id"] for r in records]

print(chunks[0])
print(metas[0])
print(ids[0])

def sha256(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()

def ingest_document(records, embed_model, outdir):
    """
    records: output of structure_aware_chunk_records(...)
             [{ "id": "...", "text": "...", "metadata": {...} }, ...]
    """
    os.makedirs(outdir, exist_ok=True)
    recs_path = os.path.join(outdir, "index_records.jsonl")
    emb_path  = os.path.join(outdir, "embeddings.npy")
    mani_path = os.path.join(outdir, "manifest.json")

    # manifest to avoid duplicate re-ingest
    manifest = json.loads(open(mani_path).read()) if os.path.exists(mani_path) else {}

    # doc key (source) and content hash for dedupe
    source = records[0]["metadata"]["source"]
    cleaned_concat = "\n\n".join([r["text"] for r in records])
    content_hash = sha256(cleaned_concat)

    if source in manifest and manifest[source]["content_hash"] == content_hash:
        # already ingested
        return manifest[source]["doc_id"]

    # embed
    chunks = [r["text"] for r in records]
    embs = embed_model.encode(chunks, prompt_name="document", normalize_embeddings=True).astype(np.float32)

    # append records
    with open(recs_path, "a", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # append embeddings
    if os.path.exists(emb_path):
        old = np.load(emb_path)
        cat = np.concatenate([old, embs], axis=0)
        np.save(emb_path, cat)
    else:
        np.save(emb_path, embs)

    total = np.load(emb_path).shape[0]
    start = total - embs.shape[0]
    manifest[source] = {
        "doc_id": records[0]["metadata"]["doc_id"],
        "content_hash": content_hash,
        "rows": [start, total]   # [start, end)
    }
    with open(mani_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    return records[0]["metadata"]["doc_id"]


    

ingest_document(records, embed_model, outdir)