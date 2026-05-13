import re
from typing import List, Tuple

# ---------- 1) PDF artifact cleanup ----------
def clean_pdf_text(text: str) -> str:
    # Remove explicit page markers like "=== Page 18 ==="
    text = re.sub(r"\n?===\s*Page\s*\d+\s*===\n?", "\n", text, flags=re.IGNORECASE)

    # Remove lines containing production artifacts like "正文.indd" and adjacent timestamps
    text = re.sub(r".*?正文\.indd.*", "", text)
    text = re.sub(r"\b\d{4}/\d{1,2}/\d{1,2}\s+\d{1,2}:\d{2}(:\d{2})?\b", "", text)

    # Remove lines that are just page numbers or stray small integers
    # (single digit lines or 1–3 digit lines alone)
    def _drop_number_only_lines(block: str) -> str:
        kept = []
        for line in block.splitlines():
            if re.fullmatch(r"\s*\d{1,3}\s*", line):
                continue
            kept.append(line)
        return "\n".join(kept)

    text = _drop_number_only_lines(text)

    # Normalize weird intra-word newlines/spaces created by PDF extraction:
    # collapse multiple spaces, convert multiple blank lines to a single blank line.
    # But first, join lines where a Chinese char is split by a newline.
    text = re.sub(r"([^\x00-\x7F])\s*\n\s*([^\x00-\x7F])", r"\1\2", text)   # join CJK lines
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)  # keep paragraph breaks as double newline

    # Trim extra spaces around newlines
    text = re.sub(r"[ \t]*\n[ \t]*", "\n", text)

    # Remove leftover multiple blank lines again
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


# ---------- 2) Sentence splitting (ZH + EN) ----------
# Protect enumeration like 1.1.1 to avoid splitting on dots inside numbers
_ENUM_PLACEHOLDER = "§§ENUMDOT§§"
_ENUM_RE = re.compile(r"(?<!\d)(\d+(?:\.\d+){1,})(?!\d)")

def _protect_enumerations(s: str) -> str:
    return _ENUM_RE.sub(lambda m: m.group(1).replace(".", _ENUM_PLACEHOLDER), s)

def _restore_enumerations(s: str) -> str:
    return s.replace(_ENUM_PLACEHOLDER, ".")

ZH_END = "。！？；"
EN_END = r"\.\?\!;"

# A line is a heading if it looks like "第1章", "第 一 章", or "1.1", "1.1.1", etc.
HEADING_RE = re.compile(
    r"^\s*(第\s*[一二三四五六七八九十零百千万\d]+\s*章|(\d+(\.\d+){0,3})\s+|^\d+\s*)"
)

def split_sentences(text: str) -> List[str]:
    # Work paragraph by paragraph to respect headings
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    sentences: List[str] = []

    for p in paragraphs:
        # If the whole paragraph is a heading-ish line, keep as one sentence
        if HEADING_RE.match(p) and len(p) <= 80:
            sentences.append(p)
            continue

        s = _protect_enumerations(p)

        # Insert a splitter token after end punctuation (ZH + EN)
        # Use a rare token to split on later
        s = re.sub(f"([{ZH_END}])", r"\1<eos>", s)
        s = re.sub(r"([\.!\?;])(?!\d)", r"\1<eos>", s)  # EN, avoid numbers like 3.14

        parts = [x.strip() for x in s.split("<eos>") if x.strip()]
        parts = [_restore_enumerations(x) for x in parts]

        sentences.extend(parts)

    # Merge a heading with its immediate following sentence to keep context
    merged: List[str] = []
    i = 0
    while i < len(sentences):
        cur = sentences[i]
        if HEADING_RE.match(cur) and i + 1 < len(sentences):
            merged.append(cur + "\n" + sentences[i + 1])
            i += 2
        else:
            merged.append(cur)
            i += 1
    return merged


# ---------- 3) Chunk by sentences with sentence-level overlap ----------
def chunk_by_sentences(
    sentences: List[str],
    max_chars: int = 1200,         # adjust to your tokenizer budget if needed
    overlap_sents: int = 2
) -> List[str]:
    chunks = []
    i = 0
    n = len(sentences)

    while i < n:
        cur = []
        cur_len = 0
        j = i
        while j < n:
            s = sentences[j]
            if cur and cur_len + 1 + len(s) > max_chars:
                break
            cur.append(s)
            cur_len += (len(s) + (1 if cur_len > 0 else 0))
            j += 1
        chunks.append("\n".join(cur))

        if j >= n:
            break

        # Overlap by sentences (don’t cut sentences)
        i = max(j - overlap_sents, i + 1)

    return chunks

# ---------- Convenience wrapper you can call ----------
def structure_aware_chunks(raw_text: str, max_chars=1200, overlap_sents=2) -> List[str]:
    cleaned = clean_pdf_text(raw_text)
    sents = split_sentences(cleaned)
    return chunk_by_sentences(sents, max_chars=max_chars, overlap_sents=overlap_sents)

with open("../data_processing/output.txt", "r", encoding="utf-8") as f:
    raw = f.read()

chunks = structure_aware_chunks(raw, max_chars=600, overlap_sents=2)
# print("Chunks:", len(chunks))
# print("Sample chunk:\n", chunks[0])
# print("Sample chunk:\n", chunks[1])
# print("Sample chunk:\n", chunks[2])