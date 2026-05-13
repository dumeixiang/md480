
import json, os, re, hashlib
from typing import List, Dict, Any

MEM_PATH = os.path.join(os.path.dirname(__file__), "memory.jsonl")

def _ensure_file():
    if not os.path.exists(MEM_PATH):
        with open(MEM_PATH, "w", encoding="utf-8") as f:
            pass

def add_experience(entry: Dict[str, Any]):
    _ensure_file()
    with open(MEM_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")

def _tokenize(text:str):
    return set(re.findall(r"[A-Za-z_]+", text.lower()))

def retrieve_hints(error_text: str, top_k:int=3) -> List[Dict[str, Any]]:
    """
    Super simple retrieval by token overlap with past error messages.
    """
    _ensure_file()
    q = _tokenize(error_text)
    scored = []
    with open(MEM_PATH, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except:
                continue
            e = obj.get("error","")
            toks = _tokenize(e)
            overlap = len(q & toks)
            if overlap > 0:
                scored.append((overlap, obj))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [o for _,o in scored[:top_k]]
