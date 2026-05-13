import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM
from sentence_transformers import SentenceTransformer, CrossEncoder
import json
from transformers import pipeline
from rag_retrieve import retrieve,load_index
import re

#rag model
embed_model = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B")
reranker = CrossEncoder("BAAI/bge-reranker-large", device="cuda")

#inference model
lm_model_name = "mistralai/Mistral-7B-Instruct-v0.3"
#"mistralai/Mixtral-8x7B-Instruct-v0.1" #"meixiang123/mistral-7b-sft-lora-dsdomain-cn" #"Qwen/Qwen3-0.6B"#
#model_name = "mistralai/Mistral-7B-v0.1"
pipe = pipeline(
    "text-generation",
    model=lm_model_name,
    torch_dtype="auto",
    device_map="auto"
)

model = pipe.model
tokenizer = pipe.tokenizer
model.eval()

#low prob for generation
@torch.no_grad()
def generate_with_confidence(prompt: str, max_new_tokens=128, temperature=0.3, top_p=0.9):
    """
    Returns (answer_text, conf_logp in [0,1], tokens_used)
    conf_logp ~= exp(mean logprob of chosen tokens)
    """
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    out = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=temperature,
        top_p=top_p,
        return_dict_in_generate=True,
        output_scores=True
    )
    # decode
    gen_ids = out.sequences[0][inputs.input_ids.shape[1]:]  # new tokens only
    answer = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    if not answer:
        answer = tokenizer.decode(gen_ids, skip_special_tokens=False).strip()

    # compute mean logprob over generated tokens
    # scores[t] is logits for token t (after softmax if we compute), choose the token actually generated
    scores = out.scores  # list of [vocab] tensors length == len(gen_ids)

    logps = []
    for t, logits in enumerate(scores):
        probs = torch.softmax(logits[0], dim=-1)
        tok_id = gen_ids[t].item()
        p = probs[tok_id].clamp_min(1e-12)
        logps.append(torch.log(p).item())

    if len(logps) == 0:
        conf = 0.0
    else:
        mean_logp = float(np.mean(logps))
        conf = float(np.exp(mean_logp))  # maps to (0,1]
    return answer, conf, len(gen_ids)

def normalize_txt(s: str) -> str:
    s = s.strip()
    s = re.sub(r"\s+", " ", s)
    return s

# cheap consistency signal
@torch.no_grad()
def agreement_score(prompt: str, n=3, max_new_tokens=96):
    outs = []
    for _ in range(n):
        ans, _, _ = generate_with_confidence(prompt, max_new_tokens=max_new_tokens, temperature=0.6, top_p=0.9)
        outs.append(normalize_txt(ans))
    # majority agreement ratio
    from collections import Counter
    c = Counter(outs)
    most = c.most_common(1)[0][1]
    return most / n

# hedging luange 
HEDGE_PATTERNS = [
    r"不确定", r"可能", r"大概", r"好像", r"我不清楚", r"我不确定",
    r"not sure", r"maybe", r"perhaps", r"might", r"unsure"
]

def hedge_penalty(answer: str) -> float:
    for pat in HEDGE_PATTERNS:
        if re.search(pat, answer, flags=re.IGNORECASE):
            return 0.2  # subtract from confidence
    return 0.0

#confidence = 0.6 * conf_logp + 0.3 * agreement - hedge_penalty
#uncertainty = 1 - confidence
#trigger RAG if uncertainty ≥ τ  (e.g., τ=0.4)


def build_rag_prompt(query, retrieved):
    lines = []
    for r in retrieved:
        m = r["metadata"]
        title = m.get("title") or os.path.basename(m["source"])
        cite = f"{title} §{m['chunk_index']} [{m['span_start']}–{m['span_end']}]"
        lines.append(f"- ({cite}) {r['text']}")
    ctx = "\n".join(lines)
    return (
        "以下为与问题相关的材料，请仅基于材料作答，并在末尾给出所用节号（如 §12, §18）。\n"
        f"{ctx}\n\n"
        f"问题：{query}\n"
        "请用准确的一段话回答，并在末尾给出引用。"
    )

def answer_with_rag(query, k=4, overfetch=60, where=None, max_new_tokens=256):

    ids, texts, metas, embs = load_index("rag_index_test")
    retrieved = retrieve(query, ids, texts, metas, embs, embed_model, reranker,
                         k=k, overfetch=overfetch, where=where)
    prompt = build_rag_prompt(query, retrieved)
    ans, _, _ = generate_with_confidence(prompt, max_new_tokens=max_new_tokens, temperature=0.3, top_p=0.9)
    return ans, retrieved

def answer_with_uncertainty_gate(query: str,
                                 tau: float = 0.4,
                                 max_new_tokens_sft: int = 128,
                                 where=None):
    # Step A: SFT-only attempt
    sft_prompt = f"请用一句话准确地回答以下问题：{query}"
    sft_ans, conf_logp, _ = generate_with_confidence(sft_prompt, max_new_tokens=max_new_tokens_sft, temperature=0.3, top_p=0.9)

    # Step B: extra signals
    agree = agreement_score(sft_prompt, n=3, max_new_tokens=min(96, max_new_tokens_sft))
    conf = 0.6 * conf_logp + 0.3 * agree - hedge_penalty(sft_ans)
    conf = max(0.0, min(1.0, conf))
    uncertainty = 1.0 - conf

    used_rag = False
    retrieved = None
    final_ans = sft_ans

    # Step C: trigger RAG if uncertain
    if uncertainty >= tau:
        used_rag = True
        final_ans, retrieved = answer_with_rag(
            query, k=4, overfetch=60,
            where=where or {"language":"zh"},
            max_new_tokens=256
        )

    return {
        "answer": final_ans,
        "used_rag": used_rag,
        "uncertainty": uncertainty,
        "conf_logp": conf_logp,
        "agreement": agree,
        "sft_answer": sft_ans,
        "retrieved": retrieved  # None if not used
    }
query = "谁把机器学习划分为“机械学习”“示教学习”“类比学习”和“归纳学习”？"

res = answer_with_uncertainty_gate(query, tau=0.4, where={"language":"zh"})
print(f"Used RAG? {res['used_rag']}  | uncertainty={res['uncertainty']:.2f}  "
      f"(conf_logp={res['conf_logp']:.2f}, agreement={res['agreement']:.2f})\n")
print(res["answer"])
if res["used_rag"]:
    for r in res["retrieved"]:
        m = r["metadata"]
        print(f"- {m.get('title') or m['source']} §{m['chunk_index']} [{m['span_start']}–{m['span_end']}]")