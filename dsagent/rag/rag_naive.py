import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM
from sentence_transformers import SentenceTransformer
import json
from transformers import pipeline
from sentence_transformers import CrossEncoder

#data prep
with open("../data_processing/output_ml_zzh.txt", "r", encoding="utf-8") as f:
    text=f.read()

def chunk_text(text, chunk_size=500, overlap=100):
    chunks = []
    for i in range(0, len(text), chunk_size - overlap):
        chunks.append(text[i:i+chunk_size])
    return chunks

chunks = chunk_text(text)
print("Chunks:", len(chunks))
print("First chunk:\n", chunks[2])

# Load embedding model
embed_model = SentenceTransformer('Qwen/Qwen3-Embedding-0.6B')

# Load language model
lm_model_name = "meixiang123/mistral-7b-sft-lora-dsdomain-cn" #"Qwen/Qwen3-0.6B"#
#model_name = "mistralai/Mistral-7B-v0.1"
pipe = pipeline(
    "text-generation",
    model=lm_model_name,
    torch_dtype="auto",
    device_map="auto"
)

# embedding and indexing
chunk_embeddings = embed_model.encode(chunks, prompt_name="document",normalize_embeddings=True).astype(np.float32)
print(f"Created embeddings with shape: {chunk_embeddings.shape}")

# retrieve
reranker_name="BAAI/bge-reranker-large"
reranker=CrossEncoder(reranker_name,device="cuda")

def retrieve(query, k, overfecth):
    query_embedding = embed_model.encode([query], prompt_name="query",normalize_embeddings=True)[0].astype(np.float32)
    similarities = np.dot(chunk_embeddings, query_embedding)
    #similarities = similarities / (np.linalg.norm(chunk_embeddings, axis=1) * np.linalg.norm(query_embedding))
    top_indices=np.argpartition(similarities,-overfecth)[-overfecth:]
    top_indices = top_indices[np.argsort(similarities[top_indices])][::-1]  
    
    candidates=[chunks[i] for i in top_indices]
    pairs=[[query,c] for c in candidates]
    ce_scores=reranker.predict(pairs,convert_to_numpy=True)

    order = np.lexsort((-similarities[top_indices],-ce_scores))
    top=order[:k]

    results = [(candidates[i], float(ce_scores[i])) for i in top]

    return results
# test

query = "谁把机器学习划分为“机械学习”“示教学习”“类比学习”和“归纳学习？"
results = retrieve(query, k=3, overfecth=50)

print(f"Query: {query}\n")
for i, (chunk, score) in enumerate(results):
    print(f"Result {i+1} (score: {score:.3f}):\n{chunk}\n")

# generate

# def generate_with_context(prompt, context_chunks, k=3, max_new_tokens=256):
#     # Build context section
#     context = "\n".join([f"- {chunk}" for chunk in context_chunks])
    
#     # Construct a plain prompt
#     full_prompt = f"""以下是一些与机器学习相关的背景信息：{context}
#     基于上述信息，请用一句话准确地回答以下问题：{prompt}"""
    
#     # Call text-generation pipeline
#     outputs = pipe(
#         full_prompt,
#         max_new_tokens=max_new_tokens,
#         do_sample=True,
#         temperature=0.7,
#         top_k=50,
#         top_p=0.95
#     )
    
#     # Extract generated text
#     answer = outputs[0]["generated_text"][len(full_prompt):].strip()
#     return answer

# def generate_without_context(query: str, max_new_tokens: int = 100) -> str:
#     """
#     Generate an answer for the given query using a base or SFT model,
#     without chat templates or external context.
#     """

#     # Create a clear natural-language instruction
#     prompt = f"""请用一句话准确地回答以下问题：{query}"""

#     # Run the text-generation pipeline
#     outputs = pipe(
#         prompt,
#         max_new_tokens=max_new_tokens,
#         temperature=0.7,
#         top_k=50,
#         top_p=0.95,
#         do_sample=True,
#     )

#     # Extract the generated continuation (remove echoed prompt)
#     generated_text = outputs[0]["generated_text"]
#     answer = generated_text[len(prompt):].strip()

#     return answer



# def rag_answer(query, k):
#     results = retrieve(query, k)
#     context_chunks = [chunk for chunk, _ in results]
#     answer = generate_with_context(query, context_chunks,512)
#     return answer, results

# test_queries = [
#     "谁把机器学习划分为“机械学习”“示教学习”“类比学习”和“归纳学习？",
#     "在二十世纪八十年代,“从样例中学习”的一大主流是符号主义学习,有哪些代表",
#     "谁提出了“流动推销员问题”？",
# ]

# for query in test_queries:
#     print("=" * 60)
#     print(f"Query: {query}\n")
    
#     # Without RAG
#     print("WITHOUT RAG:")
#     answer_no_rag = generate_without_context(query)
#     print(f"{answer_no_rag}\n")
    
#     # With RAG
#     print("WITH RAG:")
#     answer_rag, retrieved = rag_answer(query, 2)
    
#     print("Retrieved chunks:")
#     for i, (chunk, score) in enumerate(retrieved):
#         print(f"  {i+1}. (score: {score:.3f}) {chunk}...")
    
#     print(f"\nGenerated answer:")
#     print(f"{answer_rag}\n")