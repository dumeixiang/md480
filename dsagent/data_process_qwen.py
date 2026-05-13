#import docx2txt
import torch
import json
from transformers import AutoTokenizer, AutoModelForCausalLM


with open("./data_processing/output.txt", "r", encoding="utf-8") as f:
    text=f.read()

def chunk_text(text, chunk_size=500, overlap=100):
    chunks = []
    for i in range(0, len(text), chunk_size - overlap):
        chunks.append(text[i:i+chunk_size])
    return chunks

chunks = chunk_text(text)
print("Chunks:", len(chunks))
print("First chunk:\n", chunks[2])

# model part
model_name = "Qwen/Qwen2.5-7B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    dtype="auto",
    device_map="auto"

)

def generate_examples(chunk, idx):
    prompt = f"""
你是一个数据生成助手。请基于文本生成数据科学领域的问答对。

要求：
1. 生成五个数据科学领域问答对（每个包含"问题"和"回答"）
2. 避免综述性问题，例如"本章主要内容是什么"
3. 只输出JSON格式，不要有任何其他文字

文本：
{chunk}

严格按照一下格式，只输出以下JSON格式：
{{
  "问答对": [
    {{"问题": "", "回答": ""}},
    {{"问题": "", "回答": ""}},
    {{"问题": "", "回答": ""}},
    {{"问题": "", "回答": ""}},
    {{"问题": "", "回答": ""}}
  ]
}}
"""

    # Encode prompt
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    # Generate output
    outputs = model.generate(
        **inputs,
        max_new_tokens=1000,
        temperature=0.7,
        top_p=0.9,
        do_sample=True
    )

    # Decode result
    full_result=tokenizer.decode(outputs[0], skip_special_tokens=True)
    result=full_result.replace(prompt,"").strip()

    return result

# Example: build dataset
dataset = []
for i, chunk in enumerate(chunks):  # test with first 5 chunks
    output = generate_examples(chunk, i)
    dataset.append({
        "instruction": f"{i+1} ",
        "input": chunk,
        "output": output
    })

with open("book_train_qwen_tmux.jsonl", "w", encoding="utf-8") as f:
    for ex in dataset:
        f.write(json.dumps(ex, ensure_ascii=False) + "\n")

print("✅ Generated", len(dataset), "training entries with Qwen")