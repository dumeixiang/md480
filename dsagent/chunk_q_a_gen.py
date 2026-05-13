import torch
import json
from transformers import AutoTokenizer, AutoModelForCausalLM
from txt_chunking import structure_aware_chunks

def chunk_text(text, chunk_size, overlap):
  with open(text, "r", encoding="utf-8") as f:
    raw = f.read()
  
  chunks = structure_aware_chunks(raw, chunk_size, overlap)
  return chunks


# 
prompt_templates = {
    "doc_qa": """
你是一个数据生成助手。请基于提供的文本片段，结合你的专业知识，生成高质量的数据科学领域问答对。 

要求： 
1. 生成十个数据科学领域问答对（每个包含"问题"和"回答"）
2. 避免综述性问题，例如"本章主要内容是什么"
3. 问题要基于文本内容，但回答可以结合你的专业知识进行扩展和深化
4. 避免简单的文本摘录，要创建有深度的问答
5. 确保问题与文本相关，但回答可以提供更全面的解释
6. 只输出JSON格式，不要有任何其他文字

文本：
{chunk}

严格按照以下格式，只输出以下JSON格式：
{{
  "问答对": [
    {{"问题": "", "回答": ""}},
    {{"问题": "", "回答": ""}},
    {{"问题": "", "回答": ""}},
    {{"问题": "", "回答": ""}},
    {{"问题": "", "回答": ""}},
    {{"问题": "", "回答": ""}},
    {{"问题": "", "回答": ""}},
    {{"问题": "", "回答": ""}},
    {{"问题": "", "回答": ""}},
    {{"问题": "", "回答": ""}}
  ]
}}
""",

    "llm_a": """
你是一个数据生成助手。请基于提供的文本片段，结合你的专业知识，生成高质量的数据科学领域问答对。 

要求： 
1. 生成十个数据科学领域问答对（每个包含"问题"和"回答"）
2. 避免综述性问题，例如"本章主要内容是什么"
3. 问题要基于文本内容，但回答可以结合你的专业知识进行扩展和深化
4. 避免简单的文本摘录，要创建有深度的问答
5. 确保问题与文本相关，但回答可以提供更全面的解释
6. 只输出JSON格式，不要有任何其他文字

文本：
{chunk}

严格按照一下格式，只输出以下JSON格式：
{{
  "问答对": [
    {{"问题": "", "回答": ""}},
    {{"问题": "", "回答": ""}},
    {{"问题": "", "回答": ""}},
    {{"问题": "", "回答": ""}},
    {{"问题": "", "回答": ""}},
    {{"问题": "", "回答": ""}},
    {{"问题": "", "回答": ""}},
    {{"问题": "", "回答": ""}},
    {{"问题": "", "回答": ""}},
    {{"问题": "", "回答": ""}}
  ]
}}
""",

    "llm_qa": """
作为数据科学导师，请创建概念解释型的问答对。

要求：
1. 生成十个数据科学领域问答对（每个包含"问题"和"回答"）
2. 避免综述性问题，例如"本章主要内容是什么"
3. 问题要基于文本内容可以扩展，回答结合你的专业知识进行扩展和深化，提供更全面的解释
4. 避免简单的文本摘录，要创建有深度的问答
5. 只输出JSON格式，不要有任何其他文字

文本：
{chunk}

严格按照一下格式，只输出以下JSON格式：
{{
  "问答对": [
    {{"问题": "", "回答": ""}},
    {{"问题": "", "回答": ""}},
    {{"问题": "", "回答": ""}},
    {{"问题": "", "回答": ""}},
    {{"问题": "", "回答": ""}},
    {{"问题": "", "回答": ""}},
    {{"问题": "", "回答": ""}},
    {{"问题": "", "回答": ""}},
    {{"问题": "", "回答": ""}},
    {{"问题": "", "回答": ""}}
  ]
}}
"""
}

model_dict = {
    "Qwen2.5-7B": "Qwen/Qwen2.5-7B-Instruct",
    #"Llama-8B": "meta-llama/Llama-3.2-8B-Instruct",
    "Mixtral":"mistralai/Mixtral-8x7B-Instruct-v0.1",
}

# chunking 
text="./data_processing/output.txt"
chunk_size=500
overlap=100

chunks=chunk_text(text,chunk_size,overlap)
chunks=chunks[:2]

print("Chunks:", len(chunks))
print("First chunk:\n", chunks[1])

dataset = []

for model_name in model_dict.values():
  tokenizer = AutoTokenizer.from_pretrained(model_name)
  model = AutoModelForCausalLM.from_pretrained(
      model_name,
      dtype="auto",
      device_map="auto"

  )
  for chunk_idx,chunk in enumerate(chunks):
    for prompt_name, prompt_template in prompt_templates.items():

      prompt = prompt_template.format(chunk=chunk)

      inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

      outputs = model.generate(
          **inputs,
          max_new_tokens=500,
          temperature=0.7,
          top_p=0.9,
          do_sample=True
      )

      # Decode result
      full_result=tokenizer.decode(outputs[0], skip_special_tokens=True)
      output=full_result.replace(prompt,"").strip()

      dataset.append({
          "instruction": f"{chunk_idx+1} ",
          "input": chunk,
          "prompt_name":prompt_name,
          "model":model_name,
          "output": output
      })

with open("all_prompts_models.jsonl", "w", encoding="utf-8") as f:
  for ex in dataset:
      f.write(json.dumps(ex, ensure_ascii=False) + "\n")

print("✅ Generated", len(dataset), "training entries with across all models and prompts")