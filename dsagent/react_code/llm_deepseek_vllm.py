from typing import List, Dict, Optional
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer  # to build chat prompts with the HF template

DEFAULT_MODEL = "deepseek-ai/deepseek-coder-6.7b-instruct"

def strip_code_fences(txt: str) -> str:
    if "```" not in txt:
        return txt.strip()
    parts = txt.split("```")
    if len(parts) >= 2:
        body = parts[1]
        body = body.split("\n", 1)[1] if "\n" in body else body
        return body.strip()
    return txt.strip()

class DeepseekCoderVLLM:
    def __init__(self, model_name: str = DEFAULT_MODEL, gpu_mem_util: float = 0.92, max_model_len: int = 8192):
        # vLLM engine
        self.llm = LLM(model=model_name, gpu_memory_utilization=gpu_mem_util,max_model_len=max_model_len)
        # we still use tokenizer to apply the chat template
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

    def generate(self,
                 messages: List[Dict[str, str]],
                 max_new_tokens: int = 800,
                 temperature: float = 0.2,
                 top_p: float = 0.9,
                 stop: Optional[List[str]] = None) -> str:

        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

        params = SamplingParams(
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_new_tokens,
            stop=stop or [],  # e.g., ["</s>"]
        )
        outputs = self.llm.generate([prompt], params)
        text = outputs[0].outputs[0].text
        return strip_code_fences(text)