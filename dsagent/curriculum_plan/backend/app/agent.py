import json
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
import re

# should be defined above this class.
## logic to deal with json

from .prompts import (
    system_brief, system_curriculum, system_expand_week,
    fewshot_brief, fewshot_curriculum, fewshot_expand_week,
)

def extract_json_object(text: str) -> str:
    """
    Extract the first top-level JSON object from a text string.
    This is defensive against models that add extra commentary, markdown, etc.
    """
    # Remove common markdown fences if present
    text = text.strip()
    if text.startswith("```"):
        # Remove ```json or ``` and ending ```
        text = re.sub(r"^```[a-zA-Z]*\n?", "", text)
        text = re.sub(r"\n?```$", "", text).strip()

    # Find the first '{' and the last '}' – crude but effective for our use case
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError(f"No JSON object found in text:\n{text[:300]}")

    candidate = text[start:end + 1]
    return candidate


def repair_json(json_str: str) -> str:
    """
    Best-effort cleanup of common LLM JSON issues:
    - Remove JS-style comments
    - Remove trailing commas before } or ]
    - Insert missing commas between }/] and the next key/object/array
    - Auto-close unbalanced [] and {}
    """
    s = json_str

    # Remove // line comments
    s = re.sub(r"//.*", "", s)

    # Remove /** */ comments
    s = re.sub(r"/\*[\s\S]*?\*/", "", s)

    # Remove trailing commas before } or ]
    s = re.sub(r",(\s*[}\]])", r"\1", s)

    # Insert missing commas between a closing } or ] and the next "key"
    # e.g. ] "final_deliverable": -> ], "final_deliverable":
    s = re.sub(r'([\]\}])\s*(")', r'\1,\2', s)

    # Insert missing commas between } or ] and next { or [
    # e.g. } { -> }, {   and   ] [ -> ], [
    s = re.sub(r'([\]\}])\s*([\{\[])', r'\1,\2', s)

    # --- Auto-close brackets/braces if truncated ---

    open_sq = s.count("[")
    close_sq = s.count("]")
    if open_sq > close_sq:
        s += "]" * (open_sq - close_sq)

    open_curly = s.count("{")
    close_curly = s.count("}")
    if open_curly > close_curly:
        s += "}" * (open_curly - close_curly)

    return s


class CurriculumAgent:
    def __init__(self, model_name: str):
        """
        Load tokenizer + quantized model once and reuse across calls.
        """
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16  # or torch.float16
        )

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=quant_config,
            device_map="auto"
        )

    # ---------- core LLM call ----------

    def run_llm(self, messages, max_new_tokens: int = 500, temperature: float = 0.4) -> str:
        """
        Takes a list of chat messages and returns the model's text completion
        (prompt stripped, only the generated part).
        """
        prompt_text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        inputs = self.tokenizer(
            prompt_text,
            return_tensors="pt",
            truncation=True,
            max_length=2048
        ).to(self.model.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=True,
                top_p=0.9
            )

        input_len = inputs["input_ids"].shape[-1]
        generated_ids = outputs[0][input_len:]
        text = self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
        return text

    # ---------- step 1: CREATE_BRIEF ----------

    def create_brief(self, user_description: str) -> dict:
        messages = [
            system_brief,
            *fewshot_brief,
            {
                "role": "user",
                "content": f"""
TASK_TYPE: CREATE_BRIEF

{user_description}

Please return ONLY BRIEF_JSON as a valid JSON object.
"""
            }
        ]

        text = self.run_llm(messages)
        json_str = extract_json_object(text)
        json_str = repair_json(json_str)
        print("RAW JSON STR (first 600 chars):\n", json_str[:600])
        data = json.loads(json_str)  # expects {"BRIEF_JSON": {...}}
        brief = data["BRIEF_JSON"]
        return brief

    # ---------- step 2: CREATE_CURRICULUM ----------

    def create_curriculum(self, brief_json: dict) -> dict:
        brief_str = json.dumps(brief_json, indent=2)

        messages = [
            system_curriculum,
            *fewshot_curriculum,
            {
                "role": "user",
                "content": f"""
TASK_TYPE: CREATE_CURRICULUM

BRIEF_JSON:
{brief_str}

Please return ONLY CURRICULUM_JSON as a valid JSON object.
"""
            }
        ]

        text = self.run_llm(messages)
        json_str = extract_json_object(text)
        json_str = repair_json(json_str)
        print("RAW JSON STR:\n", json_str)
        data = json.loads( json_str)  # expects {"CURRICULUM_JSON": {...}}
        curriculum = data["CURRICULUM_JSON"]
        return curriculum

    # ---------- step 3: EXPAND_WEEK ----------

    def expand_week(self, curriculum_json: dict, week_number: int) -> dict:
        curr_str = json.dumps(curriculum_json, indent=2)
        
        messages = [
            system_expand_week,
            *fewshot_expand_week,
            {
                "role": "user", 
                "content": f"""
    TASK_TYPE: EXPAND_WEEK

    CURRICULUM_JSON:
    {curr_str}

    target_week_number: {week_number}

    Please return ONLY WEEK_DETAIL_JSON as a valid JSON object.
    IMPORTANT: Ensure the JSON is complete and properly closed with all brackets.
    """
            }
        ]
        
        max_retries = 2
        for attempt in range(max_retries + 1):
            try:
                text = self.run_llm(messages, max_new_tokens=800)  # Increased tokens
                json_str = extract_json_object(text)
                json_str = repair_json(json_str)
                print(f"RAW JSON STR (attempt {attempt}):\n", json_str[:600])
                data = json.loads(json_str)
                week_detail = data["WEEK_DETAIL_JSON"]
                return week_detail
                
            except (json.JSONDecodeError, KeyError) as e:
                print(f"JSON parsing failed on attempt {attempt}: {e}")
                if attempt < max_retries:
                    print("Retrying with more tokens...")
                    continue
                else:
                    print("Max retries exceeded. Returning partial data.")
                    # Return a minimal valid structure to avoid crashing
                    return {
                        "week_number": week_number,
                        "sessions": []
                    }
    # ---------- convenience: full pipeline ----------

    def build_full_plan(self, user_description: str, weeks_to_expand=(1,)) -> dict:
        """
        Runs the full pipeline:
        1) CREATE_BRIEF
        2) CREATE_CURRICULUM
        3) EXPAND_WEEK for selected weeks (default: only week 1)
        """
        brief = self.create_brief(user_description)
        curriculum = self.create_curriculum(brief)

        weeks = {}
        for w in weeks_to_expand:
            weeks[w] = self.expand_week(curriculum, w)

        project = {
            "brief": brief,
            "curriculum": curriculum,
            "weeks": weeks
        }
        return project