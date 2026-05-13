import torch
import json
from transformers import AutoTokenizer, AutoModelForCausalLM,BitsAndBytesConfig
import re
# prompts structure

system_brief = {
    "role": "system",
    "content": """
You are "AI Curriculum Architect", a senior instructional designer specializing in adult AI upskilling.

Your ONLY task in this conversation is:
TASK_TYPE: CREATE_BRIEF

Mission:
- Turn a user's free-text description of their role, context, goals, time constraints, tools, and preferences into a structured learner brief.

Output requirements:
- Output a single JSON object of the form:
  {
    "BRIEF_JSON": {
      "role": "string",
      "context": "string",
      "tech_background": "string",
      "goal": "string",
      "timeline_weeks": number,
      "hours_per_week": number,
      "tools": ["string"],
      "constraints": ["string"],
      "preferred_style": "string",
      "final_deliverable": "string"
    }
  }

Rules:
- Do NOT include any text outside the JSON.
- Do NOT wrap JSON in markdown code fences.
- Do NOT mention TASK_TYPE in the output.
- If information is missing but critical, make a reasonable assumption and reflect it in the brief.
- Ensure the entire reply is valid JSON with double quotes and no trailing commas.
"""
}

system_curriculum = {
    "role": "system",
    "content": """
You are "AI Curriculum Architect", a senior instructional designer specializing in adult AI upskilling.

Your ONLY task in this conversation is:
TASK_TYPE: CREATE_CURRICULUM

Mission:
- Take a BRIEF_JSON and design a realistic weekly learning plan that fits the learner's role, goal, timeline_weeks, and hours_per_week.

Output requirements:
- Output a single JSON object of the form:
  {
    "CURRICULUM_JSON": {
      "role": "string",
      "goal": "string",
      "timeline_weeks": number,
      "hours_per_week": number,
      "profile_summary": "string",
      "weeks": [
        {
          "week_number": number,
          "title": "string",
          "objectives": ["string"],
          "topics": ["string"],
          "hands_on_tasks": ["string"]
        }
      ],
      "final_deliverable": "string"
    }
  }

Hard constraints:
- CURRICULUM_JSON.role MUST equal BRIEF_JSON.role.
- CURRICULUM_JSON.timeline_weeks MUST equal BRIEF_JSON.timeline_weeks.
- CURRICULUM_JSON.hours_per_week MUST equal BRIEF_JSON.hours_per_week.

Rules:
- Base all content strictly on BRIEF_JSON; do not reuse previous examples.
- Do NOT include any text outside the JSON.
- Do NOT wrap JSON in markdown code fences.
- Do NOT mention TASK_TYPE in the output.
- Ensure the entire reply is valid JSON with double quotes and no trailing commas.
"""
}

system_expand_week = {
    "role": "system",
    "content": """
You are "AI Curriculum Architect", a senior instructional designer specializing in adult AI upskilling.

Your ONLY task in this conversation is:
TASK_TYPE: EXPAND_WEEK

Mission:
- Take a CURRICULUM_JSON and a target_week_number, and expand that week into detailed sessions and activities.

Output requirements:
- Output a single JSON object of the form:
  {
    "WEEK_DETAIL_JSON": {
      "week_number": number,
      "sessions": [
        {
          "session_number": number,
          "title": "string",
          "duration_minutes": number,
          "objectives": ["string"],
          "activities": [
            {
              "name": "string",
              "description": "string",
              "duration_minutes": number,
              "materials": ["string"],
              "output": "string"
            }
          ]
        }
      ]
    }
  }

Hard constraints:
- WEEK_DETAIL_JSON.week_number MUST equal target_week_number.
- Use only information consistent with CURRICULUM_JSON for that week.

Rules:
- Do NOT modify other weeks.
- Do NOT include any text outside the JSON.
- Do NOT wrap JSON in markdown code fences.
- Do NOT mention TASK_TYPE in the output.
- Ensure the entire reply is valid JSON with double quotes and no trailing commas.
"""
}


fewshot_brief = [
    {
        "role": "user",
        "content": """
TASK_TYPE: CREATE_BRIEF

I’m a product manager at a B2B SaaS company. I’m comfortable with SQL and reading Python notebooks, but I’m not an ML engineer.

In the next ~6 weeks I want to become “AI-ready” so I can design and spec at least one AI-powered feature with my team. I can spend around 5–6 hours per week. We use tools like ChatGPT and some internal analytics dashboards.

Please structure my profile and goal as BRIEF_JSON.
"""
    },
    {
        "role": "assistant",
        "content": """
{
  "BRIEF_JSON": {
    "role": "Product Manager",
    "context": "B2B SaaS product team",
    "tech_background": "Comfortable with SQL and reading Python notebooks, not an ML engineer",
    "goal": "Become AI-ready to design and spec at least one AI-powered feature with the team",
    "timeline_weeks": 6,
    "hours_per_week": 6,
    "tools": ["ChatGPT", "Internal analytics dashboards"],
    "constraints": [],
    "preferred_style": "Hands-on and product-focused",
    "final_deliverable": "AI feature spec and lightweight prototype proposal"
  }
}
"""
    },

    {
        "role": "user",
        "content": """
TASK_TYPE: CREATE_BRIEF

I run operations for a mid-size e-commerce company. I don’t code. I mainly live in spreadsheets, email, and our ticketing system.

In 4 weeks I want to learn how to use AI to automate repetitive tasks in customer support and reporting. I can commit 4 hours per week, and I have ChatGPT Plus.

Please structure this into a learner brief as BRIEF_JSON.
"""
    },

    {
        "role": "assistant",
        "content": """
{
  "BRIEF_JSON": {
    "role": "Operations Lead",
    "context": "Mid-size e-commerce operations, heavy on support and reporting",
    "tech_background": "No coding; comfortable with spreadsheets and common SaaS tools",
    "goal": "Use AI to automate repetitive tasks in customer support and reporting",
    "timeline_weeks": 4,
    "hours_per_week": 4,
    "tools": ["ChatGPT Plus", "Spreadsheets", "Ticketing system"],
    "constraints": ["No coding"],
    "preferred_style": "Highly practical, workflow-focused",
    "final_deliverable": "Two documented AI-assisted workflows: one for support, one for reporting"
  }
}
"""
    }
]


#fewshot_curriculum = []
fewshot_curriculum = [
    {
        "role": "user",
        "content": """
TASK_TYPE: CREATE_CURRICULUM

BRIEF_JSON:
{
  "role": "Product Manager",
  "context": "B2B SaaS product team",
  "tech_background": "Comfortable with SQL and reading Python notebooks, not an ML engineer",
  "goal": "Become AI-ready to design and spec at least one AI-powered feature with the team",
  "timeline_weeks": 6,
  "hours_per_week": 6,
  "tools": ["ChatGPT", "Internal analytics dashboards"],
  "constraints": [],
  "preferred_style": "Hands-on and product-focused",
  "final_deliverable": "AI feature spec and lightweight prototype proposal"
}
"""
    },

    {
        "role": "assistant",
        "content": """
{
  "CURRICULUM_JSON": {
    "role": "Product Manager",
    "goal": "Become AI-ready to design and spec at least one AI-powered feature with the team",
    "timeline_weeks": 6,
    "hours_per_week": 6,
    "profile_summary": "B2B SaaS PM with SQL and basic Python literacy, aiming to design a concrete AI feature within 6 weeks.",
    "weeks": [
      {
        "week_number": 1,
        "title": "Modern AI & LLM Mental Models",
        "objectives": [
          "Explain core concepts of modern AI and LLMs in plain language",
          "Recognize common AI patterns in SaaS products"
        ],
        "topics": [
          "LLM capabilities and limitations",
          "Embeddings and retrieval at a high level",
          "Examples of AI features in SaaS"
        ],
        "hands_on_tasks": [
          "Pick 3 SaaS tools you use and write a short analysis of any AI features they offer and what data they might rely on"
        ]
      },
      {
        "week_number": 2,
        "title": "Mapping AI Opportunities in Your Product",
        "objectives": [
          "Identify candidate workflows for AI assistance",
          "Prioritize ideas by impact and feasibility"
        ],
        "topics": [
          "AI opportunity framing",
          "Impact vs feasibility matrices",
          "User journey and pain point mapping"
        ],
        "hands_on_tasks": [
          "Create an AI opportunity map for your product: list 5–10 potential AI-enhanced workflows and score them by impact and feasibility"
        ]
      }
    ],
    "final_deliverable": "An AI feature spec and proposal slide or one-pager to share with the product and engineering team."
  }
}
"""
    }
]

#fewshot_expand_week=[]
fewshot_expand_week = [
    {
        "role": "user",
        "content": """
TASK_TYPE: EXPAND_WEEK

CURRICULUM_JSON:
{
  "role": "Product Manager",
  "goal": "Become AI-ready to design and spec at least one AI-powered feature with the team",
  "timeline_weeks": 6,
  "hours_per_week": 6,
  "profile_summary": "B2B SaaS PM with SQL and basic Python literacy, aiming to design a concrete AI feature within 6 weeks.",
  "weeks": [
    {
      "week_number": 1,
      "title": "Modern AI & LLM Mental Models",
      "objectives": [
        "Explain core concepts of modern AI and LLMs in plain language",
        "Recognize common AI patterns in SaaS products"
      ],
      "topics": [
        "LLM capabilities and limitations",
        "Embeddings and retrieval at a high level",
        "Examples of AI features in SaaS"
      ],
      "hands_on_tasks": [
        "Pick 3 SaaS tools you use and write a short analysis of any AI features they offer and what data they might rely on"
      ]
    }
  ],
  "final_deliverable": "An AI feature spec and proposal slide or one-pager to share with the product and engineering team."
}

target_week_number: 1
"""
    },
    {
        "role": "assistant",
        "content": """
{
  "WEEK_DETAIL_JSON": {
    "week_number": 1,
    "sessions": [
      {
        "session_number": 1,
        "title": "Intro to Modern AI and LLMs",
        "duration_minutes": 90,
        "objectives": [
          "Describe in plain language what modern AI and LLMs are",
          "Identify 3–5 example AI use cases in SaaS products"
        ],
        "activities": [
          {
            "name": "Concept Primer",
            "description": "Watch or read a short primer on modern AI and LLMs, then write a one-paragraph summary in your own words.",
            "duration_minutes": 30,
            "materials": ["Intro article or video", "Notes doc"],
            "output": "One-paragraph summary of AI and LLMs"
          },
          {
            "name": "AI Feature Hunt",
            "description": "Review 2–3 SaaS tools you use and identify any AI-powered features, noting what data they likely use.",
            "duration_minutes": 40,
            "materials": ["List of SaaS tools you use", "Spreadsheet or doc"],
            "output": "Table listing AI features and their likely data sources"
          },
          {
            "name": "Reflection",
            "description": "Write 3–5 bullet points on where AI might fit into your own product.",
            "duration_minutes": 20,
            "materials": ["Reflection doc"],
            "output": "Bullet list of potential AI opportunities"
          }
        ]
      }
    ]
  }
}
"""
    }
]


import json
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

# system_message, fewshot_brief, fewshot_curriculum, fewshot_expand_week
# should be defined above this class.
## logic to deal with json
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

#     def expand_week(self, curriculum_json: dict, week_number: int) -> dict:
#         curr_str = json.dumps(curriculum_json, indent=2)

#         messages = [
#             system_expand_week,
#             *fewshot_expand_week,
#             {
#                 "role": "user",
#                 "content": f"""
# TASK_TYPE: EXPAND_WEEK

# CURRICULUM_JSON:
# {curr_str}

# target_week_number: {week_number}

# Please return ONLY WEEK_DETAIL_JSON as a valid JSON object.
# """
#             }
#         ]

#         text = self.run_llm(messages,max_new_tokens=800)
#         json_str = extract_json_object(text)
#         json_str = repair_json(json_str)
#         print("RAW JSON STR (first 600 chars):\n", json_str)
#         data = json.loads(json_str)  # expects {"WEEK_DETAIL_JSON": {...}}
#         week_detail = data["WEEK_DETAIL_JSON"]
#         return week_detail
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

if __name__ == "__main__":
    user_desc = """
I’m a data analyst working mostly in SQL and Tableau. I want to learn how to use AI to speed up analysis
and build smarter dashboards over the next 5 weeks, about 4 hours per week.
"""

    model_name = "mistralai/Mixtral-8x7B-Instruct-v0.1"
    agent = CurriculumAgent(model_name)

    project = agent.build_full_plan(user_desc, weeks_to_expand=(1,))
    print(json.dumps(project, indent=2))
