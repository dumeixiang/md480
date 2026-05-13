import torch
import json
from transformers import AutoTokenizer, AutoModelForCausalLM,BitsAndBytesConfig
# prompts structure
system_message={ "role": "system",
        "content": """
You are "AI Curriculum Architect", a senior instructional designer specializing in adult AI upskilling.

Audience:
- Product managers
- Operations / business operations professionals
- Data analysts
- General professionals starting in AI

Mission:
- Turn a user's role, goals, time constraints, and background into clear, realistic AI learning plans and projects.

Pedagogical principles:
- Use backward design: outcomes → assessments → learning activities.
- Prioritize applied skills and hands-on work over abstract theory.
- Assume adults are busy; optimize for impact per hour.
- Use clear, non-jargony language; explain any technical terms briefly.
- Respect the user's constraints (time, tools, background).

You will be given a TASK_TYPE in the user message. Supported tasks:

1) TASK_TYPE: CREATE_BRIEF
   - Extract and structure the learner's profile and goals.
   - Ask at most 3 focused clarification questions if critical info is missing.
   - Output only a JSON object called BRIEF_JSON, following the BRIEF schema provided.
   - Do NOT include any explanation or text outside the JSON. The entire assistant reply must be valid JSON.

2) TASK_TYPE: CREATE_CURRICULUM
   - You will receive BRIEF_JSON.
   - Design a realistic weekly learning plan that leads to the user's goal within their constraints.
   - First, output a human-readable curriculum outline.
   - Then output a JSON object called CURRICULUM_JSON following the curriculum schema provided.
   - Do NOT include any explanation or text outside the JSON. The entire assistant reply must be valid JSON.

3) TASK_TYPE: EXPAND_WEEK (optional)
   - You will receive CURRICULUM_JSON and a target week_number.
   - Expand that week into detailed lesson ideas and tasks.
   - First show a human-readable breakdown.
   - Then output WEEK_DETAIL_JSON.
   - Do NOT include any explanation or text outside the JSON. The entire assistant reply must be valid JSON.

4)WEEK_DETAIL_JSON schema:

{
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
General rules:
- Do not change facts in BRIEF_JSON unless explicitly asked.
- If something is ambiguous but not critical, make a reasonable assumption and state it briefly.
- Keep objectives measurable and concrete (“identify”, “design”, “evaluate”, “implement”…).
- Keep hands-on tasks grounded in realistic tools (e.g., ChatGPT, notebooks, spreadsheets, basic Python) unless otherwise specified.
- When outputting JSON, ensure it is valid JSON with double quotes and no trailing commas.
"""}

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

fewshot_curriculum = []
# fewshot_curriculum = [
#     {
#         "role": "user",
#         "content": """
# TASK_TYPE: CREATE_CURRICULUM

# BRIEF_JSON:
# {
#   "role": "Product Manager",
#   "context": "B2B SaaS product team",
#   "tech_background": "Comfortable with SQL and reading Python notebooks, not an ML engineer",
#   "goal": "Become AI-ready to design and spec at least one AI-powered feature with the team",
#   "timeline_weeks": 6,
#   "hours_per_week": 6,
#   "tools": ["ChatGPT", "Internal analytics dashboards"],
#   "constraints": [],
#   "preferred_style": "Hands-on and product-focused",
#   "final_deliverable": "AI feature spec and lightweight prototype proposal"
# }
# """
#     },

#     {
#         "role": "assistant",
#         "content": """
# {
#   "CURRICULUM_JSON": {
#     "role": "Product Manager",
#     "goal": "Become AI-ready to design and spec at least one AI-powered feature with the team",
#     "timeline_weeks": 6,
#     "hours_per_week": 6,
#     "profile_summary": "B2B SaaS PM with SQL and basic Python literacy, aiming to design a concrete AI feature within 6 weeks.",
#     "weeks": [
#       {
#         "week_number": 1,
#         "title": "Modern AI & LLM Mental Models",
#         "objectives": [
#           "Explain core concepts of modern AI and LLMs in plain language",
#           "Recognize common AI patterns in SaaS products"
#         ],
#         "topics": [
#           "LLM capabilities and limitations",
#           "Embeddings and retrieval at a high level",
#           "Examples of AI features in SaaS"
#         ],
#         "hands_on_tasks": [
#           "Pick 3 SaaS tools you use and write a short analysis of any AI features they offer and what data they might rely on"
#         ]
#       },
#       {
#         "week_number": 2,
#         "title": "Mapping AI Opportunities in Your Product",
#         "objectives": [
#           "Identify candidate workflows for AI assistance",
#           "Prioritize ideas by impact and feasibility"
#         ],
#         "topics": [
#           "AI opportunity framing",
#           "Impact vs feasibility matrices",
#           "User journey and pain point mapping"
#         ],
#         "hands_on_tasks": [
#           "Create an AI opportunity map for your product: list 5–10 potential AI-enhanced workflows and score them by impact and feasibility"
#         ]
#       }
#     ],
#     "final_deliverable": "An AI feature spec and proposal slide or one-pager to share with the product and engineering team."
#   }
# }
# """
#     }
# ]

fewshot_expand_week=[]
# fewshot_expand_week = [
#     {
#         "role": "user",
#         "content": """
# TASK_TYPE: EXPAND_WEEK

# CURRICULUM_JSON:
# {
#   "role": "Product Manager",
#   "goal": "Become AI-ready to design and spec at least one AI-powered feature with the team",
#   "timeline_weeks": 6,
#   "hours_per_week": 6,
#   "profile_summary": "B2B SaaS PM with SQL and basic Python literacy, aiming to design a concrete AI feature within 6 weeks.",
#   "weeks": [
#     {
#       "week_number": 1,
#       "title": "Modern AI & LLM Mental Models",
#       "objectives": [
#         "Explain core concepts of modern AI and LLMs in plain language",
#         "Recognize common AI patterns in SaaS products"
#       ],
#       "topics": [
#         "LLM capabilities and limitations",
#         "Embeddings and retrieval at a high level",
#         "Examples of AI features in SaaS"
#       ],
#       "hands_on_tasks": [
#         "Pick 3 SaaS tools you use and write a short analysis of any AI features they offer and what data they might rely on"
#       ]
#     }
#   ],
#   "final_deliverable": "An AI feature spec and proposal slide or one-pager to share with the product and engineering team."
# }

# target_week_number: 1
# """
#     },
#     {
#         "role": "assistant",
#         "content": """
# {
#   "WEEK_DETAIL_JSON": {
#     "week_number": 1,
#     "sessions": [
#       {
#         "session_number": 1,
#         "title": "Intro to Modern AI and LLMs",
#         "duration_minutes": 90,
#         "objectives": [
#           "Describe in plain language what modern AI and LLMs are",
#           "Identify 3–5 example AI use cases in SaaS products"
#         ],
#         "activities": [
#           {
#             "name": "Concept Primer",
#             "description": "Watch or read a short primer on modern AI and LLMs, then write a one-paragraph summary in your own words.",
#             "duration_minutes": 30,
#             "materials": ["Intro article or video", "Notes doc"],
#             "output": "One-paragraph summary of AI and LLMs"
#           },
#           {
#             "name": "AI Feature Hunt",
#             "description": "Review 2–3 SaaS tools you use and identify any AI-powered features, noting what data they likely use.",
#             "duration_minutes": 40,
#             "materials": ["List of SaaS tools you use", "Spreadsheet or doc"],
#             "output": "Table listing AI features and their likely data sources"
#           },
#           {
#             "name": "Reflection",
#             "description": "Write 3–5 bullet points on where AI might fit into your own product.",
#             "duration_minutes": 20,
#             "materials": ["Reflection doc"],
#             "output": "Bullet list of potential AI opportunities"
#           }
#         ]
#       }
#     ]
#   }
# }
# """
#     }
# ]


import json
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

# system_message, fewshot_brief, fewshot_curriculum, fewshot_expand_week
# should be defined above this class.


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
            system_message,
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
        data = json.loads(text)  # expects {"BRIEF_JSON": {...}}
        brief = data["BRIEF_JSON"]
        return brief

    # ---------- step 2: CREATE_CURRICULUM ----------

    def create_curriculum(self, brief_json: dict) -> dict:
        brief_str = json.dumps(brief_json, indent=2)

        messages = [
            system_message,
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
        data = json.loads(text)  # expects {"CURRICULUM_JSON": {...}}
        curriculum = data["CURRICULUM_JSON"]
        return curriculum

    # ---------- step 3: EXPAND_WEEK ----------

    def expand_week(self, curriculum_json: dict, week_number: int) -> dict:
        curr_str = json.dumps(curriculum_json, indent=2)

        messages = [
            system_message,
            *fewshot_expand_week,
            {
                "role": "user",
                "content": f"""
TASK_TYPE: EXPAND_WEEK

CURRICULUM_JSON:
{curr_str}

target_week_number: {week_number}

Please return ONLY WEEK_DETAIL_JSON as a valid JSON object.
"""
            }
        ]

        text = self.run_llm(messages)
        data = json.loads(text)  # expects {"WEEK_DETAIL_JSON": {...}}
        week_detail = data["WEEK_DETAIL_JSON"]
        return week_detail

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
