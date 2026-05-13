from typing import Dict, Any, List, Optional, Callable 
import json, os, re, time, uuid
from tools import execute_python
from memory import add_experience, retrieve_hints
from llm_deepseek_vllm import DeepseekCoderVLLM          # 
from prompts_deepseek import build_draft_messages, build_fix_messages, SYSTEM_RULES

# ----------------- Reflection rules stay the same -----------------
REFLECTION_PATCHES = [
    (r"KeyError", "Column name issue: check spelling and existence before using it.",
     lambda code: code.replace(".mean(", ".select_dtypes(include=[np.number]).mean(")),
    (r"SettingWithCopyWarning", "Use .loc or .copy() to avoid chained assignment.",
     lambda code: code.replace("df['", "df = df.copy(); df['")),
    (r"No module named 'sklearn'", "Missing dependency: add import for scikit-learn or avoid sklearn.",
     lambda code: "import sklearn\n" + code),
    (r"AttributeError: 'DataFrame' object has no attribute 'reshape'",
     "Use .values.reshape(...) on numpy arrays, not DataFrames.",
     lambda code: code.replace(".reshape(", ".values.reshape(")),
    # Optional self-heal for missing CSV path:
    (r"FileNotFoundError",
     "File path missing: swap to demo.csv in agent directory.",
     lambda code: re.sub(r"['\"][^'\"]+\.csv['\"]", "'demo.csv'", code)),
]

def reflect_and_patch(code: str, error_text: str) -> str:
    for pat, _advice, patch in REFLECTION_PATCHES:
        if re.search(pat, error_text or ""):
            try:
                return patch(code)
            except Exception:
                pass
    hints = retrieve_hints(error_text or "", top_k=1)
    if hints:
        hint = hints[0].get("hint", "")
        return code + f"\n# Hint from memory: {hint}\n"
    return code

# ----------------- ReAct Agent (vLLM) -----------------
class ReActAgent:
    def __init__(self, max_loops: int = 2, model_name: str = "deepseek-ai/deepseek-coder-6.7b-instruct"):
        self.max_loops = max_loops
        self.llm = DeepseekCoderVLLM(model_name=model_name)   # 

    def _draft_code(self, prompt: str) -> str:
        # Try to surface a CSV file path for the model; fall back to local demo.csv
        m = re.search(r"(?:at|from|of)\s+([^\s'\"<>]+\.csv)", prompt, re.I)
        files = m.group(1) if m else os.path.join(os.path.dirname(__file__), "demo.csv")
        msgs = build_draft_messages(task=prompt, files=str(files), tests="pytest tasks if any")
        return self.llm.generate(msgs, max_new_tokens=800, temperature=0.2, top_p=0.9)

    def _fix_code(self, error_text: str, failed_tests: str, last_code: str) -> str:
        msgs = build_fix_messages(error_text=error_text, failed_tests=failed_tests, last_code=last_code)
        return self.llm.generate(msgs, max_new_tokens=900, temperature=0.2, top_p=0.9)

    # def solve(self, prompt:str, mode:str="run",
    #           approver: Optional[Callable[[str], bool]] = None) -> Dict[str, Any]:
    #     trace: List[Dict[str, Any]] = []
    #     code = self._draft_code(prompt)
    def solve(self, prompt: str, mode: str = "run",
                approver: Optional[Callable[[str], bool]] = None,
                code_override: Optional[str] = None) -> Dict[str, Any]:

        trace: List[Dict[str, Any]] = []
        #code = code_override if code_override is not None else self._draft_code(prompt)
        code = code_override if code_override is not None else self._draft_code(prompt)
        # --- Dry-run path: return code only
        if mode == "dry_run":
            return {"ok": None, "trace": [{"loop": 0, "code": code, "note": "dry_run (not executed)"}]}

        # --- Approval path: show code, await approval
        # if mode == "approve_then_run":
        #     if approver is None or not approver(code):
        #         return {"ok": None, "trace": [{"loop": 0, "code": code, "note": "not executed (approval declined)"}]}
        if mode == "approve_then_run":
            if approver is None or not approver(code):
                feedback = input("\nPlease describe what to improve or change: ").strip()
                if feedback:
                    # Modify prompt with reviewer feedback and generate a new draft
                    prompt = f"{prompt}\n# Reviewer feedback: {feedback}"
                    revised_code = self._draft_code(prompt)
                    print("\n===== REVISED CODE (pending review) =====\n")
                    print(revised_code)
                    return {
                        "ok": None,
                        "trace": [{
                            "loop": 0,
                            "code": revised_code,
                            "note": "revised draft based on reviewer feedback"
                        }]
                    }
                # No feedback → exit early
                return {
                    "ok": None,
                    "trace": [{
                        "loop": 0,
                        "code": code,
                        "note": "approval declined, no feedback provided"
                    }]
                }
        for loop_idx in range(self.max_loops + 1):
            result = execute_python(code, timeout_sec=30)
            trace.append({
                "loop": loop_idx,
                "code": code[-4000:],     # keep logs small
                "returncode": result.returncode,
                "stdout": result.stdout[-2000:],
                "stderr": result.stderr[-2000:],
                "elapsed_sec": result.elapsed_sec,
            })

            if result.returncode == 0 and "Traceback" not in (result.stderr or ""):
                add_experience({
                    "id": str(uuid.uuid4()),
                    "prompt": prompt,
                    "code": code,
                    "error": "",
                    "hint": "success",
                    "ok": True,
                })
                return {"ok": True, "trace": trace}

            # Quick, cheap reflection patch first
            patched = reflect_and_patch(code, result.stderr or result.stdout)
            if patched != code:
                code = patched
                continue

            # Ask the model for a minimal full-script fix
            code_fixed = self._fix_code(result.stderr or result.stdout, "task tests (if any)", code)
            if not code_fixed or code_fixed.strip() == code.strip():
                add_experience({
                    "id": str(uuid.uuid4()),
                    "prompt": prompt,
                    "code": code,
                    "error": result.stderr or result.stdout,
                    "hint": "no_patch",
                    "ok": False,
                })
                return {"ok": False, "trace": trace}
            code = code_fixed

        add_experience({
            "id": str(uuid.uuid4()),
            "prompt": prompt,
            "code": code,
            "error": "max_loops_exceeded",
            "hint": "",
            "ok": False,
        })
        return {"ok": False, "trace": trace}

def console_approver(code:str)->bool:
    print("\n===== GENERATED SCRIPT (review) =====\n")
    print(code)
    ans = input("\nApprove to execute? [y/N]: ").strip().lower()
    return ans in {"y", "yes"}    

if __name__ == "__main__":
    agent = ReActAgent(max_loops=2)
    prompt = "Compute mean from CSV at ./demo.csv and print it; also plot the value series with proper labels."
    #out = agent.solve(prompt)
    out = agent.solve(prompt, mode="approve_then_run", approver=console_approver)
    print(json.dumps(out, indent=2))
