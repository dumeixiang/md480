
import json, os
from agent import ReActAgent, console_approver

if __name__ == "__main__":
    # Prepare a demo CSV
    csv_path = os.path.join(os.path.dirname(__file__), "demo.csv")
    if not os.path.exists(csv_path):
        with open(csv_path, "w", encoding="utf-8") as f:
            f.write("value\n1\n2\n3\n4\n")
    agent = ReActAgent(max_loops=2)
    prompt = f"read numbers from CSV at {csv_path} and plot it."
    #result = agent.solve(prompt)
    result = agent.solve(prompt, mode="approve_then_run", approver=console_approver)
    print(json.dumps(result, indent=2))
    # print("\\n--- STDOUT of last run ---")
    # print(result["trace"][-1]["stdout"])
    # print("\\n--- STDERR of last run ---")
    # print(result["trace"][-1]["stderr"])

    last = result["trace"][-1]
    print("\n--- CODE ---\n")
    print(last.get("code", "")[:4000])

    print("\n--- STDOUT ---")
    print(last.get("stdout", "(no stdout – not executed)"))

    print("\n--- STDERR ---")
    print(last.get("stderr", "(no stderr – not executed)"))

    note = last.get("note")
    if note:
        print(f"\n--- NOTE ---\n{note}")
    
    last = result["trace"][-1]
    note = last.get("note", "")
    if result["ok"] is None and "revised draft" in note:
        yn = input("\nApprove revised draft to execute now? [y/N]: ").strip().lower()
        if yn in {"y", "yes"}:
            # Now run the full ReAct loop
            result = agent.solve(prompt, mode="run",code_override=last["code"])
            last = result["trace"][-1]
            print("\n--- EXECUTION STDOUT ---")
            print(last.get("stdout", ""))
            print("\n--- EXECUTION STDERR ---")
            print(last.get("stderr", ""))
