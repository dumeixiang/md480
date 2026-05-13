SYSTEM_RULES = [
    "Use pandas and numpy for data wrangling.",
    "Vectorize when possible; avoid unnecessary loops.",
    "matplotlib only (no seaborn). Every plot must have title/xlabel/ylabel.",
    "When creating visualizations, always save them to a file instead of using plt.show(). Use plt.savefig('output.png') and plt.close() instead.",
    "Ensure determinism (set random seeds when training).",
    "Add concise comments explaining each main step.",
]

def build_draft_messages(task: str, files: str, tests: str):
    system = (
        "You are a data-science coding assistant. "
        "Output ONE complete, executable Python script ONLY (no explanations). "
        + " ".join(SYSTEM_RULES)
    )
    user = (
        f"Task:\n{task}\n\n"
        f"Available files:\n{files}\n\n"
        f"Expected outputs/tests:\n{tests}\n\n"
        "Return ONLY the full Python code file. Do not use triple backticks."
    )
    return [{"role":"system","content":system},{"role":"user","content":user}]

def build_fix_messages(error_text: str, failed_tests: str, last_code: str):
    system = (
        "You wrote a Python script, but it failed. "
        "Read the error and tests, then produce a MINIMAL corrected FULL script. "
        "Preserve logic and style. " + " ".join(SYSTEM_RULES) +
        " Return ONLY the corrected Python code (no backticks)."
    )
    user = (
        "Error/Traceback:\n" + error_text[:4000] +  # keep prompt small
        "\n\nFailed tests:\n" + failed_tests +
        "\n\nPrevious code (for reference):\n" + last_code[:4000]
    )
    return [{"role":"system","content":system},{"role":"user","content":user}]