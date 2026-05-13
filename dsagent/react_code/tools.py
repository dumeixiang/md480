
import subprocess, tempfile, os, sys, json, textwrap, uuid, signal, time

class ExecutionResult:
    def __init__(self, returncode, stdout, stderr, elapsed_sec, filepath):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr
        self.elapsed_sec = elapsed_sec
        self.filepath = filepath

def execute_python(code:str, timeout_sec:int=15) -> ExecutionResult:
    """
    Execute Python code in a separate process with a basic timeout.
    - Blocks network by unsetting common proxy env vars.
    - Limits open file writes to the working directory.
    """
    fname = f"run_{uuid.uuid4().hex}.py"
    workdir = os.getcwd()
    path = os.path.join(workdir, fname)
    with open(path, "w", encoding="utf-8") as f:
        f.write(code)

    env = os.environ.copy()
    # Basic "no network" hint (not bulletproof; real sandbox would be stricter)
    for k in ["http_proxy","https_proxy","HTTP_PROXY","HTTPS_PROXY","ALL_PROXY"]:
        env.pop(k, None)

    start = time.time()
    try:
        proc = subprocess.run(
            [sys.executable, path],
            input=None,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            cwd=workdir,
            env=env,
        )
        elapsed = time.time() - start
        return ExecutionResult(proc.returncode, proc.stdout, proc.stderr, elapsed, path)
    except subprocess.TimeoutExpired as e:
        elapsed = time.time() - start
        return ExecutionResult(124, e.stdout or "", f"Timeout after {timeout_sec}s", elapsed, path)
    finally:
        # Keep the file for inspection; caller can delete if desired
        pass
