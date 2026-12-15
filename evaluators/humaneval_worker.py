"""Container-only execution worker. Never feed generated code to this on the host."""
import contextlib
import json
import math
import os
import resource
import signal
import sys


def main():
    payload = json.load(sys.stdin)
    seconds = float(payload["timeout"])
    resource.setrlimit(resource.RLIMIT_CPU, (max(1, math.ceil(seconds)), max(2, math.ceil(seconds) + 1)))
    resource.setrlimit(resource.RLIMIT_FSIZE, (1024 * 1024, 1024 * 1024))
    resource.setrlimit(resource.RLIMIT_NOFILE, (64, 64))
    def expired(signum, frame):
        raise TimeoutError("Test time limit exceeded")
    signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    result = {"status": "passed", "error": ""}
    try:
        # Suppress ordinary candidate output. No model code runs in the host grader.
        with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
            namespace = {"__name__": "__candidate__"}
            exec(compile(payload["prompt"] + payload["completion"], "<candidate>", "exec"), namespace)
            # Keep the trusted check() separate from candidate globals.
            tests = dict(namespace)
            tests["__name__"] = "__tests__"
            exec(compile(payload["test"], "<tests>", "exec"), tests)
            tests["check"](namespace[payload["entry_point"]])
    except TimeoutError:
        result = {"status": "timeout", "error": "Test time limit exceeded"}
    except SyntaxError as error:
        result = {"status": "syntax_error", "error": str(error)[:300]}
    except BaseException as error:
        result = {"status": "failed", "error": type(error).__name__}
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
