#!/usr/bin/env python3
"""benchForge CRUXEval runner (generate + execution-score in one pass).

CRUXEval (cruxeval-org/cruxeval, 800 fns) input/output prediction, Direct (no-CoT),
2-shot, greedy temp=0 pass@1 — comparable to the paper's "Direct" column. Generates
against the local vLLM /v1 endpoint and scores by executing `code; assert output == g`
in a fork+timeout subprocess. Runs inside the vLLM apptainer container (stdlib only).
"""
from __future__ import annotations
import argparse, json, os, sys, time, urllib.request, multiprocessing as mp

def log(*a): print("[bf_crux]", *a, file=sys.stderr, flush=True)

PROMPT_I = '''You will be given a function f and an output in the form f(??) == output. Find any input such that executing f on the input leads to the given output. There may be multiple answers, but you should only output one. In [ANSWER] and [/ANSWER] tags, complete the assertion with one such input that will produce the output when executing the function.

[PYTHON]
def f(my_list):
    count = 0
    for i in my_list:
        if len(i) % 2 == 0:
            count += 1
    return count
assert f(??) == 3
[/PYTHON]
[ANSWER]
assert f(["mq", "px", "zy"]) == 3
[/ANSWER]

[PYTHON]
def f(s1, s2):
    return s1 + s2
assert f(??) == "banana"
[/PYTHON]
[ANSWER]
assert f("ba", "nana") == "banana"
[/ANSWER]

[PYTHON]
{code}
assert f(??) == {output}
[/PYTHON]
[ANSWER]
'''

PROMPT_O = '''You are given a Python function and an assertion containing an input to the function. Complete the assertion with a literal (no unsimplified expressions, no function calls) containing the output when executing the provided code on the given input, even if the function is incorrect or incomplete. Do NOT output any extra information. Provide the full assertion with the correct output in [ANSWER] and [/ANSWER] tags, following the examples.

[PYTHON]
def f(n):
    return n
assert f(17) == ??
[/PYTHON]
[ANSWER]
assert f(17) == 17
[/ANSWER]

[PYTHON]
def f(s):
    return s + "a"
assert f("x9j") == ??
[/PYTHON]
[ANSWER]
assert f("x9j") == "x9ja"
[/ANSWER]

[PYTHON]
{code}
assert f({input}) == ??
[/PYTHON]
[ANSWER]
'''

def chat(base_url, model, content, max_tokens, seed, timeout=300):
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": content}],
                       "max_tokens": max_tokens, "temperature": 0.0, "top_p": 1.0, "seed": seed,
                       "stop": ["[/ANSWER]", "[/PYTHON]"]}).encode()
    req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", data=body,
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer none"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read())
    ch = d["choices"][0]
    return ch["message"]["content"], ch.get("finish_reason", "stop"), d.get("usage", {})

def _clean(gen):
    g = gen
    if "[ANSWER]" in g: g = g.split("[ANSWER]")[-1]
    if "[/ANSWER]" in g: g = g.split("[/ANSWER]")[0]
    return g.replace("```python", "").replace("```", "").strip()

def extract(gen, mode):
    g = _clean(gen)
    if mode == "cruxeval_i":
        if "==" in g: g = g.split("==")[0].strip()
        if "assert f" in g: g = "f" + g.split("assert f")[1].strip()
        return g
    # cruxeval_o
    if "==" in g: g = g.split("==")[1].strip()
    return g.strip()

def _worker(prog, q):
    try:
        import resource
        resource.setrlimit(resource.RLIMIT_AS, (4_000_000_000, 4_000_000_000))
    except Exception:
        pass
    import os as _os, builtins as _b
    for n in ("system", "popen", "remove", "unlink", "rmdir", "kill"):
        if hasattr(_os, n):
            try: setattr(_os, n, None)
            except Exception: pass
    try:
        exec(prog, {"__name__": "__crux__"})
        q.put(True)
    except Exception:
        q.put(False)

def check(code, output, g, mode, inp, timeout=3):
    # gating per official harness
    if mode == "cruxeval_i":
        if "f(" not in g: return False
    else:
        if g == "" or f"f({inp})" in g: return False
    prog = f"{code}\nassert {output} == {g}"
    ctx = mp.get_context("fork")
    q = ctx.Queue()
    p = ctx.Process(target=_worker, args=(prog, q), daemon=True)
    p.start(); p.join(timeout)
    if p.is_alive():
        p.kill(); p.join(); return False
    try: return bool(q.get_nowait())
    except Exception: return False

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--data", required=True, help="cruxeval test.jsonl")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    rows = [json.loads(l) for l in open(args.data) if l.strip()]
    if args.limit > 0: rows = rows[: args.limit]
    log(f"CRUXEval: {len(rows)} fns x 2 scenarios, model={args.model}")

    summary = {}
    for mode in ("cruxeval_i", "cruxeval_o"):
        tmpl = PROMPT_I if mode == "cruxeval_i" else PROMPT_O
        sub = os.path.join(args.out_dir, mode); os.makedirs(sub, exist_ok=True)
        n_pass = 0; n = 0
        with open(os.path.join(sub, "benchforge_samples.jsonl"), "w") as rf:
            for i, row in enumerate(rows):
                code, inp, out, tid = row["code"], row["input"], row["output"], row["id"]
                content = tmpl.format(code=code, input=inp, output=out)
                t0 = time.time()
                try:
                    raw, finish, usage = chat(args.base_url, args.model, content, args.max_tokens, args.seed)
                except Exception as e:
                    log(f"  {mode} {tid} GEN ERROR: {e}"); raw, finish, usage = "", "error", {}
                dt = round(time.time() - t0, 3)
                g = extract(raw, mode) if raw else ""
                passed = check(code, out, g, mode, inp) if g else False
                n += 1; n_pass += 1 if passed else 0
                rf.write(json.dumps({
                    "model_id": args.model, "benchmark": "cruxeval", "scenario": mode,
                    "task_id": tid, "sample_index": 0, "prompt": content, "raw_generation": raw,
                    "extracted_code": g, "passed": bool(passed), "stop_reason": finish,
                    "n_output_tokens": usage.get("completion_tokens"), "gen_seconds": dt,
                    "sampling_profile": "greedy", "seed": args.seed,
                }) + "\n")
                if (i + 1) % 100 == 0: log(f"  {mode} {i+1}/{len(rows)} pass={n_pass}")
        acc = round(100.0 * n_pass / max(1, n), 2)
        summary[mode] = {"n": n, "pass": n_pass, "pass_at_1": round(n_pass / max(1, n), 4), "acc_pct": acc}
        log(f"{mode}: pass@1={summary[mode]['pass_at_1']} ({n_pass}/{n})")
    json.dump(summary, open(os.path.join(args.out_dir, "crux_summary.json"), "w"), indent=2)
    print(json.dumps(summary))

if __name__ == "__main__":
    main()
