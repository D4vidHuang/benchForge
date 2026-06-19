#!/usr/bin/env python3
"""benchForge generation client: query a local vLLM OpenAI endpoint for an EvalPlus
benchmark and emit (a) EvalPlus-format samples.jsonl for scoring and (b) benchForge
per-sample rows. Generation only — scoring is `python -m evalplus.evaluate` in the job.

Runs inside the vLLM apptainer container (its python3.12 + a venv with evalplus).
Talks to http://localhost:PORT/v1 over the shared host network; no GPU needed here.
"""
from __future__ import annotations
import argparse, json, os, sys, time, urllib.request, urllib.error

def log(*a): print("[bf_eval]", *a, file=sys.stderr, flush=True)

def load_problems(benchmark):
    """Return (problems_dict, evalplus_dataset_name). problems: task_id -> {prompt, entry_point,...}."""
    if benchmark == "humanevalplus":
        from evalplus.data import get_human_eval_plus
        return get_human_eval_plus(), "humaneval"
    if benchmark == "mbppplus":
        from evalplus.data import get_mbpp_plus
        return get_mbpp_plus(), "mbpp"
    raise ValueError(f"unknown benchmark {benchmark!r}")

def sanitize_code(text, entrypoint):
    """Extract a clean, self-contained solution from the model output (EvalPlus sanitizer)."""
    try:
        from evalplus.sanitize import sanitize
    except Exception as e:
        log("evalplus.sanitize import failed:", e); return text
    for call in (lambda: sanitize(text, entrypoint), lambda: sanitize(text)):
        try:
            out = call()
            if out and out.strip():
                return out
        except TypeError:
            continue
        except Exception as e:
            log("sanitize error:", e); break
    return text

def build_prompt(benchmark, problem):
    """Instruct-style prompt: ask for one complete, self-contained function in a code block."""
    p = problem["prompt"]
    if benchmark == "mbppplus":
        return ("Please write a self-contained Python solution to the following problem. "
                "Return ONLY one Python code block with the complete function.\n\n"
                f"```python\n{p.strip()}\n```")
    return ("Complete the following Python function. Return ONLY one Python code block "
            "containing the complete, self-contained function (with any needed imports).\n\n"
            f"```python\n{p}```")

def chat(base_url, model, content, max_tokens, temperature, seed, timeout=600):
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens, "temperature": temperature, "seed": seed,
    }).encode()
    req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions",
                                 data=body, headers={"Content-Type": "application/json",
                                                     "Authorization": "Bearer none"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read())
    ch = d["choices"][0]
    usage = d.get("usage", {})
    return ch["message"]["content"], ch.get("finish_reason", "stop"), usage

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--benchmark", required=True, choices=["humanevalplus", "mbppplus"])
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--limit", type=int, default=0, help="0 = all problems")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    problems, _ = load_problems(args.benchmark)
    tids = sorted(problems.keys())
    if args.limit > 0:
        tids = tids[: args.limit]
    log(f"{args.benchmark}: {len(tids)} problems, model={args.model}")

    try:
        import evalplus
        ep_ver = getattr(evalplus, "__version__", "unknown")
    except Exception:
        ep_ver = "unknown"

    samples_path = os.path.join(args.out_dir, "samples.jsonl")     # EvalPlus scoring input
    rows_path = os.path.join(args.out_dir, "benchforge_samples.jsonl")  # benchForge schema
    n_ok = 0
    with open(samples_path, "w") as sf, open(rows_path, "w") as rf:
        for i, tid in enumerate(tids):
            prob = problems[tid]
            content = build_prompt(args.benchmark, prob)
            t0 = time.time()
            try:
                raw, finish, usage = chat(args.base_url, args.model, content,
                                          args.max_tokens, args.temperature, args.seed)
            except Exception as e:
                log(f"  [{i+1}/{len(tids)}] {tid} GEN ERROR: {e}")
                raw, finish, usage = "", "error", {}
            dt = round(time.time() - t0, 3)
            code = sanitize_code(raw, prob.get("entry_point", "")) if raw else ""
            sf.write(json.dumps({"task_id": tid, "solution": code}) + "\n"); sf.flush()
            rf.write(json.dumps({
                "model_id": args.model, "model_revision_sha": os.environ.get("BF_MODEL_REV", "main"),
                "benchmark": args.benchmark, "benchmark_version": f"evalplus-{ep_ver}",
                "scenario": "default", "task_id": tid, "sample_index": 0,
                "prompt": content, "raw_generation": raw, "extracted_code": code,
                "stop_reason": finish, "n_output_tokens": usage.get("completion_tokens"),
                "n_input_tokens": usage.get("prompt_tokens"), "gen_seconds": dt,
                "sampling_profile": "greedy", "seed": args.seed,
            }) + "\n"); rf.flush()
            n_ok += 1 if code.strip() else 0
            if (i + 1) % 20 == 0:
                log(f"  {i+1}/{len(tids)} done ({n_ok} non-empty)")
    log(f"WROTE {samples_path} and {rows_path}; non-empty={n_ok}/{len(tids)}")

if __name__ == "__main__":
    main()
