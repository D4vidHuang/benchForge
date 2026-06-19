#!/usr/bin/env python3
"""benchForge LiveCodeBench generation client (generation only; scoring is bf_lcb_score.py).

Loads the staged release_v6 shards (test.jsonl..test6.jsonl, 1055 problems), builds the
official LCB instruct prompt, generates greedy via the local vLLM /v1 endpoint, extracts
the last fenced code block. Stdlib only; runs in the vLLM apptainer container.
"""
from __future__ import annotations
import argparse, glob, json, os, sys, time, urllib.request

def log(*a): print("[bf_lcb_gen]", *a, file=sys.stderr, flush=True)

SYSTEM = ("You are an expert Python programmer. You will be given a question (problem "
          "specification) and will generate a correct Python program that matches the "
          "specification and passes all tests.")

def build_user(question_content, starter_code):
    if starter_code and starter_code.strip():
        fmt = "You will use the following starter code to write the solution to the problem and enclose your code within delimiters."
        code = starter_code
    else:
        fmt = "Read the inputs from stdin solve the problem and write the answer to stdout (do not directly test on the sample inputs). Enclose your code within delimiters as follows."
        code = "# YOUR CODE HERE"
    return (f"### Question:\n{question_content}\n\n### Format: {fmt}\n```python\n{code}\n```\n\n"
            "### Answer: (use the provided format with backticks)")

def extract_code(output):
    lines = output.split("\n")
    idx = [i for i, l in enumerate(lines) if "```" in l]
    if len(idx) < 2:
        return ""
    code = "\n".join(lines[idx[-2] + 1: idx[-1]])
    if code.lstrip().lower().startswith("python\n"):
        code = code.split("\n", 1)[1] if "\n" in code else ""
    return code.strip()

def load_problems(data_dir):
    shards = sorted(glob.glob(os.path.join(data_dir, "test*.jsonl")),
                    key=lambda p: (len(os.path.basename(p)), p))  # test.jsonl before test2..test6
    probs = []
    for s in shards:
        for l in open(s):
            l = l.strip()
            if l: probs.append(json.loads(l))
    # de-dup by question_id, keep first
    seen, uniq = set(), []
    for p in probs:
        q = p.get("question_id")
        if q in seen: continue
        seen.add(q); uniq.append(p)
    return uniq

def chat(base_url, model, system, user, max_tokens, seed, timeout=900):
    body = json.dumps({"model": model, "messages": [{"role": "system", "content": system},
                       {"role": "user", "content": user}], "max_tokens": max_tokens,
                       "temperature": 0.0, "top_p": 1.0, "seed": seed,
                       "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}}).encode()
    req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", data=body,
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer none"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read())
    ch = d["choices"][0]
    return ch["message"]["content"], ch.get("finish_reason", "stop"), d.get("usage", {})

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--concurrency", type=int, default=32, help="concurrent requests; vLLM batches them")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    probs = load_problems(a.data_dir)
    if a.limit > 0: probs = probs[: a.limit]
    log(f"LiveCodeBench: {len(probs)} problems, model={a.model}, concurrency={a.concurrency}")

    def work(p):
        user = build_user(p.get("question_content", ""), p.get("starter_code", ""))
        t0 = time.time()
        try:
            raw, finish, usage = chat(a.base_url, a.model, SYSTEM, user, a.max_tokens, a.seed)
        except Exception as e:
            log(f"  {p.get('question_id')} GEN ERROR: {e}"); raw, finish, usage = "", "error", {}
        dt = round(time.time() - t0, 3)
        code = extract_code(raw) if raw else ""
        return {
            "model_id": a.model, "benchmark": "livecodebench", "scenario": "codegeneration",
            "task_id": p.get("question_id"), "sample_index": 0,
            "contest_date": p.get("contest_date"), "platform": p.get("platform"),
            "difficulty": p.get("difficulty"), "prompt": user,
            "raw_generation": raw, "extracted_code": code, "stop_reason": finish,
            "n_output_tokens": usage.get("completion_tokens"), "gen_seconds": dt,
            "sampling_profile": "greedy", "seed": a.seed,
        }

    import concurrent.futures as cf
    results = [None] * len(probs); done = 0
    with cf.ThreadPoolExecutor(max_workers=a.concurrency) as ex:
        futs = {ex.submit(work, p): i for i, p in enumerate(probs)}
        for fut in cf.as_completed(futs):
            results[futs[fut]] = fut.result(); done += 1
            if done % 50 == 0: log(f"  {done}/{len(probs)}")
    n_empty = sum(1 for r in results if not r["extracted_code"].strip())
    with open(os.path.join(a.out_dir, "benchforge_samples.jsonl"), "w") as rf:
        for r in results: rf.write(json.dumps(r) + "\n")
    log(f"WROTE {a.out_dir}/benchforge_samples.jsonl; empty-extract={n_empty}/{len(probs)}")

if __name__ == "__main__":
    main()
