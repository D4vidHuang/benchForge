#!/usr/bin/env python3
"""benchForge LiveCodeBench scorer — uses the OFFICIAL lcb_runner codegen_metrics
(faithful float-tolerance/stdin semantics) fed with test cases we decode ourselves
from the staged shards (no `datasets` loader needed). CPU only.

Inputs:  --data-dir (staged lcb_v6 shards), --gen (benchforge_samples.jsonl)
Outputs: <gen_dir>/lcb_results.jsonl (per-task passed) + <gen_dir>/lcb_summary.json (pass@1, full + clean)
"""
from __future__ import annotations
import argparse, base64, glob, json, os, pickle, sys, zlib
from datetime import datetime

def log(*a): print("[bf_lcb_score]", *a, file=sys.stderr, flush=True)

# Per-model training-data cutoffs for the contamination-clean window (best public estimates).
CUTOFF = {
    "Qwen/Qwen2.5-Coder-7B-Instruct": "2024-06-01",
    "Qwen/Qwen2.5-Coder-14B-Instruct": "2024-06-01",
    "Qwen/Qwen2.5-Coder-32B-Instruct": "2024-06-01",
    "Qwen/Qwen3-Coder-30B-A3B-Instruct": "2025-04-30",  # released after v6 -> ~0 clean problems
}

def load_problems(data_dir):
    shards = sorted(glob.glob(os.path.join(data_dir, "test*.jsonl")), key=lambda p: (len(os.path.basename(p)), p))
    probs = {}
    for s in shards:
        for l in open(s):
            l = l.strip()
            if not l: continue
            p = json.loads(l)
            probs.setdefault(p["question_id"], p)
    return probs

def decode_tests(p):
    pub = json.loads(p["public_test_cases"])
    pv = p["private_test_cases"]
    try:
        priv = json.loads(pv)
    except Exception:
        priv = json.loads(pickle.loads(zlib.decompress(base64.b64decode(pv.encode("utf-8")))))
    tests = pub + priv
    inputs = [t["input"] for t in tests]
    outputs = [t["output"] for t in tests]
    fn_name = json.loads(p["metadata"]).get("func_name")
    return inputs, outputs, fn_name

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--gen", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--timeout", type=int, default=6)
    ap.add_argument("--nproc", type=int, default=8)
    a = ap.parse_args()
    probs = load_problems(a.data_dir)
    gens = [json.loads(l) for l in open(a.gen) if l.strip()]
    log(f"scoring {len(gens)} LCB generations for {a.model}")

    samples_list, generations_list, meta = [], [], []
    for g in gens:
        qid = g["task_id"]; p = probs[qid]
        inputs, outputs, fn_name = decode_tests(p)
        samples_list.append({"input_output": json.dumps({"inputs": inputs, "outputs": outputs, "fn_name": fn_name})})
        generations_list.append([g.get("extracted_code") or ""])
        meta.append({"task_id": qid, "contest_date": g.get("contest_date") or p.get("contest_date"),
                     "difficulty": p.get("difficulty")})

    from lcb_runner.evaluation.compute_code_generation_metrics import codegen_metrics
    metrics, results = codegen_metrics(samples_list, generations_list, k_list=[1],
                                       num_process_evaluate=a.nproc, timeout=a.timeout)[:2]
    log(f"codegen_metrics keys: {list(metrics.keys())}")

    # results: {index: [[per-test codes for gen0]]}; a generation passes iff every test code == True/1.
    def passed_for(i):
        r = results.get(i) if isinstance(results, dict) else results[i]
        try:
            g0 = r[0]
            return all((x is True) or (x == 1) for x in g0)
        except Exception:
            return False

    os.makedirs(a.out_dir, exist_ok=True)
    cutoff = CUTOFF.get(a.model)
    npass = nclean = nclean_pass = 0
    with open(os.path.join(a.out_dir, "lcb_results.jsonl"), "w") as rf:
        for i, m in enumerate(meta):
            ok = bool(passed_for(i))
            npass += 1 if ok else 0
            clean = None
            if cutoff and m["contest_date"]:
                try:
                    clean = datetime.fromisoformat(str(m["contest_date"])) > datetime.fromisoformat(cutoff)
                except Exception:
                    clean = None
            if clean:
                nclean += 1; nclean_pass += 1 if ok else 0
            rf.write(json.dumps({"task_id": m["task_id"], "passed": ok, "contest_date": m["contest_date"],
                                 "difficulty": m["difficulty"], "clean": clean}) + "\n")
    n = len(meta)
    summary = {
        "model": a.model, "n": n, "pass": npass, "pass_at_1": round(npass / max(1, n), 4),
        "official_pass_at_1": metrics.get("pass@1"),
        "n_clean": nclean, "clean_pass": nclean_pass,
        "pass_at_1_clean": (round(nclean_pass / nclean, 4) if nclean else None),
        "cutoff": cutoff,
    }
    json.dump(summary, open(os.path.join(a.out_dir, "lcb_summary.json"), "w"), indent=2)
    print(json.dumps(summary))

if __name__ == "__main__":
    main()
