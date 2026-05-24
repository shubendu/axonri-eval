#!/usr/bin/env python3
"""
Axonri eval runner — tests RAG pipeline accuracy.

Usage:
    python run_eval.py "qwen3-8b-llamacpp"
    python run_eval.py "gemma4-12b-ollama" --url http://localhost:8000
    python run_eval.py "qwen3" --category kyc --verbose
    python run_eval.py "model" --dry-run   # validate questions only

Results saved to: results/<model>_<timestamp>.json
"""

#!/usr/bin/env python3
"""
Axonri eval runner with per-step timing breakdown.

Usage:
    python3 run_eval.py "qwen3-8b-cpu" --limit 10 --verbose
    python3 run_eval.py "qwen3-8b-cpu" --category credit
    python3 run_eval.py --dry-run
"""

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import httpx

from score import score_single, aggregate

QUESTIONS_DIR = Path("questions")
RESULTS_DIR   = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("model_tag", nargs="?", default="unknown")
    p.add_argument("--url",        default="http://localhost:8000")
    p.add_argument("--category",   default=None)
    p.add_argument("--difficulty", default=None)
    p.add_argument("--limit",      type=int, default=None)
    p.add_argument("--verbose",    action="store_true")
    p.add_argument("--dry-run",    action="store_true")
    p.add_argument("--timeout",    type=int, default=180)   # 3 minutes per question
    return p.parse_args()


def load_questions(category_filter=None, difficulty_filter=None) -> list[dict]:
    all_q = []
    for f in sorted(QUESTIONS_DIR.glob("*.json")):
        try:
            all_q.extend(json.loads(f.read_text(encoding="utf-8")))
        except Exception as e:
            print(f"[warn] Could not load {f.name}: {e}")
    if category_filter:
        all_q = [q for q in all_q if q.get("category") == category_filter]
    if difficulty_filter:
        all_q = [q for q in all_q if q.get("difficulty") == difficulty_filter]
    return all_q


def ask_question(url: str, query: str, timeout: int) -> tuple[str, list, dict]:
    """
    Returns (answer, sources, timings).
    timings contains per-step breakdown from the server.
    """
    try:
        resp = httpx.post(
            f"{url}/api/query",
            json={"query": query, "input_method": "text"},
            headers={"X-Session-Token": "eval-runner"},
            timeout=timeout,
        )
        if resp.status_code == 200:
            data     = resp.json()
            answer   = data.get("answer", "")
            sources  = data.get("sources", [])
            timings  = data.get("timings", {})
            return answer, sources, timings
        else:
            return f"HTTP_{resp.status_code}", [], {}
    except httpx.TimeoutException:
        return "TIMEOUT", [], {}
    except Exception as e:
        return f"ERROR:{e}", [], {}


def format_timings(t: dict) -> str:
    if not t:
        return ""
    parts = []
    if "retrieval_ms" in t:
        parts.append(f"ret={t['retrieval_ms']}ms")
    if "llm_first_token_ms" in t:
        parts.append(f"1st={t['llm_first_token_ms']}ms")
    if "llm_total_ms" in t:
        parts.append(f"llm={t['llm_total_ms']}ms")
    if "ms_per_token" in t:
        parts.append(f"{t['ms_per_token']}ms/tok")
    return " | ".join(parts)


def main():
    args      = parse_args()
    questions = load_questions(args.category, args.difficulty)

    if not questions:
        print("[error] No questions found.")
        sys.exit(1)

    if args.limit:
        questions = questions[:args.limit]

    print(f"\n{'='*60}")
    print(f"Axonri Eval Runner")
    print(f"Model:     {args.model_tag}")
    print(f"API:       {args.url}")
    print(f"Questions: {len(questions)}")
    print(f"Timeout:   {args.timeout}s per question")
    if args.category:
        print(f"Category:  {args.category}")
    if args.dry_run:
        print(f"Mode:      DRY RUN (no API calls)")
    print(f"{'='*60}\n")

    if args.dry_run:
        print(f"✓ All {len(questions)} questions loaded and valid.")
        cats = {}
        for q in questions:
            c = q.get("category", "unknown")
            cats[c] = cats.get(c, 0) + 1
        for cat, cnt in sorted(cats.items()):
            print(f"  {cat}: {cnt}")
        return

    results   = []
    latencies = []
    all_timings = []

    for i, q in enumerate(questions, 1):
        print(f"[{i:3d}/{len(questions)}] {q['id']:8s}", end=" ", flush=True)

        t0 = time.monotonic()
        answer, sources, timings = ask_question(args.url, q["query"], args.timeout)
        wall_ms = int((time.monotonic() - t0) * 1000)
        latencies.append(wall_ms)
        if timings:
            all_timings.append(timings)

        sc       = score_single(q, answer, sources)
        score_str = _fmt_score(sc)
        timing_str = format_timings(timings)
        print(f"{wall_ms:6d}ms  {score_str}  {timing_str}")

        if args.verbose:
            print(f"         Q: {q['query']}")
            print(f"         A: {answer[:200]}")
            if sources:
                print(f"         S: {sources[0]}")
            print()

        results.append({
            **{k: q[k] for k in ("id","query","expected_doc","category","difficulty","language","should_refuse") if k in q},
            "answer":    answer[:400],
            "sources":   sources,
            "latency_ms":wall_ms,
            "timings":   timings,
            "scores":    sc,
        })

    # ── Aggregate ─────────────────────────────────────────────────────────────
    summary = aggregate(results)
    summary["model"]     = args.model_tag
    summary["timestamp"] = datetime.now().isoformat()

    # Latency stats
    if latencies:
        lat = sorted(latencies)
        summary["latency_p50_ms"] = lat[len(lat)//2]
        summary["latency_p90_ms"] = lat[int(len(lat)*0.9)]
        summary["latency_max_ms"] = max(lat)
        summary["latency_min_ms"] = min(lat)

    # Per-step timing averages
    if all_timings:
        def avg(key):
            vals = [t[key] for t in all_timings if key in t]
            return round(sum(vals)/len(vals)) if vals else None

        summary["avg_timings"] = {
            "retrieval_ms":       avg("retrieval_ms"),
            "llm_first_token_ms": avg("llm_first_token_ms"),
            "llm_total_ms":       avg("llm_total_ms"),
            "ms_per_token":       round(
                sum(t.get("ms_per_token",0) for t in all_timings) / len(all_timings), 1
            ),
        }

    # Save
    tag_safe = args.model_tag.replace(":", "_").replace("/", "_")
    ts       = datetime.now().strftime("%Y%m%d_%H%M")
    out      = RESULTS_DIR / f"{tag_safe}_{ts}.json"
    out.write_text(
        json.dumps({"summary": summary, "results": results}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # Print summary
    print(f"\n{'='*60}")
    print("EVAL SUMMARY")
    print(f"{'='*60}")
    print(f"Total questions:       {summary['total_questions']}")
    print(f"")
    print(f"Doc citation accuracy: {summary['doc_citation_pct']}%")
    if summary.get("page_accuracy_pct") is not None:
        print(f"Page accuracy:         {summary['page_accuracy_pct']}%")
    print(f"Correct refusal:       {summary['correct_refusal_pct']}%")
    print(f"")
    print(f"Latency P50:           {summary.get('latency_p50_ms','?')}ms")
    print(f"Latency P90:           {summary.get('latency_p90_ms','?')}ms")

    if "avg_timings" in summary:
        t = summary["avg_timings"]
        print(f"")
        print(f"── Average per-step breakdown ──")
        print(f"  Retrieval:           {t.get('retrieval_ms','?')}ms")
        print(f"  LLM first token:     {t.get('llm_first_token_ms','?')}ms")
        print(f"  LLM total:           {t.get('llm_total_ms','?')}ms")
        print(f"  Speed:               {t.get('ms_per_token','?')}ms per token")
        print(f"")
        ret = t.get("retrieval_ms") or 0
        llm = t.get("llm_total_ms") or 1
        total = ret + llm
        if total > 0:
            print(f"  Retrieval is {round(ret/total*100)}% of total time")
            print(f"  LLM is       {round(llm/total*100)}% of total time")

    # Go/no-go
    doc_pct = summary["doc_citation_pct"]
    print(f"\n{'='*60}")
    if doc_pct >= 85:
        print(f"✓ SELL THRESHOLD MET ({doc_pct}% ≥ 85%)")
    elif doc_pct >= 75:
        print(f"✓ DEMO THRESHOLD MET ({doc_pct}% ≥ 75%)")
    elif doc_pct >= 65:
        print(f"△ BELOW DEMO ({doc_pct}%) — tune prompt")
    elif doc_pct >= 50:
        print(f"✗ LOW ({doc_pct}%) — fix retrieval")
    else:
        print(f"✗ CRITICAL ({doc_pct}%) — fix ingestion first")
    print(f"{'='*60}")
    print(f"\nResults saved: {out}\n")


def _fmt_score(sc: dict) -> str:
    if sc["type"] == "refusal":
        return "refused✓" if sc["correct_refusal"] else "refused✗"
    parts = ["doc✓" if sc["doc_match"] else "doc✗"]
    if sc["page_in_range"] is not None:
        parts.append("pg✓" if sc["page_in_range"] else "pg✗")
    if sc.get("keyword_total"):
        parts.append(f"kw:{sc['keyword_hits']}/{sc['keyword_total']}")
    return " ".join(parts)


if __name__ == "__main__":
    main()