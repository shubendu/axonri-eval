"""
Scoring logic — separated from the runner for testability.

All scoring functions are pure (no I/O, no side effects).
Import and use in the runner or in your own analysis scripts.
"""

from collections import defaultdict
from typing import Optional

REFUSAL_PHRASES = [
    "nahi hai",
    "not available",
    "not found",
    "available nahi",
    "mere paas nahi",
    "corpus mein nahi",
    "documents mein nahi",
    "information nahi",
    "not in",
    "cannot find",
    "mill nahi",
    "nahi mila",
]


def score_single(q: dict, answer: str, sources: list[dict]) -> dict:
    """
    Score one question against the model's answer.

    Returns a dict with all score fields.
    page_in_range is None if no expected_page_range was specified.
    This is the FAIL-CLOSED design: unspecified page ranges are
    tracked separately and never inflate the page accuracy metric.
    """
    answer_lower = answer.lower()

    if q.get("should_refuse", False):
        refused = any(p in answer_lower for p in REFUSAL_PHRASES)
        return {
            "type":            "refusal",
            "correct_refusal": refused,
            "doc_match":       None,
            "page_in_range":   None,
            "keyword_hits":    None,
            "keyword_total":   None,
        }

    # Extract citation from sources
    cited_doc  = sources[0].get("doc_name", "") if sources else ""
    cited_page = sources[0].get("page") if sources else None   # None, NOT 0

    keywords   = q.get("expected_answer_contains", [])
    page_range = q.get("expected_page_range")    # NO DEFAULT — fail closed

    # Doc match: expected doc name is a substring of cited doc name
    expected_doc = q.get("expected_doc", "")
    doc_match = (
        expected_doc.lower() in cited_doc.lower()
        if expected_doc and cited_doc
        else False
    )

    # Page check: None = not checked this question (range not specified)
    if page_range is not None and cited_page is not None:
        page_ok: Optional[bool] = page_range[0] <= cited_page <= page_range[1]
    else:
        page_ok = None   # explicitly not checked

    # Keyword hits in the answer text
    keyword_hits = sum(
        1 for k in keywords if k.lower() in answer_lower
    )

    return {
        "type":          "answerable",
        "doc_match":     doc_match,
        "page_in_range": page_ok,
        "keyword_hits":  keyword_hits,
        "keyword_total": len(keywords),
    }


def aggregate(results: list[dict]) -> dict:
    """
    Compute summary metrics from a list of scored results.

    Returns a dict suitable for saving and printing.
    """
    answerable = [r for r in results if r["scores"]["type"] == "answerable"]
    refusals   = [r for r in results if r["scores"]["type"] == "refusal"]

    # Doc citation accuracy
    doc_acc = round(
        sum(1 for r in answerable if r["scores"]["doc_match"])
        / max(len(answerable), 1) * 100, 1
    )

    # Page accuracy — ONLY where page_range was specified
    page_checked = [
        r for r in answerable
        if r["scores"]["page_in_range"] is not None
    ]
    page_acc = round(
        sum(1 for r in page_checked if r["scores"]["page_in_range"])
        / max(len(page_checked), 1) * 100, 1
    ) if page_checked else None

    # Refusal accuracy
    refusal_acc = round(
        sum(1 for r in refusals if r["scores"]["correct_refusal"])
        / max(len(refusals), 1) * 100, 1
    )

    # Per-document breakdown
    per_doc = defaultdict(lambda: {"total": 0, "correct": 0})
    for r in answerable:
        doc = r.get("expected_doc") or "unknown"
        per_doc[doc]["total"] += 1
        if r["scores"]["doc_match"]:
            per_doc[doc]["correct"] += 1

    # Per-category breakdown
    per_cat = defaultdict(lambda: {"total": 0, "correct": 0})
    for r in answerable:
        cat = r.get("category") or "unknown"
        per_cat[cat]["total"] += 1
        if r["scores"]["doc_match"]:
            per_cat[cat]["correct"] += 1

    # Per-difficulty breakdown
    per_diff = defaultdict(lambda: {"total": 0, "correct": 0})
    for r in results:
        diff = r.get("difficulty") or "unknown"
        per_diff[diff]["total"] += 1
        sc = r["scores"]
        if sc["type"] == "refusal":
            if sc["correct_refusal"]:
                per_diff[diff]["correct"] += 1
        elif sc["doc_match"]:
            per_diff[diff]["correct"] += 1

    return {
        "total_questions":        len(results),
        "answerable_questions":   len(answerable),
        "refusal_questions":      len(refusals),
        "doc_citation_pct":       doc_acc,
        "page_accuracy_pct":      page_acc,
        "page_questions_checked": len(page_checked),
        "correct_refusal_pct":    refusal_acc,
        "per_document": {
            doc: {
                "accuracy_pct": round(v["correct"] / v["total"] * 100, 1),
                "correct":      v["correct"],
                "total":        v["total"],
            }
            for doc, v in sorted(per_doc.items())
        },
        "per_category": {
            cat: {
                "accuracy_pct": round(v["correct"] / v["total"] * 100, 1),
                "correct":      v["correct"],
                "total":        v["total"],
            }
            for cat, v in sorted(per_cat.items())
        },
        "per_difficulty": {
            diff: {
                "accuracy_pct": round(v["correct"] / v["total"] * 100, 1),
                "correct":      v["correct"],
                "total":        v["total"],
            }
            for diff, v in sorted(per_diff.items())
        },
    }
