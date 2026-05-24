# axonri-eval

**Evaluation framework for Axonri RAG accuracy.**

This repo measures how accurately the pipeline answers banking compliance
questions. It hits the running axonri-banking API and scores responses.

> **Status: FROZEN.**
> Do not add questions until axonri-core parsing is fixed.
> Current eval shows 0% accuracy due to upstream parsing bug.
> Running eval now produces misleading results.

---

## What this repo contains

```
axonri-eval/
├── questions/
│   ├── credit_facilities.json  # 20 questions — UCB Credit Facilities doc
│   ├── kyc.json                # 20 questions — KYC Master Direction
│   ├── irac_npa.json           # 20 questions — IRAC/NPA Circular
│   ├── frauds.json             # 20 questions — UCB Frauds Direction
│   ├── prudential_norms.json   # 20 questions — Capital Adequacy
│   └── refusal.json            # 30 out-of-corpus questions
├── results/                    # Saved eval runs (gitignored except summaries)
├── run_eval.py                 # Main eval runner with per-step timing
└── score.py                    # Scoring logic (separated for testability)
```

---

## Architecture

```mermaid
flowchart LR
    subgraph EVAL["axonri-eval (host machine)"]
        Q["questions/*.json\n130 questions"]
        RUNNER["run_eval.py"]
        SCORER["score.py"]
        RESULTS["results/*.json"]
    end

    subgraph APP["axonri-banking (Docker)"]
        API["POST /api/query\nX-Session-Token: eval-runner"]
    end

    Q --> RUNNER
    RUNNER -->|"HTTP POST per question"| API
    API -->|"answer + sources + timings"| RUNNER
    RUNNER --> SCORER
    SCORER --> RESULTS
```

The eval runner runs on the **host machine**, not inside Docker.
It talks to the running app at `http://localhost:8000`.

---

## How to run

```bash
cd /data/axonri-workspace/axonri-eval

# Install dependency (host machine)
pip3 install httpx

# Dry run — validates questions load correctly
python3 run_eval.py --dry-run

# Smoke test — 5 questions, verbose output
python3 run_eval.py "model-name" --limit 5 --verbose --timeout 60

# Category-specific run
python3 run_eval.py "model-name" --category credit --timeout 60

# Full run (all 130 questions)
python3 run_eval.py "model-name" --timeout 180
```

**Important:** The app must be running at `localhost:8000` before running eval.
Auth bypass: the app accepts `X-Session-Token: eval-runner` without login.

---

## Metrics

| Metric | Meaning | Demo threshold | Sell threshold |
|---|---|---|---|
| Doc citation accuracy | Cited the correct document | 75% | 85% |
| Page accuracy | Cited page within ±1 of expected | 65% | 78% |
| Correct refusal | Said "not available" for out-of-corpus | 70% | 85% |
| Latency P50 | Median query time | < 30s CPU | < 10s GPU |
| Latency P90 | 90th percentile | < 50s CPU | < 15s GPU |

---

## Question format

```json
{
  "id": "CF001",
  "query": "UCB ke liye single borrower loan limit kya hai?",
  "expected_doc": "UCB Credit Facilities Directions 2025",
  "expected_page_range": [10, 20],
  "expected_answer_contains": ["15%", "capital funds"],
  "should_refuse": false,
  "language": "hinglish",
  "category": "credit",
  "difficulty": "medium"
}
```

**Note on `expected_page_range`:** If null, page accuracy is not measured
for that question. This is intentional — fail closed to avoid inflating scores.

---

## Current results (latest run)

```
Date:     2026-05-24
Model:    qwen3-1.7b-q8-cpu
Questions: 20 (credit category only)

Doc citation accuracy:  0.0%   ← all wrong document
Correct refusal:        0.0%
Latency P50:            33.5s
Latency P90:            58.6s

Per-step:
  Retrieval:      1575ms  (5% of total)
  LLM first tok:  16098ms
  LLM total:      28463ms (95% of total)
  Speed:          353ms/token
```

**Root cause of 0%:** All 20 questions retrieved chunks from
`UCB Prudential Norms` instead of `UCB Credit Facilities`. This is
a parsing/ingestion problem — Credit Facilities has too few chunks
in Qdrant. Fix is in axonri-core experiments/dev_001.

---

## Adding new questions

Write questions **while reading the actual PDF**. Note the page number
as you write. This is the most reliable way to get accurate ground truth.

Quality guidelines:
- 40% Hinglish, 40% Hindi, 20% English (mirrors how officers actually speak)
- Include table questions (exact numbers from tables)
- Include negative questions ("kya X allowed hai?")
- At least 5 questions per difficulty level per document

Do not add questions for documents not yet ingested. The answers will
all be refusals and artificially inflate correct-refusal metric.

---

## Eval does not cover

- Response quality beyond keyword matching
- Hindi grammar correctness
- Citation format consistency (tracked separately)
- Latency under concurrent load (V1 is single-user)
