---
title: "Evaluation-First RAG: Six Setups, One Benchmark"
date: 2026-12-28 10:00:00 -0500
categories: [Projects, LLM Evaluation]
tags: [evals, rag, retrieval, benchmark, debugging]
pin: true
mermaid: true
---

I built the benchmark before tuning the pipeline, then changed one stage at a time. Better chunking raised nDCG@5 from 0.851 to 0.912. Hybrid search and reranking didn't beat it, so I dropped them.

The system answers questions over a 47-article help center, with access control, citations and a "not found" answer. The code and every saved run are on [GitHub](https://github.com/kevinmartell91/rag-pdf-retrieval-optimization).

## Results at a glance

| What I measured | Result | Sample |
|:--|:--|:--|
| Held-out Recall@5 | **0.976** | 21 questions, run once |
| Held-out MRR | **0.914** | 21 questions, run once |
| Held-out nDCG@5 | **0.880** | 21 questions, run once |
| Answers faithful to their sources | **10 of 10** | checked by hand |
| Answers with correct citations | **5 of 10** | checked by hand |
| "Not found" questions handled correctly | **3 of 3** | tune half |
| Staff-only passages shown to public users | **0** | 7 saved retrieval runs |

The citation score is the weak spot, and it sets the next experiment.

## How I evaluated it

```mermaid
flowchart LR
  A[Write benchmark] --> B[Score baseline]
  B --> C[Change one stage]
  C --> D[Re-score]
  D --> E{Better?}
  E -->|yes| F[Keep]
  E -->|no| G[Drop]
  F --> C
  G --> C
  F --> H[Held-out run, once]
```

- **Benchmark:** 49 questions written the way users write. Of these, 43 have gold passages copied word for word from the articles, and 6 have no answer in the help center.
- **Split:** I made every choice on the tune half. The held-out half ran once, at the end.
- **Metrics:** Recall@5, Precision@5, MRR and nDCG@5, from the same scorer every time. A chunk counts as right when it holds at least half of a gold passage.
- **Tests:** 42 pytest tests cover the pipeline and the scorer, with no API calls.

## Benchmark: every setup I tried

{% include bar-chart.html data=site.data.evals.rag_ndcg caption="nDCG@5 on the tune half, 22 questions (higher is better)" %}

| Setup | Recall@5 | MRR | nDCG@5 | Search time | Decision |
|:--|--:|--:|--:|--:|:--|
| Fixed 80-word chunks, dense | 0.955 | 0.879 | 0.851 | 0.05 ms | Baseline |
| Section chunks | 0.977 | 0.909 | 0.881 | 0.07 ms | Kept |
| **Sections + context line** | **1.000** | **0.932** | **0.912** | 0.07 ms | **Final** |
| Final setup, BM25 instead of dense | 0.864 | 0.732 | 0.698 | 0.30 ms | Dropped |
| Final setup, hybrid (RRF) | 0.955 | 0.842 | 0.804 | 0.30 ms | Dropped |
| Final setup + bge-reranker-base | 0.977 | 0.932 | 0.900 | 100.6 ms | Dropped |

Search time is the median per query, after the question has been embedded.

> With 22 questions, one question is worth about 0.045 of Recall@5. I treat small gaps, such as 0.912 against 0.900, as "no gain shown" rather than proof that one setup is better.
{: .prompt-info }

## What the evals told me

### Hybrid search made results worse

Users write "receipts" when the article says "invoices", and BM25 misses that. Merging the two rankings pulled weak keyword matches into the top 5. Hybrid and dense search differed on 11 questions, and hybrid lost 8 of them.

### The reranker had little to fix

On the tune half, dense search already had every fact each question needed in its top 5. The reranker could only change their order. It improved some questions, but pushed one needed fact out of the top 5 and added about 100 ms per search.

### A better average hid regressions

Section chunks raised every average, but three questions got worse. My comparison script lists each question that moved, so I saw them. The context line then brought one of the three back to rank 1.

## Debugging the final setup

I scored all 49 questions by type, then traced each miss to the stage that caused it.

| Question type | Questions | Recall@5 | MRR | All facts in top 5 |
|:--|--:|--:|--:|--:|
| One passage | 31 | 1.000 | 0.952 | 31 of 31 |
| Two passages | 8 | 0.938 | 0.938 | 7 of 8 |
| Staff only | 4 | 1.000 | 0.675 | 4 of 4 |
| Not found | 6 | n/a | n/a | n/a |

- **One question loses a fact.** It asks how soon someone removed in Okta loses access. One passage that states the missing fact sits at rank 7, just outside the top 5. The other isn't in the top 20.
- **Staff questions rank low.** Search finds every passage, but often not first.
- **Citations are incomplete.** The answers are supported by their sources, but the model leaves some sentences uncited, often putting one combined citation at the end.

## What I would do next

1. Change the answer prompt to fix citations, then repeat the same hand check.
2. Test a fix for two-passage questions, scored on the same benchmark.
3. Add more questions, so smaller differences can be measured.

**Stack:** Python 3.12, uv, NumPy, pytest, `text-embedding-3-small`, `gpt-4.1-mini` through OpenRouter, and a local cross-encoder on GPU.

[View the code](https://github.com/kevinmartell91/rag-pdf-retrieval-optimization) · [Report card](https://github.com/kevinmartell91/rag-pdf-retrieval-optimization/blob/main/rag_system_v1/results/report-card.md) · [Diagnosis](https://github.com/kevinmartell91/rag-pdf-retrieval-optimization/blob/main/rag_system_v1/results/diagnosis.md)
