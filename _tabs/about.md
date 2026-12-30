---
# the default layout is 'page'
icon: fas fa-info-circle
order: 4
---

I'm Kevin Martell Luya. I build LLM applications **evaluation-first**: I define how to measure a system before I tune it, and I use the failures to decide what to change next.

## How I work

1. **Build the benchmark first.** Write realistic questions and set the metrics before tuning.
2. **Score a baseline.** Every later change has to beat it.
3. **Change one thing at a time.** Then any movement in the score has a clear cause.
4. **Debug the failures.** Find the stage that caused each miss, not just the average.
5. **Check the evals too.** A judge or metric needs testing before its scores count.

## Featured projects

### [Evaluation-First RAG]({% post_url 2026-12-28-evaluation-first-rag %})

Six retrieval setups on one benchmark. The final one scored **0.976 Recall@5** on 21 held-out questions. Hybrid search and reranking didn't beat it, so I dropped them.

### [Debugging Synthetic Data with LLM Judges]({% post_url 2026-12-28-debugging-synthetic-data-with-llm-judges %})

A generate, judge and correct loop with two LLM judges. The evals showed that a prompt fix hadn't worked (**24% to 22%** failures) and that the quality judge needed more work.

## Evaluation skills, with evidence

| Skill | Where I used it |
|:--|:--|
| Benchmark design, with tune and held-out halves | [RAG]({% post_url 2026-12-28-evaluation-first-rag %}#how-i-evaluated-it) |
| Retrieval metrics: Recall@k, Precision@k, MRR, nDCG | [RAG]({% post_url 2026-12-28-evaluation-first-rag %}#benchmark-every-setup-i-tried) |
| Tracing each failure to a pipeline stage | [RAG]({% post_url 2026-12-28-evaluation-first-rag %}#debugging-the-final-setup) |
| Checking answers by hand for faithfulness and citations | [RAG]({% post_url 2026-12-28-evaluation-first-rag %}#results-at-a-glance) |
| LLM-as-judge with yes/no rubrics | [Synthetic data]({% post_url 2026-12-28-debugging-synthetic-data-with-llm-judges %}#how-the-pipeline-works) |
| Testing whether a judge can be trusted | [Synthetic data]({% post_url 2026-12-28-debugging-synthetic-data-with-llm-judges %}#debugging-the-evals) |

## Contact

[LinkedIn](https://www.linkedin.com/in/kevin-martell/) · [GitHub](https://github.com/kevinmartell91) · [Email](mailto:kevinmartell91@gmail.com)
