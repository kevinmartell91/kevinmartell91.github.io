---
title: "Debugging Synthetic Data with LLM Judges"
date: 2026-12-28 09:00:00 -0500
categories: [Projects, LLM Evaluation]
tags: [evals, llm-as-judge, synthetic-data, error-analysis, debugging]
pin: true
mermaid: true
---

My prompt fix looked reasonable, but the evals showed it barely worked: failures went from 24% to 22%, against a target of 80% fewer. The same evals showed that my LLM judge wasn't ready to be trusted either.

The pipeline generates home-repair Q&A, judges every sample, finds the common failures, corrects the prompts and measures again. The code and saved runs are on [GitHub](https://github.com/kevinmartell91/synthetic-data-on-home-DIY).

## Results at a glance

| Check | Target | Result | Status |
|:--|:--|:--|:--|
| Valid structure (pass 2) | n/a | 50 of 50 | All valid |
| Drop in failure rate after the prompt fix | 80% or more | 8.3% | **Not met** |
| Quality judge passes benchmark samples | 95% or more | 88% (44 of 50) | **Not met** |
| Repeated questions (pass 2) | none set | 40% (30 unique of 50) | **Needs work** |

## How the pipeline works

```mermaid
flowchart LR
  A[Generate] --> B[Validate structure]
  B --> C[Judge failures]
  C --> D[Judge quality]
  D --> E[Analyze]
  E --> F[Correct prompts]
  F --> A
  G[Benchmark dataset] --> H[Check the judge]
  D -.-> H
```

I built two LLM judges with yes/no criteria:

- **Failure judge:** 6 failure modes, such as an incomplete answer, a safety violation or missing context. One flag fails the sample.
- **Quality judge:** 8 dimensions, such as step actionability and safety specificity. A sample must pass all 8.

Pydantic checks the structure of every sample and judgment, and Braintrust logs the LLM calls.

## Experiment: did the prompt fix work?

Pass 1 pointed to incomplete answers, missing context and, less often, poor tips. I added instructions for those failures to four of the five category prompts, then generated and judged 50 new samples.

{% include bar-chart.html data=site.data.evals.diy_failure caption="Samples with at least one failure (lower is better)" %}

| Failure mode | Pass 1 | Pass 2 | Change |
|:--|--:|--:|--:|
| Incomplete answer | 10 | 8 | -2 |
| Missing context | 9 | 7 | -2 |
| Poor-quality tips | 3 | 4 | +1 |
| Overcomplicated solution | 0 | 2 | +2 |
| Safety violations | 0 | 0 | 0 |
| Unrealistic tools | 0 | 0 | 0 |
| **Samples that failed** | **12 of 50** | **11 of 50** | **-1** |

A sample can have more than one failure mode.

> One fewer failure in 50 is within noise (Fisher's exact test, p ≈ 1.0). Two of the targeted failures dropped slightly, but poor tips rose, and overcomplicated answers appeared for the first time.
{: .prompt-warning }

The plumbing prompt didn't change between passes, yet plumbing went from 0 of 8 failures to 2 of 6. That shows how much the numbers move by chance at this sample size.

## Debugging the evals

A fix that doesn't work is one possible explanation. A measurement that can't detect the fix is another, so I checked that too.

### The two judges disagree

| Pass | Flagged by the failure judge | Of those, passed by the quality judge |
|:--|--:|--:|
| Pass 1 | 12 | 12 |
| Pass 2 | 11 | 11 |

The quality judge passed every sample that the failure judge rejected. The clearest conflict is in pass 2: the failure judge flagged four samples for poor tips, and the quality judge scored tips as useful in all 50. At least one judge is wrong, and only human labels can show which.

### The quality judge missed its own bar

I ran the quality judge on 50 samples from a [public home-repair dataset](https://huggingface.co/datasets/dipenbhuva/home-diy-repair-qa), expecting at least 95% to pass.

| Dimension | Benchmark samples passed |
|:--|--:|
| Tip usefulness | 45 of 50 |
| Safety specificity | 48 of 50 |
| Step actionability | 49 of 50 |
| Other five dimensions | 50 of 50 |
| **All eight** | **44 of 50 (88%)** |

The rubric in the repo now has clearer wording for tips and safety, but there is no saved rerun with it. This check also assumes the benchmark samples are good. It isn't a comparison with human labels, which is the test the judge still needs.

### The comparison wasn't controlled

- **The question mix changed.** Appliance questions went from 11 to 18 between passes, because each pass drew its own questions.
- **Questions repeated.** Only 30 of the 50 questions in pass 2 were unique, so the real sample is smaller than it looks.
- **Judge settings weren't applied.** The code sets a temperature of 0.2, but the line that sends it to the API is commented out. The judges ran on the provider's defaults.

## What I would do next

1. Send the judge settings to the API, and set the temperature to 0.
2. Label a set of samples by hand, and measure how often each judge agrees.
3. Use the same unique questions in both passes, so each one is its own control.
4. Increase the sample size, then test the prompt fix again.

**Stack:** Python, Pydantic, `gpt-4o-mini` through OpenRouter, Braintrust, Pandas and Matplotlib.

[View the code](https://github.com/kevinmartell91/synthetic-data-on-home-DIY) · [Pass 1 vs pass 2 report](https://github.com/kevinmartell91/synthetic-data-on-home-DIY/blob/main/src/results/comparison/improvement_report.json) · [Judge check report](https://github.com/kevinmartell91/synthetic-data-on-home-DIY/blob/main/src/data/phase_07/analysis/benchmark_comparison_report.json)
