# Compact five-model results

Configuration summaries of the completed campaign; these are not outputs from
the portable launcher introduced by this integration.

| File | Contents |
| --- | --- |
| `index.json` | Original experiment IDs, nodes, controller durations and source-file SHA-256 values |
| `<model>/run_metrics.csv` | 64 measured configurations per model |
| `<model>/paired_comparisons.csv` | 32 matched OFF/ON comparisons with paired-session intervals |
| `<model>/protocol.json` | Recorded scientific settings and frozen input identities |
| `<model>/context_summary.json` | Complete-input context validation |
| `<model>/rq3_key_findings.json` | Selected recorded findings |
| `summary.csv`, `quality.csv` | Rebuilt five-model performance and 20 model/dataset quality summaries |
| `ttft_factor_effects.png` | Rebuilt request-weighted TTFT effects by prompt/history/concurrency |

Five models contributed 320 configurations, 682,800 scored responses and 1,600
warmups. Summed controller elapsed time was 296.61 hours, including startup and
grading; this is not calendar elapsed time or summed measured inference time.

TTFT reductions compare request-weighted means: `100 * (1 - ON / OFF)`.
Accuracy differences use unrounded rates and are reported in percentage points.
Cache reuse counts reused input tokens, not request hit rates. Rates divide
summed counts by summed measured inference durations, excluding startup, warmups
and grading. Quality goodput counts correct, error-free, untruncated responses
satisfying TTFT <= 1,000 ms, TPOT <= 100 ms/token and E2E <= 60,000 ms. Truncated
responses remain in automatic-quality denominators.

Caching improved mean TTFT in 157/160 pairs. Long-prompt reductions range from
16.38% to 72.68%; quality-goodput gains range from 4.43% to 11.26%. The 20 pooled
quality differences range from -1.067 to +0.838 percentage points; these bounds
do not describe every individual configuration.

Qwen ran on 6a-21 and the others on 6a-20. Within-model comparisons are primary;
native templates and architectures differ. All ON cells preceded OFF. There is
one independent run per configuration. Bootstrap intervals resample paired
sessions (2,000 samples, seed 42), not independent runs. Human ratings are pending.

Original answers, token traces, witness logs, weights, container stores and
private rating mappings remain in server archives. These summaries reproduce
aggregate tables and the TTFT plot; they cannot generate new token distributions
or rescore answers absent from the package.
