# RQ3 integration and validation

## Branches and source identity

The `evaluators` branch at `99aa134ab613bbbbaa0fc6dd5d1a2d85f3a094dc`
was fast-forwarded to the freshly fetched `prompts` branch at
`73db3b263a3804d9caa83e55d8bc068428c6ddfa`. This retains the teammate's original
dataset preparation, four evaluators, benchmark Dockerfile and wrapper changes.

The BBH choice-label correction, diagnostic scoring, ASCII-safe CSV helpers,
streaming client and grading integration come from the source frozen in the
completed campaign. `rq3/source-provenance.json` identifies their original hashes.
The existing GSM8K evaluator did not need another change.

The portable `rq3/prepare_full.py` replaces the old preparation scripts' references
to a previous experiment and one user's directories with CLI paths and pinned
model specifications. The controller's HF mount, cache path, GPU and container
name now come from the prepared configuration. Recovery validates the prepared
root identity instead of one hard-coded Phi directory. An operator's launch or
recovery command is recorded without copying historic authorization records.

The committed compact data are unmodified source summaries of the original
campaign. They are not measurements from the relocated launcher. No GPU
inference or full experiment was started as part of this integration.

## Checks performed

- CPU benchmark container: 32 test methods discovered; 30 passed and two opt-in
  HumanEval execution methods were skipped. Checks cover all downloaded GSM8K
  and BBH references, ambiguous choices, code extraction, IFEval constraints and
  checker provenance, runner diagnostics, synthetic SSE timing, session ordering,
  native EOS accounting, ASCII round trips and bounded retry selection.
- Separately opted into the HumanEval execution fixture method: all ten
  equivalent/incorrect/syntax/error/timeout cases passed in restricted CPU-only
  containers. The existing 164-canonical-completion execution method was not
  repeated during integration.
- The portable preparer generated all 16 input files: 34,140 request rows.
  Their SHA-256 values match all 80 corresponding model/input entries in the
  five recorded protocols, including the IFEval singleton and final partial
  sessions. No weights were loaded or API requests sent.
- Generation settings, prompt identities, SLOs, cache order, EOS settings and
  the context limit match the recorded Qwen protocol.
- The summary rebuild reproduces 682,800 scored responses, 157 improved TTFT
  pairs, 296.61 summed controller hours, and all five published performance and
  quality-goodput summaries. Accuracy deltas use unrounded values.
- Source CSVs/protocols match their recorded source-file hashes. Existing local
  smoke workloads and early run outputs were preserved byte-for-byte and are
  excluded from the commit.
- Python syntax, whitespace, result-plot rendering and the staged file set were
  checked. Weights, caches, raw response logs, private rating mappings and
  credentials are not part of this integration.

## Execution boundary

Scoring, stream handling, input preparation and summary rebuilding were executed
without a GPU. The new launcher/controller paths were adapted from the completed
campaign but were not exercised in a new end-to-end GPU run. A future run must
pass model checksum, native-tokenizer, harness, resource and GPU-ownership gates.

There is one independent run per configuration and no completed human ratings.
The paired-session bootstrap is not a substitute for independent repetitions.
The cluster's current reservation rules still apply to any new measurement.
