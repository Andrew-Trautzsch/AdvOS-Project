# Official IFEval code and fixed history responses

Source: https://github.com/google-research/google-research/tree/e6890f85757dd84e27ca6df2dd30651dafad28e0/instruction_following_eval
Revision: `e6890f85757dd84e27ca6df2dd30651dafad28e0`. Upstream Python files and saved GPT-4 responses are unmodified.
Apache-2.0 license: `LICENSE`. File checksums: `SHA256SUMS.json`.

The published response bank is used only for fixed replay histories, not as gold
answers. Its responses are not guaranteed to satisfy every instruction. We match
by exact original prompt text. Current input key 2785 differs from the bank's
older prompt (three placeholders versus one), so it is excluded from sampling.
All other 540 input prompts have exact matches. No fuzzy matching or prompt edits.

Runtime dependencies are pinned in `docker/requirements-ifeval.txt`; `absl-py`
is the installable package providing the upstream `absl` import. The benchmark
image includes NLTK resources; grading makes no runtime downloads. Our wrapper
seeds Python random and langdetect to keep randomized fallback checks repeatable.
