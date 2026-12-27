# The first prototype

The June 2026 version of this project, moved here byte for byte. **Its results are invalid. Do not cite them.**

- It read the NLI model's *contradiction* column as "supported".
- Its LLM judge turned every request failure into a "0" and cached it, so it answered 0 on all 400 test items.

Its headline of 67.75% accuracy at 18% of the cost comes from those two errors. The code is unfixed and nothing depends on it. [docs/AUDIT.md](../docs/AUDIT.md) explains what replaced it.
