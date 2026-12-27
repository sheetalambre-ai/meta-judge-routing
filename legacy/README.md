# Legacy code

Kept for the record. **Do not cite any number produced here.** Nothing in `src/` or `scripts/` depends on it.

## `prototype_v1/`

The first version of the project, with its original figures and tables. Its headline result (accuracy 0.6775 at cost 0.1775) is invalid:

- It read the NLI model's *contradiction* column as entailment.
- Its LLM judge turned every request failure into a "0" and cached it, so it answered 0 on all 400 test items.

The scripts were later corrected and `tests/test_legacy_regression.py` covers both bugs. The figures, tables and `full_results.json` are the original, invalid outputs.

## `sadr_v2/`

Scripts for the second version, which proposed Signed-Advantage Deferral Routing (SADR). The method is implemented correctly but its claims did not survive the audit in [`docs/AUDIT_REPORT.md`](../docs/AUDIT_REPORT.md): no gain over the best single judge, and a harm-control result that is true by construction. These scripts read git-ignored caches and will not run from a fresh clone.
