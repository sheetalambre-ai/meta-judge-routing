"""Command line: python -m meta_judge check --document source.txt --answer "..."

Exit codes: 0 supported, 1 not supported, 2 error (no verdict), 3 indeterminate.
"""

from __future__ import annotations

import argparse
import json
import sys

from meta_judge.cascade import MODES, Cascade, CascadeSettings
from meta_judge.judgment import Judgment


def _read(value: str) -> str:
    if value == "-":
        return sys.stdin.read()
    with open(value, encoding="utf-8") as f:
        return f.read()


EXIT_CODES = {Judgment.SUPPORTED: 0, Judgment.INDETERMINATE: 3}  # every other judgment exits with 1


def render(verdict) -> str:
    def label(judgment):
        return judgment.value.upper().replace("_", " ")

    lines = [f"{label(verdict.judgment)}  (decided by {verdict.decided_by}"
             f"{', escalated' if verdict.escalated else ''}, {verdict.latency_ms:.0f} ms)"]
    lines += [f"  [{label(s.judgment)}] {s.text}"
              f"{'  (another part of the source may conflict)' if s.conflicting_evidence else ''}"
              for s in verdict.sentences]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="meta_judge", description=__doc__)
    check = ap.add_subparsers(dest="cmd", required=True).add_parser(
        "check", help="check whether an answer is supported by a document")
    check.add_argument("--document", required=True, help="text file with the source, or - for stdin")
    answer = check.add_mutually_exclusive_group(required=True)
    answer.add_argument("--answer", help="the answer text")
    answer.add_argument("--answer-file", help="text file with the answer")
    check.add_argument("--mode", choices=MODES, default="cascade")
    check.add_argument("--settings", help="JSON thresholds; the default ships with the package")
    check.add_argument("--offline", action="store_true", help="use only models that are already downloaded")
    check.add_argument("--json", action="store_true", help="print the full result as JSON")
    args = ap.parse_args(argv)
    try:
        document = _read(args.document)
        text = args.answer if args.answer is not None else _read(args.answer_file)
        cascade = Cascade(CascadeSettings.load(args.settings), download=not args.offline)
        verdict = cascade.check(document, text, args.mode)
    except Exception as error:  # an uncaught one would exit with 1, which means "not supported"
        print(f"error: {type(error).__name__}: {error}", file=sys.stderr)
        return 2
    print(json.dumps(verdict.to_dict(), indent=2, ensure_ascii=False) if args.json else render(verdict))
    return EXIT_CODES.get(verdict.judgment, 1)


if __name__ == "__main__":
    raise SystemExit(main())
