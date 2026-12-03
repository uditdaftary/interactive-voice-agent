"""Command line: `python -m voice_agent.builtin fetch [--model qwen3.5-4b] [--backend auto]`.

Run it from the repository root: the downloads go under `models/llm/` and `vendor/` there.
"""

from __future__ import annotations

import argparse
import logging
import sys
import zipfile
from collections.abc import Sequence

from voice_agent.builtin.fetch import FetchError, fetch
from voice_agent.builtin.manifest import DEFAULT_MODEL, load_manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m voice_agent.builtin", description="Built-in model tools.")
    commands = parser.add_subparsers(dest="command", required=True)
    fetch_parser = commands.add_parser("fetch", help="download and check the pinned llama.cpp server and model")
    fetch_parser.add_argument("--model", default=DEFAULT_MODEL, choices=sorted(load_manifest().models))
    fetch_parser.add_argument("--backend", default="auto", choices=("auto", "cuda", "cpu"))
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(message)s")  # shows why `auto` chose its backend
    try:
        fetch(args.model, args.backend)
    except (FetchError, OSError, zipfile.BadZipFile) as exc:  # a full disk or a damaged zip is an error line, not a traceback
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
