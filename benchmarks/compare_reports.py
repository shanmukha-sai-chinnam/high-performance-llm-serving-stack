#!/usr/bin/env python3
"""Compare multiple benchmark JSON reports into a side-by-side Markdown table."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def render_comparison(files: list[Path]) -> str:
    rows = []
    for path in files:
        data = json.loads(path.read_text(encoding="utf-8"))
        name = path.stem
        rows.append(
            f"| {name} | {data.get('requests_per_sec', 0)} | "
            f"{data.get('output_tokens_per_sec', 0)} | "
            f"{data.get('ttft_ms', {}).get('p50', 0)} / {data.get('ttft_ms', {}).get('p95', 0)} | "
            f"{data.get('tpot_ms', {}).get('p50', 0)} / {data.get('tpot_ms', {}).get('p95', 0)} | "
            f"{data.get('goodput_slo_pct', 0)}% |"
        )

    header = (
        "| Run | Req/s | Tok/s | TTFT p50/p95 (ms) | TPOT p50/p95 (ms) | SLO Goodput |\n"
        "| :--- | ---: | ---: | ---: | ---: | ---: |"
    )
    return header + "\n" + "\n".join(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare LLM serving benchmark reports")
    parser.add_argument("reports", nargs="+", type=Path)
    args = parser.parse_args()
    print(render_comparison(args.reports))


if __name__ == "__main__":
    main()
