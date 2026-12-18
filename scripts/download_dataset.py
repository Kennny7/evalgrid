"""Standalone helper script to download public benchmark datasets into data/seed/."""

from __future__ import annotations

import json
from pathlib import Path

from evalgrid.datasets.public_loader import download_public_benchmarks

if __name__ == "__main__":
    seed_dir = Path("data/seed")
    result = download_public_benchmarks(seed_dir, force=True)
    print(
        json.dumps(
            {
                "squad_count": len(result["squad_cases"]),
                "squad_source": result["squad_source"],
                "truthfulqa_count": len(result["truthful_cases"]),
                "truthfulqa_source": result["truthful_source"],
            },
            indent=2,
        )
    )
