from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.ml.training import train_best_model


def main() -> None:
    result = train_best_model()
    metadata = result["metadata"]
    comparison = result["comparison"]
    print("Best model:", metadata["best_model_name"])
    print("Test metrics:", json.dumps(metadata["test_metrics"], indent=2))
    print("\nModel comparison:")
    print(comparison.to_string(index=False))


if __name__ == "__main__":
    main()
