
import sys
import json
from pathlib import Path

import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1])
)

from backend.cuda_engine import engine

rng = np.random.default_rng(42)

data = rng.random((100000, 384), dtype=np.float32)
query = rng.random(384, dtype=np.float32)

data /= np.linalg.norm(data, axis=1, keepdims=True)
query /= np.linalg.norm(query)

engine.build(data)

result = engine.search(query, k=5)

print("\n===== PYTHON-CUDA INTEGRATION =====")
print(json.dumps(result, indent=4))

metrics = result["metrics"]

assert metrics["max_error"] < 1e-5
assert metrics["naive_max_error"] < 1e-5
assert metrics["topk_match"]

print("\nPYTHON-CUDA INTEGRATION: PASSED")
