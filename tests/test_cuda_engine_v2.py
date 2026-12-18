
import sys
from pathlib import Path

import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1])
)

from backend.cuda_engine_v2 import engine_v2

rng = np.random.default_rng(42)

try:

    for n in [1000, 10000, 100000, 1000000]:

        print("\n" + "=" * 55)
        print(f"ADVANCED CUDA ENGINE TEST: {n:,} VECTORS")
        print("=" * 55)

        data = rng.random(
            (n, 384), dtype=np.float32
        )

        data -= 0.5

        data /= np.linalg.norm(
            data, axis=1, keepdims=True
        )

        query = rng.random(
            384, dtype=np.float32
        ) - 0.5

        query /= np.linalg.norm(query)

        engine_v2.build(data)

        reference = data @ query

        for k in [1, 5, 10, 20]:

            expected = np.argsort(
                -reference, kind="stable"
            )[:k]

            # Warmup.
            for _ in range(3):
                engine_v2.search(query, k)

            result = engine_v2.search(query, k)

            ids = np.array([
                item["id"]
                for item in result["results"]
            ])

            scores = np.array([
                item["score"]
                for item in result["results"]
            ])

            metrics = result["metrics"]

            match = np.array_equal(ids, expected)

            error = np.max(
                np.abs(scores - reference[ids])
            )

            passed = match and error < 1e-5

            print(f"\nTop-K: {k}")
            print(f"Ranking match: {match}")
            print(f"Maximum returned-score error: {error:.3e}")

            print(
                "GPU scoring: "
                f"{metrics['optimized_gpu_ms']:.4f} ms"
            )

            print(
                "GPU Top-K: "
                f"{metrics['gpu_topk_ms']:.4f} ms"
            )

            print(
                "GPU retrieval: "
                f"{metrics['gpu_retrieval_ms']:.4f} ms"
            )

            print(
                "Result transfer: "
                f"{metrics['result_transfer_bytes']} bytes"
            )

            print(
                "Validation:",
                "PASSED" if passed else "FAILED"
            )

            assert passed, "CUDA validation failed"

        engine_v2.release()
        del data, reference

    print("\nALL ADVANCED CUDA TESTS PASSED")

finally:

    engine_v2.release()
