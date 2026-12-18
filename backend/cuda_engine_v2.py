
import ctypes
import threading
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DLL_PATH = ROOT / "build" / "search_engine_v2.dll"

dll = ctypes.CDLL(str(DLL_PATH))

FloatPtr = ctypes.POINTER(ctypes.c_float)
IntPtr = ctypes.POINTER(ctypes.c_int32)

dll.build_index.argtypes = [FloatPtr, ctypes.c_int]
dll.build_index.restype = ctypes.c_int

dll.search_index.argtypes = [FloatPtr] * 5
dll.search_index.restype = ctypes.c_int

dll.release_index.argtypes = []
dll.release_index.restype = None

dll.prepare_v2_workspace.argtypes = []
dll.prepare_v2_workspace.restype = ctypes.c_int

dll.release_v2_workspace.argtypes = []
dll.release_v2_workspace.restype = None

dll.search_topk_v2.argtypes = [
    FloatPtr,
    ctypes.c_int,
    IntPtr,
    FloatPtr,
    FloatPtr
]

dll.search_topk_v2.restype = ctypes.c_int


def ptr(array):
    return array.ctypes.data_as(FloatPtr)


class AdvancedCUDAEngine:

    def __init__(self):
        self.count = 0
        self.lock = threading.RLock()

    def build(self, embeddings):

        embeddings = np.ascontiguousarray(
            embeddings, dtype=np.float32
        )

        if (
            embeddings.ndim != 2
            or embeddings.shape[1] != 384
            or len(embeddings) == 0
        ):
            raise ValueError(
                "Expected nonempty 384D embeddings"
            )

        if not np.isfinite(embeddings).all():
            raise ValueError("Nonfinite embeddings")

        with self.lock:

            self.release()

            result = dll.build_index(
                ptr(embeddings), len(embeddings)
            )

            if result != 0:
                raise RuntimeError(
                    f"CUDA indexing failed: {result}"
                )

            result = dll.prepare_v2_workspace()

            if result != 0:

                self.release()

                raise RuntimeError(
                    f"GPU workspace failed: {result}"
                )

            self.count = len(embeddings)

    def release(self):

        with self.lock:

            dll.release_v2_workspace()
            dll.release_index()

            self.count = 0

    def search(self, query, k=5):

        query = np.ascontiguousarray(
            query, dtype=np.float32
        ).reshape(-1)

        if query.size != 384:
            raise ValueError("Invalid query dimensions")

        if not np.isfinite(query).all():
            raise ValueError("Nonfinite query")

        with self.lock:

            if self.count == 0:
                raise RuntimeError("No indexed document")

            k = max(1, min(int(k), self.count, 20))

            ids = np.empty(k, dtype=np.int32)
            scores = np.empty(k, dtype=np.float32)
            timings = np.zeros(5, dtype=np.float32)

            result = dll.search_topk_v2(
                ptr(query),
                k,
                ids.ctypes.data_as(IntPtr),
                ptr(scores),
                ptr(timings)
            )

            if result != 0:
                raise RuntimeError(
                    f"Advanced CUDA search failed: {result}"
                )

            scoring, topk, upload, download, total = (
                float(x) for x in timings
            )

            return {
                "results": [
                    {
                        "id": int(i),
                        "score": float(s)
                    }
                    for i, s in zip(ids, scores)
                ],
                "metrics": {
                    "strategy": "GPU-resident Top-K V2",
                    "vectors": self.count,
                    "dimensions": 384,
                    "top_k": k,
                    "optimized_gpu_ms": scoring,
                    "gpu_topk_ms": topk,
                    "upload_ms": upload,
                    "download_ms": download,
                    "gpu_retrieval_ms": total,
                    "throughput": (
                        self.count * 1000
                        / max(scoring, 1e-9)
                    ),
                    "result_transfer_bytes": k * 8,
                    "baseline_transfer_bytes": (
                        self.count * 4
                    ),
                    "transfer_reduction": (
                        self.count * 4 / (k * 8)
                    )
                }
            }


engine_v2 = AdvancedCUDAEngine()
