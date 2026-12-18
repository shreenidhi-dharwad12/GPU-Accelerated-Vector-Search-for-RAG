
import ctypes
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DLL_PATH = ROOT / "build" / "search_engine.dll"

dll = ctypes.CDLL(str(DLL_PATH))

FloatPtr = ctypes.POINTER(ctypes.c_float)

dll.build_index.argtypes = [FloatPtr, ctypes.c_int]
dll.build_index.restype = ctypes.c_int

dll.search_index.argtypes = [FloatPtr] * 5
dll.search_index.restype = ctypes.c_int

dll.release_index.argtypes = []
dll.release_index.restype = None


def ptr(array):
    return array.ctypes.data_as(FloatPtr)


class CUDAEngine:
    def __init__(self):
        self.count = 0
        self.lock = threading.RLock()

    def build(self, embeddings):
        embeddings = np.ascontiguousarray(
            embeddings, dtype=np.float32
        )

        if embeddings.ndim != 2 or embeddings.shape[1] != 384:
            raise ValueError("Expected 384-dimensional embeddings")

        with self.lock:
            self.count = 0

            result = dll.build_index(
                ptr(embeddings), len(embeddings)
            )

            if result != 0:
                raise RuntimeError(f"CUDA indexing failed: {result}")

            self.count = len(embeddings)

    def search(self, query, k=5):
        query = np.ascontiguousarray(
            query, dtype=np.float32
        ).reshape(-1)

        if query.size != 384:
            raise ValueError("Invalid query dimensions")

        with self.lock:
            if self.count == 0:
                raise RuntimeError("No indexed document")

            n = self.count
            k = max(1, min(int(k), n))

            cpu = np.zeros(n, dtype=np.float32)
            naive = np.zeros(n, dtype=np.float32)
            gpu = np.zeros(n, dtype=np.float32)
            timings = np.zeros(5, dtype=np.float32)

            result = dll.search_index(
                ptr(query),
                ptr(cpu),
                ptr(naive),
                ptr(gpu),
                ptr(timings)
            )

            if result != 0:
                raise RuntimeError(f"CUDA search failed: {result}")

            start = time.perf_counter()
            cpu_ids = np.argsort(-cpu, kind="stable")[:k]
            cpu_topk_ms = (time.perf_counter() - start) * 1000

            start = time.perf_counter()
            gpu_ids = np.argsort(-gpu, kind="stable")[:k]
            gpu_topk_ms = (time.perf_counter() - start) * 1000

            cpu_ms, naive_ms, gpu_ms, upload_ms, download_ms = (
                float(x) for x in timings
            )

            cpu_total = cpu_ms + cpu_topk_ms
            gpu_total = upload_ms + gpu_ms + download_ms + gpu_topk_ms

            return {
                "results": [
                    {
                        "id": int(i),
                        "score": float(gpu[i])
                    }
                    for i in gpu_ids
                ],
                "metrics": {
                    "vectors": n,
                    "dimensions": 384,
                    "cpu_ms": cpu_ms,
                    "naive_gpu_ms": naive_ms,
                    "optimized_gpu_ms": gpu_ms,
                    "upload_ms": upload_ms,
                    "download_ms": download_ms,
                    "cpu_topk_ms": cpu_topk_ms,
                    "gpu_topk_ms": gpu_topk_ms,
                    "cpu_retrieval_ms": cpu_total,
                    "gpu_retrieval_ms": gpu_total,
                    "kernel_speedup": cpu_ms / max(gpu_ms, 1e-9),
                    "retrieval_speedup": cpu_total / max(gpu_total, 1e-9),
                    "max_error": float(np.max(np.abs(cpu - gpu))),
                    "naive_max_error": float(np.max(np.abs(cpu - naive))),
                    "topk_match": bool(np.array_equal(cpu_ids, gpu_ids)),
                    "throughput": n * 1000 / max(gpu_ms, 1e-9)
                }
            }


engine = CUDAEngine()
