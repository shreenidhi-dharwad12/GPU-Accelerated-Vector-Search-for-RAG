

\# GPU-Accelerated Vector Search for RAG



A CUDA-powered semantic retrieval engine for Retrieval-Augmented

Generation (RAG), featuring GPU-resident Top-K selection,

parallel similarity search, dynamic document question answering,

and real-time performance analytics.



!\[CUDA](https://img.shields.io/badge/CUDA-13.4-76B900)

!\[C++](https://img.shields.io/badge/C++-Native-blue)

!\[Python](https://img.shields.io/badge/Python-3.12-blue)

!\[FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688)

!\[React](https://img.shields.io/badge/React-Frontend-61DAFB)

!\[Platform](https://img.shields.io/badge/Platform-Windows-lightgrey)



\## Abstract



Vector retrieval is a critical component of modern RAG systems.

As the number of indexed embeddings increases, sequential

similarity computation and result transfer become performance

bottlenecks.



This project implements an exact vector search engine using

custom CUDA C++ kernels. It progressively optimizes retrieval

through memory coalescing, shared memory caching, warp-level

reduction, vectorized memory loads, and hierarchical GPU-side

Top-K selection.



The native engine is integrated with a dynamic PDF question

answering application and an interactive performance dashboard.



\## Key Results



Experiments conducted on an NVIDIA RTX 4500 Ada Generation GPU

using one million normalized 384-dimensional FP32 vectors,

with K = 5.



| Metric | Measured Result |

|---|---:|

| Sequential CPU retrieval | 133.7749 ms |

| Hybrid CUDA V1 retrieval | 5.9567 ms |

| Advanced CUDA V2 retrieval | 4.1028 ms |

| Retrieval speedup over sequential CPU | 32.61x |

| V2 scoring throughput | 247.03M vectors/sec |

| GPU Top-K selection | 0.0340 ms |

| Result payload reduction | 100,000x |

| Advanced DLL integration tests | 16/16 passed |



These results represent previously measured warm-index

retrieval performance. They exclude document ingestion,

embedding generation and LLM generation.



\## CUDA Execution Strategies



| Implementation | Execution Strategy |

|---|---|

| Sequential CPU | Single-threaded vector similarity scoring |

| Naive CUDA | One GPU thread per vector |

| Warp CUDA V1 | One warp per vector with cooperative reduction |

| Advanced CUDA V2 | Float4 loads and hierarchical GPU Top-K |



\## CUDA Optimization Techniques



\- Massive thread-level parallelism

\- Coalesced global memory access

\- Shared memory query caching

\- Warp-level shuffle reduction

\- Aligned 128-bit float4 memory loads

\- Persistent GPU-resident vector indexes

\- Reusable GPU workspace

\- Hierarchical GPU-side Top-K selection

\- Compact result transfer

\- Deterministic tie-breaking



\## System Architecture



```mermaid

flowchart TD

&#x20;   A\[React Dashboard] --> B\[FastAPI Backend]

&#x20;   B --> C\[PDF Extraction and Chunking]

&#x20;   C --> D\[MiniLM Semantic Embeddings]

&#x20;   D --> E\[Native CUDA C++ Engine]

&#x20;   E --> F\[CPU Baseline]

&#x20;   E --> G\[Naive CUDA]

&#x20;   E --> H\[Warp CUDA V1]

&#x20;   E --> I\[Advanced CUDA V2]

&#x20;   I --> J\[GPU-side Top-K Selection]

&#x20;   F --> K\[Performance Comparison]

&#x20;   G --> K

&#x20;   H --> K

&#x20;   J --> K

&#x20;   K --> L\[Selected Evidence Passages]

&#x20;   L --> M\[Gemini Flash-Lite]

&#x20;   M --> N\[Grounded Answer with Page Citations]

```



\## Mathematical Foundation



Document and query embeddings are L2-normalized before search.



Cosine similarity between normalized vectors is equivalent

to their dot product.



The CUDA engine performs exact similarity scoring across

all indexed vectors and retrieves the K highest-scoring

candidates.



\## Experimental Results



\### Scoring Performance



All latency values are in milliseconds.



| Vectors | CPU | Naive CUDA | Warp V1 | Vectorized V2 |

|---:|---:|---:|---:|---:|

| 1,000 | 0.1130 | 0.0435 | 0.0062 | 0.0056 |

| 10,000 | 1.1202 | 0.0437 | 0.0180 | 0.0145 |

| 100,000 | 12.4511 | 1.2120 | 0.3904 | 0.4139 |

| 1,000,000 | 133.1224 | 12.1225 | 4.0502 | 4.0481 |



\### Complete Warm-Index Retrieval



| Vectors | CPU (ms) | CUDA V1 (ms) | CUDA V2 (ms) | V2 Speedup |

|---:|---:|---:|---:|---:|

| 1,000 | 0.1197 | 0.0272 | 0.0304 | 3.93x |

| 10,000 | 1.1367 | 0.0693 | 0.0756 | 15.03x |

| 100,000 | 12.9063 | 0.5698 | 0.4774 | 27.03x |

| 1,000,000 | 133.7749 | 5.9567 | 4.1028 | 32.61x |



\### Result Transfer Efficiency



For one million vectors:



| Top-K | Full Score Payload | Compact Payload | Reduction |

|---:|---:|---:|---:|

| 1 | 4,000,000 bytes | 8 bytes | 500,000x |

| 5 | 4,000,000 bytes | 40 bytes | 100,000x |

| 10 | 4,000,000 bytes | 80 bytes | 50,000x |

| 20 | 4,000,000 bytes | 160 bytes | 25,000x |



The compact result contains one int32 vector ID and one

FP32 similarity score per candidate.



Payload reduction is a byte-count ratio, not a measured

latency speedup.



\## Key Engineering Observations



\- GPU acceleration becomes especially valuable as the

&#x20; indexed dataset grows.

\- GPU-side Top-K removes the need to download the entire

&#x20; similarity score array during dedicated V2 retrieval.

\- For small workloads, GPU ranking overhead can outweigh

&#x20; the transfer savings.

\- At one million vectors, V2 retrieval outperformed V1

&#x20; by approximately 1.45x.

\- Vectorized scoring alone produced little improvement

&#x20; over warp scoring at the largest tested workload.

\- The major V2 gain came from GPU-resident ranking and

&#x20; compact result transfer.



\## Application Features



\### Overview

Historical benchmark results and live compute-device information.



\### RAG Playground

Dynamic text-based PDF upload, semantic indexing,

document question answering, retrieved evidence, page citations

and per-query performance measurements.



\### Benchmark Lab

Executable native CUDA benchmarks across four dataset sizes,

four-way scoring comparisons, full retrieval comparisons,

scalability graphs and native execution logs.



\### Hardware Monitor

Live GPU utilization, temperature, power, clock speed,

VRAM consumption, CPU utilization and system memory.



\### Architecture Explorer

Visual explanation of parallel CUDA execution and

the complete retrieval pipeline.



\### Validation Lab

Numerical correctness checks, CPU-GPU ranking agreement,

advanced retrieval validation and manual RAG quality tests.



\## Technology Stack



| Layer | Technology |

|---|---|

| GPU computing | NVIDIA CUDA C++ |

| CPU baseline | Native C++ |

| Native integration | Python ctypes |

| Backend | FastAPI |

| Frontend | React and Vite |

| Visualization | Recharts |

| Embeddings | all-MiniLM-L6-v2 |

| Answer generation | Gemini 3.1 Flash-Lite |

| PDF processing | PyPDF |

| Hardware telemetry | NVIDIA NVML and Psutil |



\## Development Environment



| Component | Specification |

|---|---|

| GPU | NVIDIA RTX 4500 Ada Generation |

| Architecture | Ada Lovelace |

| Compute capability | 8.9 |

| VRAM | 24 GB |

| CUDA Toolkit | 13.4 |

| Compiler | Microsoft Visual C++ x64 |

| Python | 3.12.10 |

| OS | Windows |



\## Project Structure



```text

GPU-Accelerated-Vector-Search-for-RAG/

├── cuda/

│   ├── device\_test.cu

│   ├── vector\_search.cu

│   ├── vector\_search\_v2.cu

│   ├── search\_engine.cu

│   └── search\_engine\_v2.cu

├── backend/

│   ├── main.py

│   ├── cuda\_engine.py

│   └── cuda\_engine\_v2.py

├── frontend/

│   ├── src/

│   │   ├── App.jsx

│   │   ├── App.css

│   │   └── main.jsx

│   ├── index.html

│   └── package.json

├── tests/

│   ├── test\_cuda\_engine.py

│   └── test\_cuda\_engine\_v2.py

├── benchmarks/

├── docs/

├── requirements.txt

└── README.md

```



\## Installation



\### Prerequisites



\- CUDA-compatible NVIDIA GPU

\- NVIDIA driver and compatible CUDA Toolkit

\- Visual Studio C++ Build Tools

\- Python

\- Node.js and npm

\- Gemini API key for generated answers



\### Clone the Repository



```bash

git clone https://github.com/shreenidhi-dharwad12/GPU-Accelerated-Vector-Search-for-RAG.git

cd GPU-Accelerated-Vector-Search-for-RAG

```



\### Compile CUDA Programs



Open the x64 Native Tools Command Prompt.



```cmd

mkdir build

nvcc -O2 -arch=sm\_89 cuda\\device\_test.cu -o build\\device\_test.exe

nvcc -O3 -arch=sm\_89 -Xcompiler "/O2" cuda\\vector\_search.cu -o build\\vector\_search.exe

nvcc -O3 -arch=sm\_89 -Xcompiler "/O2" cuda\\vector\_search\_v2.cu -o build\\vector\_search\_v2.exe

nvcc -O3 -arch=sm\_89 -shared -Xcompiler "/O2" cuda\\search\_engine.cu -o build\\search\_engine.dll

nvcc -O3 -arch=sm\_89 -shared -Xcompiler "/O2" cuda\\search\_engine\_v2.cu -o build\\search\_engine\_v2.dll

```



The sm\_89 architecture flag targets Ada Lovelace.

Adjust this flag for other supported NVIDIA architectures.



\### Configure Python



```cmd

python -m venv .venv

.venv\\Scripts\\activate

python -m pip install -r requirements.txt

```



\### Run Correctness Tests



```cmd

build\\device\_test.exe

python tests\\test\_cuda\_engine.py

python tests\\test\_cuda\_engine\_v2.py

```



\### Run CUDA Benchmarks



```cmd

build\\vector\_search\_v2.exe 1000

build\\vector\_search\_v2.exe 10000

build\\vector\_search\_v2.exe 100000

build\\vector\_search\_v2.exe 1000000

```



\### Launch Backend



```cmd

set GEMINI\_API\_KEY=YOUR\_API\_KEY

set GEMINI\_MODEL=gemini-3.1-flash-lite

python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000

```



Without an API key, extractive retrieval fallback is available.



Swagger API documentation:

http://127.0.0.1:8000/docs



\### Launch Frontend



Open a separate terminal.



```cmd

cd frontend

npm install

npm run dev

```



Open:

http://localhost:5173



\## Validation



The advanced CUDA DLL was tested using four dataset sizes:



\- 1,000 vectors

\- 10,000 vectors

\- 100,000 vectors

\- 1,000,000 vectors



For each dataset, Top-K values of 1, 5, 10 and 20 were evaluated.



All 16 tested configurations passed ranking and returned-score

validation against the CPU reference.



Maximum observed returned-score error:

2.98e-08 in the advanced DLL integration tests.



\## RAG Quality Evaluation



Manual smoke tests were conducted using a 12-page technical

document about cache coherence and NUMA.



| Test | Observation |

|---|---|

| False sharing explanation | Correct |

| MSI, MESI and MOESI comparison | Correct |

| Numerical table retrieval | Correct |

| Supporting page citations | Correct in checked examples |

| Unsupported H100 question | Appropriately declined |

| Exact GCC compilation command | Minor flag capitalization error |



These tests are preliminary observations rather than a

comprehensive automated answer accuracy evaluation.



\## Limitations



\- The CPU baseline is sequential, not a tuned multicore baseline.

\- The engine implements exact exhaustive search rather than ANN.

\- The application currently maintains one active PDF index.

\- Scientific comparison mode executes both CUDA engines,

&#x20; increasing memory usage and total query latency.

\- Dedicated GPU-only retrieval is available in the V2 DLL,

&#x20; but the web application currently uses comparison mode.

\- Text extraction does not include OCR for scanned PDFs.

\- Gemini generation requires internet connectivity.

\- Retrieved document passages are sent to the configured

&#x20; cloud generation service.

\- GPU telemetry is sampled and may miss short kernel activity.

\- Benchmark results depend on hardware, workload and system load.

\- Formal recall evaluation and latency distributions remain future work.



\## Future Enhancements



\- Batched multi-query GPU retrieval

\- Tensor Core and cuBLAS acceleration

\- Comparison against FAISS or NVIDIA cuVS

\- Calibrated adaptive execution strategy

\- NVIDIA Nsight profiling

\- Multi-document indexing

\- Approximate nearest-neighbor search

\- Local LLM inference

\- Automated retrieval and answer-quality evaluation



\## Conclusion



This project demonstrates how native CUDA programming can

accelerate semantic vector retrieval while maintaining numerical

correctness.



GPU-resident Top-K selection reduces result-transfer overhead

and improves large-scale retrieval efficiency, providing a

practical foundation for accelerated RAG systems.



\## Academic Context



Course: Parallel and GPU Computing



Project: GPU-Accelerated Vector Search for RAG



An academic research prototype exploring GPU parallelism,

memory optimization and high-performance information retrieval.



