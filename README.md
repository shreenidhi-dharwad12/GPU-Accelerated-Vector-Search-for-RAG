# GPU-Accelerated Vector Search for RAG

### Design, Implementation and Experimental Evaluation of a Native CUDA-Based Semantic Retrieval Engine

![CUDA](https://img.shields.io/badge/CUDA-Native%20GPU%20Computing-76B900?style=flat-square&logo=nvidia)
![C++](https://img.shields.io/badge/C%2B%2B-Native%20Engine-00599C?style=flat-square&logo=cplusplus)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?style=flat-square&logo=fastapi)
![React](https://img.shields.io/badge/React-Frontend-61DAFB?style=flat-square&logo=react)
![NVIDIA](https://img.shields.io/badge/NVIDIA-RTX%204500%20Ada-76B900?style=flat-square&logo=nvidia)

**Course:** Parallel and GPU Computing  
**Project Category:** GPU Systems, Parallel Computing and Retrieval-Augmented Generation  
**Implementation:** Native CUDA C++, Python, FastAPI and React  
**Experimental Platform:** NVIDIA RTX 4500 Ada Generation  

---

## 1. Abstract

Retrieval-Augmented Generation (RAG) combines information retrieval with large language models to generate responses grounded in external documents. As the number of document embeddings increases, similarity computation and ranking become computationally expensive.

This project implements a native CUDA-based vector search engine designed to accelerate exact semantic retrieval through GPU parallelism.

The implementation investigates four computational strategies:

1. Sequential CPU execution.
2. Naive CUDA execution.
3. Warp-level optimized CUDA execution (V1).
4. Vectorized CUDA execution with GPU-resident Top-K selection (V2).

The optimized retrieval engine is integrated with a dynamic PDF-based RAG application, enabling semantic document retrieval, grounded answer generation, real-time performance analysis and hardware monitoring.

Experimental evaluation on an NVIDIA RTX 4500 Ada demonstrated a peak retrieval speedup of **41.78x against a sequential CPU baseline in the selected reference benchmark series**, together with a **100,000x reduction in result payload size** for one million vectors at K=5.

---

## 2. Experimental Highlights

| Experimental Metric | Measured Result |
|---|---:|
| Maximum evaluated dataset | 1,000,000 vectors |
| Embedding dimensionality | 384 |
| Peak V2 retrieval speedup in selected series | 41.78x |
| V2 retrieval latency at 1M vectors | 4.1192 ms |
| V2 scoring throughput at 1M vectors | 247.76 million vectors/s |
| Maximum evaluated result payload reduction | 100,000x |
| Advanced CUDA integration tests | 16/16 passed |
| Formal document retrieval test cases | 24 |
| Page Recall@10 | 95.83% |
| Hit Rate@5 | 100% |
| CPU-GPU ranking agreement | 100% in evaluated tests |

The reported speedup measures warm-index retrieval against a sequential CPU implementation. It does not represent acceleration of the entire RAG pipeline.

---

## 3. Aim

To design, implement, optimize and experimentally evaluate a GPU-accelerated vector search engine for document-based Retrieval-Augmented Generation using native CUDA parallel programming.

---

## 4. Objectives

- Implement exact vector similarity search using CUDA C++.
- Establish a sequential CPU reference implementation.
- Compare naive and optimized GPU kernels.
- Investigate coalesced memory access and warp-level reduction.
- Implement vectorized memory loads using float4.
- Perform Top-K candidate selection directly on the GPU.
- Reduce GPU-to-CPU result transfer overhead.
- Integrate CUDA retrieval with a dynamic PDF question-answering system.
- Evaluate computational performance across multiple dataset sizes.
- Validate numerical correctness and ranking consistency.
- Quantify retrieval quality using reference-page relevance judgments.
- Visualize system performance through an interactive dashboard.

---

## 5. Problem Statement

Traditional sequential vector similarity search requires each query embedding to be compared against every indexed document embedding.

For N vectors of dimensionality D, exact similarity scoring requires O(ND) computational work.

As the indexed dataset grows, sequential execution becomes increasingly expensive.

GPU architectures provide massive parallelism, allowing multiple similarity calculations to execute concurrently.

However, inefficient memory access, synchronization overhead, host-device communication and CPU-side ranking can reduce the benefits of GPU acceleration.

This project investigates these bottlenecks and implements optimized computational strategies to reduce retrieval latency while preserving numerical accuracy and ranking consistency.

---

## 6. System Requirements

### 6.1 Hardware Configuration

| Component | Experimental Configuration |
|---|---|
| GPU | NVIDIA RTX 4500 Ada Generation |
| GPU architecture | NVIDIA Ada Lovelace |
| Compute capability | 8.9 |
| GPU memory | Approximately 24 GB |
| Streaming multiprocessors | 60 |
| Warp size | 32 threads |
| Maximum threads per block | 1024 |
| CPU logical cores | 32 |
| System memory | Approximately 64 GB |

### 6.2 Software Configuration

| Software | Purpose |
|---|---|
| Windows x64 | Experimental operating system |
| CUDA Toolkit | Native GPU programming |
| NVIDIA GPU driver | CUDA runtime support |
| Visual Studio C++ Build Tools | Host C++ compilation |
| Python 3.12 | Backend and evaluation |
| Node.js and npm | Frontend development |
| NumPy | Numerical reference operations |
| Sentence Transformers | Semantic embedding generation |
| PyPDF | PDF text extraction |
| FastAPI | Backend REST API |
| React and Vite | Interactive frontend |
| Recharts | Performance visualization |
| NVIDIA NVML | GPU telemetry |
| psutil | CPU and system monitoring |
| Google Gemini API | Grounded answer generation |
| Matplotlib | Experimental comparison graphs |

---

## 7. System Architecture

### 7.1 End-to-End RAG Architecture

The system separates document ingestion, semantic embedding, native vector retrieval, answer generation and performance visualization into independent processing stages.

```mermaid
flowchart TD
    U["User / React Dashboard"]

    subgraph INGEST["Document Ingestion"]
        P["PDF Upload"]
        E["Text Extraction - PyPDF"]
        C["Page-aware Text Chunking"]
        M["MiniLM Semantic Embeddings"]
        N["L2 Normalization - 384 Dimensions"]

        P --> E --> C --> M --> N
    end

    subgraph QUERY["Query Processing"]
        Q["Natural Language Question"]
        QE["Query Embedding"]
        QN["L2 Normalization"]

        Q --> QE --> QN
    end

    subgraph RETRIEVAL["Native CUDA Retrieval Engine"]
        H["Host Memory - CPU Reference Index"]
        G["Persistent GPU Vector Index"]
        CPU["Sequential CPU Reference"]
        NG["Naive CUDA Scoring"]
        V1["CUDA V1 - Warp-level Scoring"]
        V2["CUDA V2 - Vectorized Scoring"]
        T["GPU-resident Top-K Selection"]
        R["Ranking Comparison and Result Selection"]

        H --> CPU --> R
        G --> NG --> R
        G --> V1 --> R
        G --> V2 --> T --> R
    end

    subgraph GENERATION["Grounded Generation"]
        S["Retrieve Source Passages"]
        L["Gemini Flash-Lite"]
        A["Answer with Page Citations"]

        S --> L --> A
    end

    subgraph ANALYTICS["Performance and Validation"]
        B["CPU and GPU Timing"]
        K["Ranking Agreement"]
        D["Result Transfer Efficiency"]
        NV["NVML and CPU Telemetry"]
    end

    U --> P
    U --> Q
    N --> H
    N --> G
    QN --> CPU
    QN --> NG
    QN --> V1
    QN --> V2
    R --> S
    R --> B
    R --> K
    T --> D
    A --> U
    B --> U
    K --> U
    D --> U
    NV --> U
```

The PDF embeddings remain resident in GPU memory after index construction. Subsequent queries reuse the existing index rather than transferring the entire dataset for every retrieval operation.

### 7.2 Native CUDA Execution Architecture

```mermaid
flowchart LR
    subgraph HOST["Host - CPU"]
        Q["Normalized Query"]
        I["Persistent Host Index"]
        CR["Sequential CPU Reference"]
        CT["CPU Top-K Ranking"]

        I --> CR --> CT
        Q --> CR
    end

    subgraph DEVICE["Device - NVIDIA GPU"]
        V["Persistent Vector Index"]
        SM["Shared Query Cache"]
        W1["V1 Warp-level Processing"]
        W2["V2 Vectorized float4 Processing"]
        S1["Warp Shuffle Reduction"]
        S2["Warp Shuffle Reduction"]
        SC1["V1 Similarity Scores"]
        SC2["V2 Similarity Scores"]
        TK["Hierarchical GPU Top-K"]

        V --> W1
        V --> W2
        SM --> W1
        SM --> W2
        W1 --> S1 --> SC1
        W2 --> S2 --> SC2 --> TK
    end

    Q -->|"Query upload"| SM

    SC1 -->|"Full score array"| HT["Host Top-K"]
    TK -->|"K IDs and K Scores"| VR["Compact Results"]

    CT --> VAL["Numerical and Ranking Validation"]
    HT --> VAL
    VR --> VAL

    VAL --> OUT["Retrieved Document Passages"]
```

In scientific comparison mode, both CUDA retrieval paths execute for experimental analysis. The application checks ranking agreement and selects a retrieval result based on validation and measured retrieval latency.

### 7.3 Software Layer Architecture

```mermaid
flowchart TB
    UI["Presentation Layer - React and Vite"]
    API["Application Layer - FastAPI REST API"]

    DOC["Document Processing - PyPDF"]
    EMB["Embedding Layer - MiniLM"]
    RAG["Generation Layer - Gemini"]

    PY["Python CUDA Interface - ctypes"]

    C1["Native CUDA Engine V1"]
    C2["Native CUDA Engine V2"]

    GPU["NVIDIA RTX 4500 Ada"]

    SYS["System Telemetry - NVML and psutil"]

    UI <--> API
    API --> DOC
    API --> EMB
    API --> RAG
    API --> PY
    API --> SYS
    PY --> C1
    PY --> C2
    C1 --> GPU
    C2 --> GPU
    SYS --> GPU
```

---

## 8. Theoretical Background

### 8.1 Semantic Vector Embeddings

The system uses the all-MiniLM-L6-v2 sentence-transformer model to represent document passages and user queries as 384-dimensional floating-point vectors.

Semantically related passages are expected to occupy nearby regions in the embedding space.

### 8.2 Cosine Similarity

Cosine similarity measures the angular similarity between a query vector q and a document vector v.

$$
s(q,v)=
\frac{\sum_{i=1}^{D}q_i v_i}
{\sqrt{\sum_{i=1}^{D}q_i^2}\sqrt{\sum_{i=1}^{D}v_i^2}}
$$

Since the embeddings are L2-normalized:

$$
\lVert q\rVert_2=\lVert v\rVert_2=1
$$

Therefore, cosine similarity reduces to a dot product:

$$
s(q,v)=q\cdot v=\sum_{i=1}^{384}q_i v_i
$$

The GPU computes these dot products concurrently across many indexed vectors.

### 8.3 Top-K Retrieval

Given N indexed vectors and their similarity scores, Top-K retrieval returns the K highest-ranked candidates.

Let the selected candidate indices be:

$$
I_K(q)=\{i_1,i_2,\ldots,i_K\}
$$

The selected candidates are ranked in descending order of similarity:

$$
s(q,v_{i_1})\geq s(q,v_{i_2})\geq\cdots\geq s(q,v_{i_K})
$$

The selected candidate IDs are mapped back to their original document passages and page numbers.

### 8.4 CUDA Parallelism

A CUDA kernel executes using a hierarchy of grids, thread blocks and threads.

On the experimental platform, one warp contains 32 threads.

The optimized implementation assigns cooperative warp-level processing to vector similarity computation, allowing multiple lanes to process different components of the same embedding.

---

## 9. Implementation Methodology

### 9.1 Sequential CPU Baseline

The CPU reference implementation processes document vectors sequentially.

For each vector, it calculates the dot product with the query embedding and ranks the resulting scores.

This implementation establishes the baseline for performance and numerical correctness comparisons.

### 9.2 Naive CUDA Implementation

The naive implementation assigns one GPU thread to each document vector.

Each thread independently computes the similarity score over all 384 dimensions.

Although this introduces parallelism, the memory access pattern can be inefficient because adjacent threads access different document vectors.

### 9.3 Optimized CUDA V1

The V1 implementation assigns one warp to each vector.

Its optimization techniques include:

- Cooperative processing across 32 warp lanes.
- Coalesced global memory accesses.
- Shared-memory caching of query components.
- Warp-level shuffle reduction.
- Persistent GPU index allocation.

The computed similarity scores are transferred to the host for Top-K selection.

### 9.4 Advanced CUDA V2

The V2 implementation further improves the retrieval pipeline using:

- Vectorized float4 memory loads.
- Warp-level computation.
- GPU-resident candidate selection.
- Hierarchical merging of ranked candidates.
- Compact result transfer.

Unlike V1, V2 performs Top-K selection on the GPU and transfers only the selected IDs and similarity scores back to the CPU.

### 9.5 Computational Strategy Comparison

| Strategy | Parallelism | Ranking Location | Result Transfer |
|---|---|---|---|
| Sequential CPU | Single CPU thread | CPU | Not applicable |
| Naive CUDA | One thread per vector | CPU | Full scores in comparison path |
| Optimized CUDA V1 | One warp per vector | CPU | Full score array |
| Advanced CUDA V2 | Warp-level and vectorized processing | GPU | Compact Top-K results |

The native search engine is implemented in CUDA C++. Python provides integration through ctypes rather than replacing the CUDA implementation with an external vector-search service.

---

## 10. GPU-to-CPU Transfer Optimization

For N indexed vectors with FP32 similarity scores, the V1 result payload is:

$$
B_{V1}=4N
$$

The V2 implementation transfers K Int32 identifiers and K FP32 similarity scores:

$$
B_{V2}=8K
$$

Therefore, the result payload reduction factor is:

$$
R=\frac{4N}{8K}=\frac{N}{2K}
$$

For one million vectors and K=5:

| Parameter | Value |
|---|---:|
| Number of vectors | 1,000,000 |
| V1 result payload | 4,000,000 bytes |
| V2 result payload | 40 bytes |
| Result payload reduction | 100,000x |

![GPU Result Transfer Comparison](Screenshots/12_GPU_Result_Transfer_Comparison.png)

*Figure 1. Result payload comparison using a logarithmic scale. GPU-resident Top-K selection avoids transferring the complete similarity score array to the host.*

The reduction describes result payload bytes and does not include index construction, query upload or other runtime overhead.

---

## 11. Repository Organization

The project is organized into separate computational, application and evaluation components.

```text
GPU-Accelerated-Vector-Search-for-RAG/
|
|-- cuda/
|   |-- device_test.cu
|   |-- vector_search.cu
|   |-- vector_search_v2.cu
|   |-- search_engine.cu
|   `-- search_engine_v2.cu
|
|-- backend/
|   |-- main.py
|   |-- cuda_engine.py
|   `-- cuda_engine_v2.py
|
|-- frontend/
|   |-- package.json
|   |-- package-lock.json
|   `-- src/
|       |-- App.jsx
|       |-- App.css
|       `-- retrieval_evaluation.json
|
|-- tests/
|   |-- test_cuda_engine.py
|   |-- test_cuda_engine_v2.py
|   |-- evaluate_retrieval.py
|   `-- generate_comparison_graphs.py
|
|-- benchmarks/
|-- Screenshots/
|-- build.bat
|-- benchmark.bat
|-- requirements.txt
`-- README.md
```

The build directory is generated locally and contains compiled executable and shared-library artifacts.

---

## 12. Installation and Execution Procedure

### Experiment 1: Environment Setup

Open the x64 Native Tools Command Prompt for Visual Studio.

Clone the repository:

```cmd
git clone https://github.com/shreenidhi-dharwad12/GPU-Accelerated-Vector-Search-for-RAG.git
cd GPU-Accelerated-Vector-Search-for-RAG
```

Verify the NVIDIA GPU and CUDA compiler:

```cmd
nvidia-smi
nvcc --version
cl
```

Create and activate a Python virtual environment:

```cmd
python -m venv .venv
.venv\Scripts\activate
```

Install Python dependencies:

```cmd
python -m pip install -r requirements.txt
```

The first embedding-model initialization may require internet access to download the pretrained model.

### Experiment 2: Native CUDA Compilation

All CUDA targets can be compiled using the supplied build script:

```cmd
build.bat
```

Alternatively, compile the targets manually using the following commands.

Create the build directory if it does not exist:

```cmd
if not exist build mkdir build
```

Compile the GPU validation program:

```cmd
nvcc -O2 -arch=sm_89 cuda\device_test.cu -o build\device_test.exe
```

Compile the baseline vector search executable:

```cmd
nvcc -O3 -arch=sm_89 -Xcompiler "/O2" cuda\vector_search.cu -o build\vector_search.exe
```

Compile the advanced benchmark executable:

```cmd
nvcc -O3 -arch=sm_89 -Xcompiler "/O2" cuda\vector_search_v2.cu -o build\vector_search_v2.exe
```

Compile the original CUDA shared library:

```cmd
nvcc -O3 -arch=sm_89 -shared -Xcompiler "/O2" cuda\search_engine.cu -o build\search_engine.dll
```

Compile the advanced CUDA shared library:

```cmd
nvcc -O3 -arch=sm_89 -shared -Xcompiler "/O2" cuda\search_engine_v2.cu -o build\search_engine_v2.dll
```

The architecture flag sm_89 targets the experimental NVIDIA Ada GPU. Other CUDA-capable GPUs require an architecture target supported by the installed toolkit.

### Experiment 3: GPU Device Validation

Execute:

```cmd
build\device_test.exe
```

Expected output includes:

- NVIDIA GPU device information.
- Compute capability.
- Available device memory.
- Warp size and multiprocessor count.
- CUDA execution validation.

![NVIDIA GPU Device Validation](Screenshots/14_NVIDIA_GPU_Device_Validation.png)

*Figure 2. Successful native CUDA execution and device validation on the experimental NVIDIA GPU.*

### Experiment 4: Native Search Benchmark

Execute the following workloads:

```cmd
build\vector_search_v2.exe 1000
build\vector_search_v2.exe 10000
build\vector_search_v2.exe 100000
build\vector_search_v2.exe 1000000
```

Alternatively, execute all four benchmarks and save their terminal logs using:

```cmd
benchmark.bat
```

The benchmark evaluates scoring latency, retrieval latency, GPU Top-K selection, result transfer volume and numerical correctness.

![Native CUDA Execution](Screenshots/15_Native_CUDA_Execution.png)

*Figure 3. Native CUDA benchmark execution from the x64 development environment.*

### Experiment 5: Backend Execution

Activate the Python environment.

Optionally configure a Gemini API key to enable language-model answer generation:

```cmd
set GEMINI_API_KEY=YOUR_API_KEY
set GEMINI_MODEL=gemini-3.1-flash-lite
```

Do not commit or expose API keys.

Retrieval-only functionality remains available without a Gemini API key.

Start the FastAPI backend:

```cmd
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Backend API documentation:

```text
http://127.0.0.1:8000/docs
```

### Experiment 6: Frontend Execution

Open a separate command prompt from the project root.

Verify Node.js and npm:

```cmd
node --version
npm --version
```

Use a Node.js version compatible with the project's Vite dependency, such as Node.js 22.12 or newer.

Install the locked frontend dependencies and start the development server:

```cmd
cd frontend
npm ci
npm run dev
```

Open:

```text
http://localhost:5173
```

Both the frontend and backend processes must remain running during the live demonstration.

---

## 13. Application Interface

### 13.1 Research Overview

The Overview page summarizes the computational environment, recorded performance measurements and available experimental modules.

![Research Overview](Screenshots/01_Overview.png)

*Figure 4. Research dashboard providing an overview of the CUDA-accelerated retrieval system.*

### 13.2 RAG Playground

The RAG Playground allows users to upload a text-based PDF, generate semantic embeddings, perform native GPU retrieval and obtain document-grounded answers.

The interface includes:

- Dynamic PDF document ingestion.
- Page-aware passage extraction.
- Configurable Top-K retrieval.
- Document page citations.
- Retrieved supporting evidence.
- CPU and GPU retrieval comparisons.
- Query embedding and generation latency.
- Numerical and ranking validation.

![RAG Playground](Screenshots/02_RAG_working.png)

*Figure 5. Document-grounded question answering with native CUDA retrieval and performance analytics.*

When generation is enabled, selected document excerpts are transmitted to the configured Gemini API.

### 13.3 Benchmark Laboratory

The Benchmark Lab executes actual native CUDA workloads and displays experimental latency, throughput, ranking correctness and result transfer efficiency.

![Million Vector Benchmark](Screenshots/06_Benchmark_1M_Vectors.png)

*Figure 6. Experimental performance analysis using one million normalized vectors.*

### 13.4 Hardware Monitoring

The Hardware Monitor uses NVIDIA NVML and system statistics to display GPU utilization, temperature, power consumption, graphics clock, allocated VRAM, CPU utilization and system memory.

![Live Hardware Monitor](Screenshots/07_Live_Hardware_Monitor.png)

*Figure 7. Real-time system and GPU telemetry.*

Sampled hardware telemetry may not capture short CUDA kernel executions. Kernel latency is measured separately.

---

## 14. Experimental Methodology

### 14.1 Workload Configuration

| Parameter | Configuration |
|---|---|
| Dataset sizes | 1K, 10K, 100K and 1M vectors |
| Vector dimensions | 384 |
| Data type | FP32 |
| Similarity metric | Normalized dot product |
| Search strategy | Exact exhaustive search |
| Benchmark Top-K | 5 |
| Benchmark dataset | Synthetic normalized vectors |
| Random seed | 42 |
| GPU index | Warm and device-resident |
| CPU reference | Sequential CPU implementation |

Synthetic normalized vectors are used to isolate vector search performance from PDF extraction, semantic embedding generation and language-model inference.

Real document embeddings are evaluated separately in the RAG application and retrieval quality experiments.

### 14.2 Performance Metrics

Retrieval speedup is calculated as:

$$
S=\frac{T_{CPU}}{T_{GPU}}
$$

Vector scoring throughput is calculated as:

$$
Q=\frac{N}{T_{scoring}}
$$

where scoring time is expressed in seconds when throughput is reported in vectors per second.

Maximum absolute numerical error is calculated as:

$$
E_{max}=\max_i\left|s_i^{CPU}-s_i^{GPU}\right|
$$

---

## 15. Experimental Results and Performance Analysis

> **Experimental measurement note:** The tables and comparison graphs use a selected reference benchmark series recorded on the NVIDIA RTX 4500 Ada. Saved terminal logs and dashboard screenshots may represent separate executions. Timing variations are expected due to GPU clocks, caching and concurrent system activity.

### 15.1 Scoring Performance

| Vectors | CPU (ms) | Naive CUDA (ms) | Warp V1 (ms) | Vectorized V2 (ms) | V2 Speedup |
|---:|---:|---:|---:|---:|---:|
| 1,000 | 0.1158 | 0.0435 | 0.0044 | 0.0050 | 23.08x |
| 10,000 | 1.2602 | 0.0436 | 0.0089 | 0.0101 | 124.94x |
| 100,000 | 14.5634 | 1.2617 | 0.4150 | 0.3888 | 37.46x |
| 1,000,000 | 149.8782 | 12.1058 | 4.0589 | 4.0362 | 37.13x |

These values represent recorded benchmark runs on the experimental platform. Results can vary with hardware, clock frequencies, caching and concurrent system activity.

### 15.2 Complete Retrieval Performance

| Vectors | CPU Retrieval (ms) | Hybrid V1 (ms) | GPU V2 (ms) | V2 Retrieval Speedup |
|---:|---:|---:|---:|---:|
| 1,000 | 0.1140 | 0.0316 | 0.0285 | 4.00x |
| 10,000 | 1.1931 | 0.0517 | 0.0686 | 17.40x |
| 100,000 | 18.4239 | 0.7128 | 0.4410 | 41.78x |
| 1,000,000 | 154.5182 | 5.9930 | 4.1192 | 37.51x |

![CPU versus CUDA Retrieval Latency](Screenshots/10_CPU_vs_CUDA_Retrieval_Latency.png)

*Figure 8. Complete warm-index retrieval latency at one million vectors in the selected reference benchmark series.*

### 15.3 Scalability Analysis

![CUDA Scalability Comparison](Screenshots/11_CUDA_Scalability_Comparison.png)

*Figure 9. V2 retrieval speedup across four dataset sizes.*

Observations:

1. GPU acceleration becomes more beneficial as the vector workload increases in the selected benchmark series.
2. The highest retrieval speedup in the selected series was 41.78x at 100,000 vectors.
3. V2 achieved 37.51x retrieval speedup at one million vectors.
4. V2 was approximately 1.45x faster than V1 in the recorded million-vector retrieval experiment.
5. V2 does not outperform V1 at every workload size. Selection and transfer overhead can dominate smaller workloads.
6. Speedup is not strictly monotonic across dataset sizes.

### 15.4 Result Transfer Efficiency

| Dataset Size | V1 Payload | V2 Payload | Reduction |
|---:|---:|---:|---:|
| 1,000 | 4,000 bytes | 40 bytes | 100x |
| 10,000 | 40,000 bytes | 40 bytes | 1,000x |
| 100,000 | 400,000 bytes | 40 bytes | 10,000x |
| 1,000,000 | 4,000,000 bytes | 40 bytes | 100,000x |

The compact V2 result payload remains constant when K is fixed, even as the indexed dataset grows.

All reported retrieval timings exclude initial index construction and language-model generation.

---

## 16. Numerical Correctness and Reliability

GPU acceleration must preserve the correctness of the reference implementation.

The following checks are performed:

- Maximum absolute similarity-score error.
- CPU and GPU ranking agreement.
- V1 and V2 Top-K agreement.
- Native GPU selection validation.
- Returned candidate score comparison.

The experimental numerical error tolerance is:

$$
\epsilon=10^{-5}
$$

### 16.1 Representative Million-Vector Validation

| Validation Metric | Observed Result |
|---|---|
| Naive CUDA maximum error | 7.4506e-08 |
| Warp CUDA V1 maximum error | 2.4587e-07 |
| Advanced CUDA V2 maximum error | 2.4587e-07 |
| CPU-GPU Top-K match | Passed |
| GPU selection match | Passed |
| Native validation | Passed |

### 16.2 CUDA Integration Testing

Execute:

```cmd
python tests\test_cuda_engine_v2.py
```

The integration tests use four dataset sizes and four Top-K configurations.

| Dataset Size | K=1 | K=5 | K=10 | K=20 |
|---:|---|---|---|---|
| 1,000 | Passed | Passed | Passed | Passed |
| 10,000 | Passed | Passed | Passed | Passed |
| 100,000 | Passed | Passed | Passed | Passed |
| 1,000,000 | Passed | Passed | Passed | Passed |

**Total: 16/16 successful integration tests.**

The advanced CUDA integration tests compare returned candidate rankings and similarity scores against a NumPy reference implementation.

![CUDA Integration Test Results](Screenshots/19_CUDA_Integration_Test_Results_1M.png)

*Figure 10. Advanced native CUDA integration testing at the million-vector scale.*

---

## 17. Formal Retrieval Quality Evaluation

Numerical search correctness alone does not establish whether the retrieved documents are semantically relevant.

A separate reference-page retrieval benchmark was constructed using two real technical PDF documents.

### 17.1 Evaluation Dataset

| Document | Pages | Indexed Chunks |
|---|---:|---:|
| Cache Coherence and NUMA | 12 | 49 |
| Synchronization Mechanisms | 10 | 32 |
| Total | 22 | 81 |

The benchmark contains:

- 12 manually annotated questions.
- Two Top-K settings: 5 and 10.
- 24 retrieval test cases.
- Manually identified reference pages.
- Native CUDA V1 and V2 retrieval.

### 17.2 Evaluation Metrics

**Page Recall**

The proportion of annotated reference pages recovered from the first K retrieved chunks.

**Page Precision**

The proportion of distinct retrieved pages that belong to the annotated reference-page set.

**Mean Reciprocal Rank**

The mean reciprocal rank of the first retrieved chunk associated with an annotated reference page.

**Hit Rate**

The proportion of evaluated questions for which at least one annotated relevant page was retrieved.

**CPU-GPU Ranking Agreement**

The proportion of test cases for which the evaluated native GPU candidate rankings agree with the CPU reference.

### 17.3 Measured Retrieval Quality

| Metric | Top-5 | Top-10 |
|---|---:|---:|
| Page Recall | 84.72% | 95.83% |
| Page Precision | 36.11% | 24.65% |
| Mean Reciprocal Rank | 0.8542 | 0.8542 |
| Hit Rate | 100% | 100% |
| CPU-GPU ranking agreement | 100% | 100% |

![Formal Retrieval Quality Comparison](Screenshots/13_Retrieval_Quality_Comparison.png)

*Figure 11. Reference-page retrieval quality at two Top-K configurations.*

Increasing K improves the coverage of annotated reference pages, although precision decreases because additional pages are retrieved.

Every evaluated question retrieved at least one annotated reference page within its first five results.

These results describe a small curated reference-page benchmark. They do not represent independently established general-purpose retrieval accuracy or LLM answer accuracy.

### 17.4 Reproducing the Evaluation

> **Dataset availability:** The original evaluation PDFs must be supplied separately to reproduce the document retrieval experiment. Document filenames and SHA-256 checksums are recorded in `frontend/src/retrieval_evaluation.json`.

Execute:

```cmd
python tests\evaluate_retrieval.py
```

Select the two evaluation PDFs when prompted:

```text
Exp_4_Cache_Coherence_NUMA.pdf
Exp_5_Synchronization_Mechanisms.pdf
```

The evaluation directly reuses the application's PDF chunking, embedding generation and native CUDA retrieval implementation.

The generated report is stored in:

```text
frontend/src/retrieval_evaluation.json
```

The frontend Validation Lab reads this report and displays the measured evaluation results.

![Validation Laboratory](Screenshots/09_Validation_Lab.png)

*Figure 12. Combined numerical correctness, integration testing and formal retrieval quality evaluation.*

---

## 18. Application Programming Interface

| Method | Endpoint | Purpose |
|---|---|---|
| GET | / | Project and runtime information |
| GET | /api/health | Backend health status |
| GET | /api/document | Indexed document information |
| POST | /api/upload | Upload and index a PDF |
| POST | /api/query | Semantic retrieval and answer generation |
| GET | /api/history | Query history |
| POST | /api/benchmark | Native CUDA benchmark execution |
| GET | /api/system | Live hardware telemetry |

The API provides structured results for the frontend, including retrieved candidate IDs, similarity scores, page references, numerical validation and performance measurements.

---

## 19. Reproducibility

To compile the native CUDA components:

```cmd
build.bat
```

To reproduce the advanced native CUDA experiments:

```cmd
benchmark.bat
```

To execute the integration tests:

```cmd
python tests\test_cuda_engine_v2.py
```

To reproduce the formal retrieval evaluation using the original evaluation documents:

```cmd
python tests\evaluate_retrieval.py
```

To generate comparison graph images:

```cmd
python tests\generate_comparison_graphs.py
```

The graph-generation script uses recorded reference-series performance measurements and the generated retrieval evaluation report.

To verify the production frontend build:

```cmd
cd frontend
npm run build
```

Experimental reference measurements and visual evidence are maintained in the `benchmarks` and `Screenshots` directories.

---

## 20. Key Engineering Contributions

The project demonstrates the following parallel computing and GPU systems concepts:

- Native CUDA kernel development.
- GPU thread and warp-level parallelism.
- Coalesced global memory access.
- Shared-memory query caching.
- Warp shuffle reduction.
- Vectorized float4 memory operations.
- Persistent GPU-resident vector indexing.
- GPU-resident Top-K candidate selection.
- Reduced host-device result communication.
- Numerical correctness validation.
- Integration of native GPU computation with a web application.
- Empirical performance and retrieval quality evaluation.

The primary engineering contribution is the custom native CUDA retrieval engine and its experimentally evaluated optimization strategies, rather than the language-model integration itself.

---

## 21. Limitations

- The CPU baseline is sequential and is not an optimized multithreaded or SIMD-enabled production search library.
- Results were collected on a specific NVIDIA GPU and will vary across hardware platforms.
- Warm-index retrieval measurements exclude initial document embedding and index construction.
- GPU execution can be slower than sequential CPU retrieval for very small document indexes.
- Vectorized V2 does not outperform V1 in every workload.
- Synthetic performance benchmarks do not directly represent retrieval quality on real documents.
- The formal retrieval benchmark contains only two documents and twelve annotated questions.
- Reference-page relevance labels are not exhaustive passage-level relevance judgments.
- Some evaluation questions overlap earlier manual smoke tests.
- Correct GPU ranking does not guarantee the factual accuracy of every generated answer.
- PDF text extraction and tokenization can alter the formatting and capitalization of source code.
- Scanned PDFs require OCR, which is not implemented in the current system.
- Gemini generation depends on network availability, service availability and an API key.
- Native CUDA execution requires compatible NVIDIA hardware and software.
- Scientific comparison mode executes multiple retrieval strategies, so its total wall-clock latency exceeds the latency of an isolated retrieval path.
- The implementation is a research prototype rather than a multi-user production vector database.

---

## 22. Future Research Directions

Potential extensions include:

- Optimized multicore CPU and SIMD baselines.
- Comparison against established vector-search libraries.
- Batched query processing.
- CUDA stream-based execution and asynchronous transfers.
- Adaptive CPU/GPU execution policies.
- Mixed-precision vector representations.
- Approximate nearest-neighbor indexing.
- Larger document relevance benchmarks.
- Document reranking and hybrid lexical-semantic retrieval.
- OCR support for scanned document ingestion.
- Local language-model inference.
- Repeated benchmark trials with latency percentiles and statistical variability analysis.

---

## 23. Conclusion

This experiment demonstrates the integration of native CUDA parallel computation with a practical Retrieval-Augmented Generation application.

The sequential CPU, naive CUDA, warp-optimized CUDA and advanced GPU-resident retrieval strategies were implemented and experimentally compared.

At the million-vector scale, advanced CUDA V2 achieved a measured retrieval latency of 4.1192 ms compared with 154.5182 ms for the sequential CPU reference.

The selected reference benchmark series achieved a peak retrieval speedup of 41.78x at 100,000 vectors.

GPU-resident Top-K selection reduced the result payload from 4,000,000 bytes to 40 bytes for one million vectors with K=5, while preserving the evaluated reference rankings.

All 16 advanced CUDA integration tests passed. The separate document retrieval evaluation achieved 95.83% reference-page Recall@10 and 100% ranking agreement across its evaluated test cases.

The results highlight the importance of memory-access optimization, warp-level collaboration and reduced host-device communication in GPU-accelerated vector retrieval systems.

---

**GPU-Accelerated Vector Search for RAG**

Parallel and GPU Computing | Experimental Systems Project  
Native CUDA C++ | Semantic Retrieval | Performance Engineering