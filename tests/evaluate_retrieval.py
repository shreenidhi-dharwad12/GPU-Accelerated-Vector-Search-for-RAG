import os
import sys
import json
import hashlib
from pathlib import Path
from statistics import mean
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Evaluation does not require Gemini.
os.environ.pop("GEMINI_API_KEY", None)

from backend.main import (
    extract_chunks,
    encode,
    engine,
    engine_v2,
    gpu_name,
    EMBEDDING_MODEL
)

# Manually verified reference pages.
DATASET = [
    {
        "filename": "Exp_4_Cache_Coherence_NUMA.pdf",
        "pages": 12,
        "questions": [
            (
                "Why is cache coherence necessary in a multi-core processor?",
                [1]
            ),
            (
                "How does false sharing occur and how does padding prevent it?",
                [1, 10]
            ),
            (
                "What does the Owned state in MOESI mean and who supplies the data?",
                [2]
            ),
            (
                "How does NUMA first-touch memory allocation work?",
                [2]
            ),
            (
                "Give the compilation command for the NUMA memory sweep program.",
                [6, 8]
            ),
            (
                "For 1000 iterations in the adjacent layout, how many write-backs and cache-to-cache transfers does MOESI produce?",
                [8]
            )
        ]
    },
    {
        "filename": "Exp_5_Synchronization_Mechanisms.pdf",
        "pages": 10,
        "questions": [
            (
                "Why can counter++ cause lost updates in parallel programs?",
                [1]
            ),
            (
                "How does a barrier synchronize threads and introduce waiting overhead?",
                [2, 10]
            ),
            (
                "How do sem_wait and sem_post operate in a binary semaphore?",
                [2]
            ),
            (
                "Give the compilation command for the POSIX semaphore program.",
                [6, 9]
            ),
            (
                "For 8 threads, what are the sample execution times of critical sections and atomic operations?",
                [9]
            ),
            (
                "Which four synchronization strategies and thread counts are tested in the comparison benchmark?",
                [7, 8, 9]
            )
        ]
    }
]


def select_pdf(filename):
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)

        selected = filedialog.askopenfilename(
            title="Select " + filename,
            filetypes=[("PDF documents", "*.pdf")]
        )

        root.destroy()

        if selected:
            return Path(selected)

    except Exception:
        pass

    return Path(
        input("Enter full path of " + filename + ": ")
        .strip().strip('"')
    )


def calculate_metrics(retrieved, relevant):
    relevant = set(relevant)
    unique_pages = set(retrieved)
    matched = unique_pages & relevant

    recall = len(matched) / len(relevant)

    precision = (
        len(matched) / len(unique_pages)
        if unique_pages else 0.0
    )

    reciprocal_rank = next(
        (
            1.0 / rank
            for rank, page in enumerate(retrieved, 1)
            if page in relevant
        ),
        0.0
    )

    return {
        "recall": recall,
        "precision": precision,
        "mrr": reciprocal_rank,
        "hit": int(bool(matched))
    }


def main():
    records = []
    documents = []

    print("\n" + "=" * 60)
    print("FORMAL DOCUMENT RETRIEVAL EVALUATION")
    print("=" * 60)

    print("GPU:", gpu_name)
    print("Embedding model:", EMBEDDING_MODEL)

    for dataset in DATASET:
        filename = dataset["filename"]

        print("\nSelect PDF:", filename)

        path = select_pdf(filename)

        if not path.is_file():
            raise FileNotFoundError(path)

        if path.name != filename:
            raise ValueError(
                "Incorrect PDF selected. Expected: " + filename
            )

        content = path.read_bytes()

        chunks, pages = extract_chunks(content)

        if pages != dataset["pages"]:
            raise ValueError("Unexpected PDF page count")

        if len(chunks) < 10:
            raise ValueError("Insufficient document chunks")

        embeddings = encode(
            [chunk["text"] for chunk in chunks]
        )

        engine.build(embeddings)
        engine_v2.build(embeddings)

        documents.append({
            "filename": filename,
            "pages": pages,
            "vectors": len(chunks),
            "sha256": hashlib.sha256(content).hexdigest()
        })

        print("\nDocument:", filename)
        print("Pages:", pages)
        print("Vectors:", len(chunks))

        try:
            for question, relevant in dataset["questions"]:

                query = encode([question])[0]

                print("\nQuestion:", question)
                print("Reference pages:", relevant)

                for k in (5, 10):

                    v1 = engine.search(query, k=k)
                    v2 = engine_v2.search(query, k=k)

                    ids_v1 = [
                        int(item["id"])
                        for item in v1["results"]
                    ]

                    ids_v2 = [
                        int(item["id"])
                        for item in v2["results"]
                    ]

                    retrieved_pages = [
                        chunks[i]["page"]
                        for i in ids_v2
                    ]

                    metrics = calculate_metrics(
                        retrieved_pages,
                        relevant
                    )

                    ranking_match = (
                        ids_v1 == ids_v2
                        and bool(v1["metrics"]["topk_match"])
                    )

                    record = {
                        "document": filename,
                        "question": question,
                        "top_k": k,
                        "reference_pages": relevant,
                        "retrieved_pages": retrieved_pages,
                        "retrieved_ids": ids_v2,
                        "cpu_gpu_ranking_match": ranking_match,
                        **metrics
                    }

                    records.append(record)

                    print(
                        f"K={k} | "
                        f"Recall={metrics['recall']:.4f} | "
                        f"Precision={metrics['precision']:.4f} | "
                        f"RR={metrics['mrr']:.4f} | "
                        f"Ranking match={ranking_match}"
                    )

        finally:
            engine_v2.release()

    summary = {}

    print("\n" + "=" * 60)
    print("FINAL RETRIEVAL EVALUATION RESULTS")
    print("=" * 60)

    for k in (5, 10):

        rows = [
            row for row in records
            if row["top_k"] == k
        ]

        summary[str(k)] = {
            "questions": len(rows),
            "recall": mean(r["recall"] for r in rows),
            "precision": mean(r["precision"] for r in rows),
            "mrr": mean(r["mrr"] for r in rows),
            "hit_rate": mean(r["hit"] for r in rows),
            "ranking_agreement": mean(
                r["cpu_gpu_ranking_match"]
                for r in rows
            )
        }

        s = summary[str(k)]

        print(f"\nTOP-{k} RESULTS")
        print(f"Questions:              {s['questions']}")
        print(f"Page Recall@{k}:          {s['recall']:.2%}")
        print(f"Page Precision@{k}:       {s['precision']:.2%}")
        print(f"MRR@{k}:                  {s['mrr']:.4f}")
        print(f"Hit Rate@{k}:             {s['hit_rate']:.2%}")
        print(f"CPU-GPU agreement:      {s['ranking_agreement']:.2%}")

    report = {
        "evaluation_type": "Reference-page retrieval evaluation",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "gpu": gpu_name,
        "embedding_model": EMBEDDING_MODEL,
        "documents": documents,
        "total_questions": sum(
            len(d["questions"]) for d in DATASET
        ),
        "summary": summary,
        "details": records,
        "limitations": (
            "Small manually curated benchmark. "
            "Page-level relevance, not passage-level relevance. "
            "Some questions overlap earlier manual tests. "
            "Generative answer accuracy is not evaluated."
        )
    }

    output = ROOT / "frontend" / "src" / "retrieval_evaluation.json"

    output.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    print("\nEvaluation completed successfully.")
    print("Report saved:", output)


if __name__ == "__main__":
    main()