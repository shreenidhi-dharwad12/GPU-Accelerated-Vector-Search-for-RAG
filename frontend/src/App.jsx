import retrievalEvaluation from "./retrieval_evaluation.json";
import React, { useEffect, useRef, useState } from "react";
import axios from "axios";
import ReactMarkdown from "react-markdown";
import {
  Cpu, Activity, Sun, Moon, UploadCloud, Send,
  FileText, Zap, Database, Layers, ShieldCheck,
  ArrowUpRight, BarChart3, Network, Loader2,
  CheckCircle2, AlertCircle, Menu, X, Play,
  Thermometer, Gauge, HardDrive
} from "lucide-react";

import {
  ResponsiveContainer, BarChart, Bar, XAxis, YAxis,
  CartesianGrid, Tooltip, Cell, LineChart, Line, Legend
} from "recharts";

import "./App.css";

const api = axios.create({
  baseURL: "http://127.0.0.1:8000",
  timeout: 200000
});

const navigation = [
  { name: "Overview", icon: Layers },
  { name: "RAG Playground", icon: FileText },
  { name: "Benchmark Lab", icon: BarChart3 },
  { name: "Hardware Monitor", icon: Activity },
  { name: "Architecture", icon: Network },
  { name: "Validation Lab", icon: ShieldCheck }
];

const historical = {
  vectors: 1000000,
  cpu_ms: 133.1224,
  naive_gpu_ms: 12.1225,
  optimized_gpu_ms: 4.0502,
  advanced_gpu_ms: 4.0481,
  cpu_retrieval_ms: 133.7749,
  gpu_retrieval_ms: 5.9567,
  advanced_retrieval_ms: 4.1028,
  advanced_topk_ms: 0.034,
  advanced_kernel_speedup: 32.8854,
  advanced_retrieval_speedup: 32.6057,
  v2_vs_v1_speedup: 1.4518,
  advanced_throughput: 247030896.7667,
  baseline_transfer_bytes: 4000000,
  result_transfer_bytes: 40,
  transfer_reduction: 100000,
  advanced_validation: true,
  top_k: 5
};

function number(value, digits = 4) {
  if (value == null || !Number.isFinite(Number(value))) {
    return "N/A";
  }
  return Number(value).toFixed(digits);
}

function ms(value) {
  return value == null ? "N/A" : number(value) + " ms";
}

function ratio(value) {
  return value == null ? "N/A" : number(value, 2) + "x";
}

function bytes(value) {
  return value == null
    ? "N/A"
    : Number(value).toLocaleString() + " bytes";
}

function verdict(value) {
  return value == null
    ? "Not measured"
    : value ? "PASSED" : "FAILED";
}

function scientific(value) {
  return value == null
    ? "N/A"
    : Number(value).toExponential(3);
}

function errorMessage(error) {
  const detail = error.response?.data?.detail;
  return typeof detail === "string"
    ? detail
    : error.message;
}

function Metric({ label, value, detail, icon: Icon }) {
  return (
    <div className="metric">
      <div className="metric-label">
        {label}
        {Icon && <Icon size={17} />}
      </div>
      <div className="metric-value">{value}</div>
      {detail && (
        <div className="muted small">{detail}</div>
      )}
    </div>
  );
}

function Heading({ eyebrow, title, description }) {
  return (
    <div className="section-heading">
      <div className="eyebrow">{eyebrow}</div>
      <h1>{title}</h1>
      <p>{description}</p>
    </div>
  );
}

function InfoRows({ rows }) {
  return (
    <>
      {rows.map(([label, value]) => (
        <div className="info-row" key={label}>
          <span>{label}</span>
          <strong>{value}</strong>
        </div>
      ))}
    </>
  );
}

function PerformanceChart({ metrics, retrieval = false }) {
  if (!metrics) {
    return (
      <div className="empty">
        Run a query or benchmark to view measured performance.
      </div>
    );
  }

  const data = retrieval ? [
    {
      name: "CPU",
      value: metrics.cpu_retrieval_ms,
      color: "#B49B83"
    },
    {
      name: "Hybrid V1",
      value: metrics.gpu_retrieval_ms,
      color: "#8296A8"
    },
    {
      name: "GPU V2",
      value: metrics.advanced_retrieval_ms,
      color: "#77955E"
    }
  ] : [
    {
      name: "CPU",
      value: metrics.cpu_ms,
      color: "#B49B83"
    },
    {
      name: "Naive CUDA",
      value: metrics.naive_gpu_ms,
      color: "#A0A79A"
    },
    {
      name: "Warp V1",
      value: metrics.optimized_gpu_ms,
      color: "#8296A8"
    },
    {
      name: "Vectorized V2",
      value: metrics.advanced_gpu_ms,
      color: "#77955E"
    }
  ];

  const validData = data.filter(
    item => item.value != null
  );

  if (!validData.length) {
    return (
      <div className="empty">
        Timing data unavailable.
      </div>
    );
  }

  return (
    <div className="chart">
      <ResponsiveContainer width="100%" height={270}>
        <BarChart
          data={validData}
          layout="vertical"
          margin={{ left: 5, right: 25 }}
        >
          <CartesianGrid
            stroke="var(--border)"
            strokeDasharray="3 3"
            horizontal={false}
          />
          <XAxis
            type="number"
            unit=" ms"
            tick={{ fill: "var(--muted)", fontSize: 11 }}
          />
          <YAxis
            type="category"
            dataKey="name"
            width={110}
            tick={{ fill: "var(--text)", fontSize: 11 }}
          />
          <Tooltip
            contentStyle={{
              background: "var(--surface)",
              border: "1px solid var(--border)",
              borderRadius: 8
            }}
            formatter={value => [
              ms(value),
              retrieval ? "Retrieval latency" : "Scoring latency"
            ]}
          />
          <Bar
            dataKey="value"
            radius={[0, 6, 6, 0]}
            barSize={24}
          >
            {validData.map(item => (
              <Cell key={item.name} fill={item.color} />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

function AdvancedMetrics({ metrics, query = false }) {
  if (!metrics || metrics.advanced_retrieval_ms == null) {
    return (
      <section className="panel">
        <h2>Advanced CUDA V2</h2>
        <div className="empty">
          Run a workload to view advanced retrieval metrics.
        </div>
      </section>
    );
  }

  return (
    <section className="panel">
      <h2>Advanced CUDA V2</h2>

      <div
        className="metrics-grid"
        style={{
          gridTemplateColumns: "repeat(2, minmax(0, 1fr))"
        }}
      >
        <Metric
          label="V2 retrieval speedup"
          value={ratio(metrics.advanced_retrieval_speedup)}
          detail="Against sequential CPU retrieval"
          icon={Zap}
        />

        <Metric
          label="V2 retrieval latency"
          value={ms(metrics.advanced_retrieval_ms)}
          detail="Warm-index retrieval"
          icon={Activity}
        />

        <Metric
          label="Result payload reduction"
          value={ratio(metrics.transfer_reduction)}
          detail="Full score array vs compact results"
          icon={Database}
        />

        <Metric
          label="V2 vs V1 retrieval"
          value={ratio(metrics.v2_vs_v1_speedup)}
          detail="Above 1x means V2 is faster"
          icon={Gauge}
        />
      </div>

      <h3>Complete retrieval latency</h3>
      <PerformanceChart metrics={metrics} retrieval />

      <InfoRows rows={[
        ["CPU retrieval", ms(metrics.cpu_retrieval_ms)],
        ["Hybrid CUDA V1", ms(metrics.gpu_retrieval_ms)],
        ["GPU-resident V2", ms(metrics.advanced_retrieval_ms)],
        ["V2 vectorized scoring", ms(metrics.advanced_gpu_ms)],
        ["GPU Top-K selection", ms(metrics.advanced_topk_ms)],
        ["V2 scoring speedup", ratio(metrics.advanced_kernel_speedup)],
        [
          "V2 throughput",
          metrics.advanced_throughput == null
            ? "N/A"
            : number(metrics.advanced_throughput / 1e6, 2)
              + "M vectors/s"
        ],
        ["Top-K", metrics.top_k ?? "N/A"],
        ["V1 result payload", bytes(metrics.baseline_transfer_bytes)],
        ["V2 result payload", bytes(metrics.result_transfer_bytes)],
        ["Advanced validation", verdict(metrics.advanced_validation)]
      ]}/>

      {query && (
        <InfoRows rows={[
          ["V2 query upload", ms(metrics.advanced_upload_ms)],
          ["V2 result download", ms(metrics.advanced_download_ms)],
          ["V1/V2 ranking match", verdict(metrics.advanced_topk_match)],
          ["Returned-score difference", scientific(metrics.advanced_score_error)],
          ["Selected result strategy", metrics.selected_strategy || "Not reported"]
        ]}/>
      )}

      <p className="small muted" style={{ marginTop: 15 }}>
        {query
          ? "Both engines execute in scientific comparison mode. V1 retrieval is calculated from measured stages, while V2 uses native wall time."
          : "Warm-index retrieval excludes initial index creation and language model generation."}
        {" "}Payload reduction measures bytes, not latency speedup.
      </p>
    </section>
  );
}

function App() {

  const [page, setPage] = useState("Overview");

  const [theme, setTheme] = useState(
    localStorage.getItem("gpu-rag-theme") || "light"
  );

  const [menu, setMenu] = useState(false);
  const [online, setOnline] = useState(false);
  const [system, setSystem] = useState(null);
  const [telemetry, setTelemetry] = useState([]);

  const [documentInfo, setDocumentInfo] = useState(null);
  const [uploadInfo, setUploadInfo] = useState(null);

  const [question, setQuestion] = useState("");
  const [topK, setTopK] = useState(5);

  const [messages, setMessages] = useState([]);
  const [queryResult, setQueryResult] = useState(null);

  const [uploading, setUploading] = useState(false);
  const [asking, setAsking] = useState(false);

  const [vectors, setVectors] = useState(1000000);
  const [benchmark, setBenchmark] = useState(null);
  const [benchmarkHistory, setBenchmarkHistory] = useState([]);

  const [running, setRunning] = useState(false);
  const [error, setError] = useState("");

  const fileRef = useRef(null);

  const gpu = system?.gpu;
  const metrics = queryResult?.metrics;
  const busy = uploading || asking || running;

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    localStorage.setItem("gpu-rag-theme", theme);
  }, [theme]);

  useEffect(() => {
    let active = true;
    let polling = false;

    async function poll() {
      if (polling) return;

      polling = true;

      try {
        const response = await api.get(
          "/api/system",
          { timeout: 4000 }
        );

        if (!active) return;

        const data = response.data;

        setOnline(true);
        setSystem(data);

        setTelemetry(previous => [
          ...previous.slice(-39),
          {
            time: new Date().toLocaleTimeString(),
            CPU: data.cpu?.utilization,
            GPU: data.gpu?.utilization,
            RAM: data.ram?.utilization,
            VRAM: data.gpu?.memory_utilization
          }
        ]);

      } catch {
        if (active) setOnline(false);
      } finally {
        polling = false;
      }
    }

    poll();

    const timer = setInterval(poll, 1500);

    api.get("/api/document")
      .then(response => {
        if (active) setDocumentInfo(response.data);
      })
      .catch(() => {});

    api.get("/api/history")
      .then(response => {
        if (!active) return;

        setMessages(response.data);
        setQueryResult(response.data.at(-1) || null);
      })
      .catch(() => {});

    return () => {
      active = false;
      clearInterval(timer);
    };
  }, []);

  function navigate(name) {
    setPage(name);
    setMenu(false);
    setError("");
  }

  async function upload(file) {
    if (!file || busy) return;

    setUploading(true);
    setError("");

    const form = new FormData();

    form.append("file", file);

    try {
      const response = await api.post("/api/upload", form);

      setUploadInfo(response.data);
      setDocumentInfo(response.data);
      setMessages([]);
      setQueryResult(null);

    } catch (err) {
      setError(errorMessage(err));

      api.get("/api/document")
        .then(response => {
          setDocumentInfo(response.data);

          if (!response.data.filename) {
            setUploadInfo(null);
            setMessages([]);
            setQueryResult(null);
          }
        })
        .catch(() => {});

    } finally {
      setUploading(false);

      if (fileRef.current) {
        fileRef.current.value = "";
      }
    }
  }

  async function ask(event) {
    event.preventDefault();

    const text = question.trim();

    if (!text || busy || !documentInfo?.filename) {
      return;
    }

    setAsking(true);
    setError("");

    try {
      const response = await api.post("/api/query", {
        question: text,
        top_k: Number(topK)
      });

      setQueryResult(response.data);

      setMessages(previous => [
        ...previous,
        response.data
      ]);

      setQuestion("");

    } catch (err) {
      setError(errorMessage(err));

    } finally {
      setAsking(false);
    }
  }

  async function runBenchmark() {
    if (busy) return;

    setRunning(true);
    setError("");

    try {
      const response = await api.post("/api/benchmark", {
        vectors: Number(vectors)
      });

      setBenchmark(response.data);

      setBenchmarkHistory(previous => [
        ...previous,
        response.data
      ]);

    } catch (err) {
      setError(errorMessage(err));

    } finally {
      setRunning(false);
    }
  }

  const scalingData = Array.from(
    new Map(
      benchmarkHistory.map(b => [b.vectors, b])
    ).values()
  )
    .sort((a, b) => a.vectors - b.vectors)
    .map(b => ({
      vectors: b.vectors.toLocaleString(),
      speedup: b.advanced_retrieval_speedup
    }));

  return (
    <div className="app">

      {menu && (
        <div
          className="overlay"
          onClick={() => setMenu(false)}
        />
      )}

      <aside className={`sidebar ${menu ? "open" : ""}`}>

        <div className="brand">
          <div className="brand-icon">
            <Cpu size={24} />
          </div>

          <div>
            <strong>VECTOR / RAG</strong>
            <span>GPU COMPUTING LAB</span>
          </div>
        </div>

        <div className="nav-label">WORKSPACE</div>

        <nav>
          {navigation.map(({ name, icon: Icon }) => (
            <button
              key={name}
              className={`nav-item ${page === name ? "active" : ""}`}
              onClick={() => navigate(name)}
            >
              <Icon size={18} />
              {name}
            </button>
          ))}
        </nav>

        <div className="sidebar-bottom">
          <div className="device-card">
            <span className="eyebrow">COMPUTE DEVICE</span>
            <Cpu size={27} />

            <strong>
              {gpu?.name || "GPU telemetry unavailable"}
            </strong>

            <span className="muted small">
              Native CUDA C++ V2
            </span>
          </div>

          <div className="sidebar-footer">
            Parallel &amp; GPU Computing
            <br />
            Research Prototype - v2.0
          </div>
        </div>
      </aside>

      <main className="main">

        <header className="topbar">

          <div className="topbar-left">
            <button
              className="icon-button mobile-menu"
              onClick={() => setMenu(!menu)}
              aria-label="Toggle menu"
            >
              {menu ? <X /> : <Menu />}
            </button>

            <span className="muted">Research workspace</span>
            <span className="slash">/</span>
            <strong>{page}</strong>
          </div>

          <div className="topbar-right">
            <span className="status">
              <i className={online ? "online" : "offline"} />
              {online ? "Engine online" : "Backend offline"}
            </span>

            <button
              className="icon-button"
              aria-label="Toggle colour theme"
              onClick={() => setTheme(
                theme === "light" ? "dark" : "light"
              )}
            >
              {theme === "light"
                ? <Moon size={19} />
                : <Sun size={19} />
              }
            </button>
          </div>

        </header>

        <div className="content">

          {error && (
            <div className="error">
              <AlertCircle size={19} />

              {error}

              <button
                className="icon-button"
                aria-label="Dismiss error"
                onClick={() => setError("")}
              >
                <X size={16} />
              </button>
            </div>
          )}

          {page === "Overview" && (
            <>

              <section className="hero">

                <div className="eyebrow">
                  PARALLEL COMPUTING / RESEARCH PROJECT
                </div>

                <h1>
                  GPU-ACCELERATED
                  <br />
                  VECTOR SEARCH
                  <br />
                  <em>FOR RAG.</em>
                </h1>

                <p>
                  Precision in retrieval. Power in parallelism.
                  A native CUDA search engine for intelligent
                  document retrieval and measurable performance.
                </p>

                <div className="actions">

                  <button
                    className="primary"
                    onClick={() => navigate("RAG Playground")}
                  >
                    Explore RAG <ArrowUpRight size={17} />
                  </button>

                  <button
                    className="secondary"
                    onClick={() => navigate("Benchmark Lab")}
                  >
                    Run benchmark <Play size={15} />
                  </button>

                </div>

                <div className="hero-art" aria-hidden="true">
                  {Array.from({ length: 100 }, (_, i) => (
                    <span
                      key={i}
                      style={{ opacity: 0.2 + (i % 7) / 10 }}
                    />
                  ))}
                </div>

              </section>

              <div className="section-label">
                <h2>Measured performance</h2>
                <span className="muted small">
                  Historical 1M-vector V2 benchmark
                </span>
              </div>

              <div className="metrics-grid">

                <Metric
                  label="Retrieval speedup"
                  value="32.61x"
                  detail="Against sequential CPU"
                  icon={Zap}
                />

                <Metric
                  label="GPU retrieval latency"
                  value="4.1028 ms"
                  detail="One million vectors, K=5"
                  icon={Activity}
                />

                <Metric
                  label="Result payload reduction"
                  value="100,000x"
                  detail="4 MB to 40 bytes"
                  icon={Database}
                />

                <Metric
                  label="Advanced correctness tests"
                  value="16/16"
                  detail="Previously passed DLL tests"
                  icon={ShieldCheck}
                />

              </div>

              <div className="two-column">

                <section className="panel">
                  <div className="eyebrow">
                    HISTORICAL SCORING BENCHMARK
                  </div>

                  <h2>CPU versus CUDA</h2>

                  <PerformanceChart metrics={historical} />

                  <p className="small muted">
                    Previously measured on RTX 4500 Ada.
                    Run Benchmark Lab for fresh results.
                  </p>
                </section>

                <section className="panel">
                  <div className="eyebrow">LIVE DEVICE STATUS</div>

                  <h2>Compute environment</h2>

                  <InfoRows rows={[
                    ["GPU", gpu?.name || "N/A"],
                    ["GPU utilization", number(gpu?.utilization, 0) + "%"],
                    ["VRAM used", number(gpu?.vram_used_gb, 2) + " GiB"],
                    ["VRAM capacity", number(gpu?.vram_total_gb, 2) + " GiB"],
                    ["Temperature", number(gpu?.temperature, 0) + " C"],
                    ["Embeddings", "384 dimensions"],
                    ["Generation", "Gemini Flash-Lite"]
                  ]}/>

                  <button
                    className="secondary full"
                    onClick={() => navigate("Hardware Monitor")}
                  >
                    View live telemetry <ArrowUpRight size={16} />
                  </button>
                </section>

              </div>

              <div
                className="eyebrow"
                style={{ marginBottom: 12 }}
              >
                HISTORICAL V2 RETRIEVAL BENCHMARK
              </div>

              <AdvancedMetrics metrics={historical} />

              <p className="small muted">
                Historical figures are recorded measurements,
                not live telemetry.
              </p>

            </>
          )}

          {page === "RAG Playground" && (
            <>

              <Heading
                eyebrow="01 / INTELLIGENT RETRIEVAL"
                title="RAG Playground."
                description="Upload a document, ask questions and compare native CPU and CUDA retrieval."
              />

              <div className="rag-grid">

                <div>

                  <section className="panel">
                    <h2>Document workspace</h2>

                    <input
                      ref={fileRef}
                      type="file"
                      accept=".pdf,application/pdf"
                      hidden
                      onChange={e => upload(e.target.files[0])}
                    />

                    <button
                      className="upload-zone"
                      disabled={busy}
                      onClick={() => fileRef.current?.click()}
                    >
                      {uploading
                        ? <Loader2 className="spin" size={32} />
                        : <UploadCloud size={32} />
                      }

                      <strong>
                        {uploading
                          ? "Extracting and indexing..."
                          : "Upload a PDF document"}
                      </strong>

                      <span>
                        Text-based PDF - Maximum 50 MB
                      </span>

                    </button>

                    <p className="small muted">
                      Retrieved excerpts are sent to Gemini
                      when AI generation is enabled.
                    </p>

                    {documentInfo?.filename && (
                      <div className="document-card">
                        <FileText size={24} />

                        <div>
                          <strong>{documentInfo.filename}</strong>

                          <p className="small muted">
                            {documentInfo.pages} pages
                            {" - "}
                            {documentInfo.chunks} vectors
                          </p>
                        </div>

                        <CheckCircle2 size={20} />
                      </div>
                    )}

                    {uploadInfo && (
                      <InfoRows rows={[
                        ["Indexing time", ms(uploadInfo.total_indexing_ms)],
                        ["Embedding generation", ms(uploadInfo.embedding_ms)],
                        ["V1 index creation", ms(uploadInfo.v1_index_ms)],
                        ["V2 index creation", ms(uploadInfo.v2_index_ms)],
                        [
                          "Raw embedding memory",
                          number(uploadInfo.embedding_memory_mb, 2) + " MB"
                        ]
                      ]}/>
                    )}

                  </section>

                  <section className="panel conversation">

                    <div className="section-label">
                      <h2>Document intelligence</h2>
                      <span className="tag">Grounded RAG</span>
                    </div>

                    {!messages.length && !asking && (
                      <div className="empty">
                        <FileText size={30} />
                        Upload a PDF and ask your first question.
                      </div>
                    )}

                    {messages.map((message, index) => (
                      <div className="message-pair" key={index}>

                        <div className="user-message">
                          {message.question}
                        </div>

                        <div className="answer">

                          <div className="eyebrow">
                            {message.answer_mode}
                          </div>

                          <ReactMarkdown>
                            {message.answer}
                          </ReactMarkdown>

                          <details>
                            <summary>
                              Retrieved evidence - {message.sources?.length || 0} passages
                            </summary>

                            {message.sources?.map((source, i) => (
                              <div className="source" key={i}>

                                <strong>Page {source.page}</strong>

                                <span className="small muted">
                                  Cosine similarity: {number(source.score)}
                                </span>

                                <p>{source.text}</p>

                              </div>
                            ))}
                          </details>

                          <details>
                            <summary>Query performance</summary>

                            <InfoRows rows={[
                              [
                                "CPU scoring",
                                ms(message.metrics?.cpu_ms)
                              ],
                              [
                                "CUDA V1 scoring",
                                ms(message.metrics?.optimized_gpu_ms)
                              ],
                              [
                                "CUDA V2 scoring",
                                ms(message.metrics?.advanced_gpu_ms)
                              ],
                              [
                                "V2 retrieval",
                                ms(message.metrics?.advanced_retrieval_ms)
                              ],
                              [
                                "Answer generation",
                                ms(message.metrics?.generation_ms)
                              ],
                              [
                                "Total query time",
                                ms(message.metrics?.total_query_ms)
                              ]
                            ]}/>

                          </details>

                        </div>
                      </div>
                    ))}

                    {asking && (
                      <div className="loading">
                        <Loader2 className="spin" size={20} />
                        Retrieving evidence and generating answer...
                      </div>
                    )}

                    <form
                      onSubmit={ask}
                      className="question-form"
                    >

                      <textarea
                        value={question}
                        onChange={e => setQuestion(e.target.value)}
                        placeholder="Ask anything about your document..."
                        maxLength={2000}
                        rows={3}
                      />

                      <div className="form-bottom">

                        <label>
                          Top-K

                          <select
                            value={topK}
                            onChange={e => setTopK(e.target.value)}
                          >
                            {[1, 3, 5, 10, 15, 20].map(k => (
                              <option key={k} value={k}>{k}</option>
                            ))}
                          </select>
                        </label>

                        <button
                          type="submit"
                          className="primary"
                          disabled={
                            !documentInfo?.filename ||
                            !question.trim() ||
                            busy
                          }
                        >
                          {asking
                            ? <Loader2 className="spin" size={17} />
                            : <Send size={17} />
                          }

                          Ask document
                        </button>

                      </div>

                    </form>

                  </section>

                </div>

                <div>

                  <section className="panel">
                    <div className="eyebrow">LIVE QUERY ANALYTICS</div>

                    <h2>Scoring performance</h2>

                    <Metric
                      label="V2 scoring speedup"
                      value={ratio(metrics?.advanced_kernel_speedup)}
                      detail="Sequential CPU vs vectorized CUDA"
                      icon={Zap}
                    />

                    <PerformanceChart metrics={metrics} />

                    <InfoRows rows={[
                      ["CPU scoring", ms(metrics?.cpu_ms)],
                      ["Naive CUDA", ms(metrics?.naive_gpu_ms)],
                      ["Warp CUDA V1", ms(metrics?.optimized_gpu_ms)],
                      ["Vectorized CUDA V2", ms(metrics?.advanced_gpu_ms)]
                    ]}/>

                  </section>

                  <AdvancedMetrics metrics={metrics} query />

                  <section className="panel">

                    <h2>Query pipeline</h2>

                    <InfoRows rows={[
                      ["Query embedding", ms(metrics?.embedding_ms)],
                      ["Comparison wall time", ms(metrics?.comparison_wall_ms)],
                      ["LLM generation", ms(metrics?.generation_ms)],
                      ["Total query time", ms(metrics?.total_query_ms)]
                    ]}/>

                    <p className="small muted">
                      Small documents may be faster on CPU.
                      Retrieval speedup excludes embedding
                      and language model generation.
                    </p>

                  </section>

                </div>

              </div>

            </>
          )}

          {page === "Benchmark Lab" && (
            <>

              <Heading
                eyebrow="02 / PERFORMANCE ENGINEERING"
                title="Benchmark Lab."
                description="Execute actual CUDA workloads and evaluate scoring, retrieval and transfer efficiency."
              />

              <section className="panel">

                <h2>Configure workload</h2>

                <div className="benchmark-controls">

                  <label>
                    Dataset size

                    <select
                      value={vectors}
                      disabled={running}
                      onChange={e => setVectors(e.target.value)}
                    >
                      <option value={1000}>1,000 vectors</option>
                      <option value={10000}>10,000 vectors</option>
                      <option value={100000}>100,000 vectors</option>
                      <option value={1000000}>1,000,000 vectors</option>
                    </select>
                  </label>

                  <label>
                    Dimensions
                    <input value="384" readOnly />
                  </label>

                  <label>
                    Top-K
                    <input value="5" readOnly />
                  </label>

                  <button
                    className="primary"
                    disabled={busy}
                    onClick={runBenchmark}
                  >
                    {running
                      ? <Loader2 className="spin" size={18} />
                      : <Play size={18} />
                    }

                    {running
                      ? "Benchmark running..."
                      : "Execute benchmark"}
                  </button>

                </div>

                <p className="small muted">
                  Synthetic normalized vectors - Native CUDA executable -
                  {" "}
                  {number(Number(vectors) * 384 * 4 / 1e6, 2)} MB dataset
                </p>

              </section>

              <div className="metrics-grid">

                <Metric
                  label="CPU scoring"
                  value={ms(benchmark?.cpu_ms)}
                  icon={Cpu}
                />

                <Metric
                  label="Vectorized CUDA V2"
                  value={ms(benchmark?.advanced_gpu_ms)}
                  icon={Zap}
                />

                <Metric
                  label="V2 scoring speedup"
                  value={ratio(benchmark?.advanced_kernel_speedup)}
                  icon={Activity}
                />

                <Metric
                  label="V2 throughput"
                  value={
                    benchmark?.advanced_throughput == null
                      ? "N/A"
                      : number(benchmark.advanced_throughput / 1e6, 2)
                        + "M/s"
                  }
                  icon={Gauge}
                />

              </div>

              <section className="panel">

                <h2>Scoring latency comparison</h2>

                <PerformanceChart metrics={benchmark} />

                {benchmark && (
                  <InfoRows rows={[
                    ["Workload", benchmark.vectors.toLocaleString() + " vectors"],
                    ["Native validation", verdict(benchmark.validation)],
                    ["Benchmark wall time", ms(benchmark.benchmark_wall_ms)]
                  ]}/>
                )}

              </section>

              <AdvancedMetrics metrics={benchmark} />

              {benchmarkHistory.length > 0 && (

                <section className="panel">

                  <h2>Scalability analysis</h2>

                  <p className="small muted">
                    V2 retrieval speedup from actual benchmark runs
                    in this browser session.
                  </p>

                  <div className="chart">
                    <ResponsiveContainer width="100%" height={280}>

                      <LineChart data={scalingData}>

                        <CartesianGrid
                          stroke="var(--border)"
                          strokeDasharray="3 3"
                        />

                        <XAxis
                          dataKey="vectors"
                          tick={{
                            fill: "var(--muted)",
                            fontSize: 11
                          }}
                        />

                        <YAxis
                          unit="x"
                          tick={{ fill: "var(--muted)" }}
                        />

                        <Tooltip
                          contentStyle={{
                            background: "var(--surface)",
                            borderColor: "var(--border)"
                          }}
                          formatter={value => [
                            ratio(value),
                            "V2 retrieval speedup"
                          ]}
                        />

                        <Line
                          type="linear"
                          dataKey="speedup"
                          stroke="#77955E"
                          strokeWidth={3}
                          dot={{ r: 5 }}
                          isAnimationActive={false}
                        />

                      </LineChart>

                    </ResponsiveContainer>
                  </div>

                  <h2>Benchmark session history</h2>

                  <div className="table-scroll">

                    <table>

                      <thead>
                        <tr>
                          <th>Vectors</th>
                          <th>CPU scoring (ms)</th>
                          <th>Naive CUDA (ms)</th>
                          <th>Warp V1 (ms)</th>
                          <th>Vectorized V2 (ms)</th>
                          <th>CPU retrieval (ms)</th>
                          <th>V1 retrieval (ms)</th>
                          <th>V2 retrieval (ms)</th>
                          <th>V2 speedup</th>
                          <th>Validation</th>
                        </tr>
                      </thead>

                      <tbody>
                        {benchmarkHistory.map((b, i) => (
                          <tr key={i}>
                            <td>{b.vectors.toLocaleString()}</td>
                            <td>{number(b.cpu_ms)}</td>
                            <td>{number(b.naive_gpu_ms)}</td>
                            <td>{number(b.optimized_gpu_ms)}</td>
                            <td>{number(b.advanced_gpu_ms)}</td>
                            <td>{number(b.cpu_retrieval_ms)}</td>
                            <td>{number(b.gpu_retrieval_ms)}</td>
                            <td>{number(b.advanced_retrieval_ms)}</td>
                            <td>{ratio(b.advanced_retrieval_speedup)}</td>
                            <td>{verdict(b.advanced_validation)}</td>
                          </tr>
                        ))}
                      </tbody>

                    </table>

                  </div>

                </section>
              )}

              {benchmark && (
                <section className="panel">
                  <h2>Native execution log</h2>
                  <pre>{benchmark.raw_output}</pre>
                </section>
              )}

            </>
          )}

          {page === "Hardware Monitor" && (
            <>

              <Heading
                eyebrow="03 / SYSTEM TELEMETRY"
                title="Hardware Monitor."
                description="Live NVIDIA NVML and CPU statistics sampled every 1.5 seconds."
              />

              <section className="panel device-banner">

                <Cpu size={45} />

                <div>
                  <div className="eyebrow">NVIDIA COMPUTE DEVICE</div>
                  <h2>{gpu?.name || "GPU unavailable"}</h2>

                  <span className="muted">
                    Native CUDA execution environment
                  </span>
                </div>

              </section>

              <div className="metrics-grid">

                <Metric
                  label="GPU utilization"
                  value={number(gpu?.utilization, 0) + "%"}
                  icon={Activity}
                />

                <Metric
                  label="GPU temperature"
                  value={number(gpu?.temperature, 0) + " C"}
                  icon={Thermometer}
                />

                <Metric
                  label="GPU power"
                  value={number(gpu?.power_watts, 1) + " W"}
                  icon={Zap}
                />

                <Metric
                  label="Graphics clock"
                  value={number(gpu?.clock_mhz, 0) + " MHz"}
                  icon={Gauge}
                />

                <Metric
                  label="VRAM used"
                  value={number(gpu?.vram_used_gb, 2) + " GiB"}
                  detail={"Total: " + number(gpu?.vram_total_gb, 2) + " GiB"}
                  icon={Database}
                />

                <Metric
                  label="CPU utilization"
                  value={number(system?.cpu?.utilization, 0) + "%"}
                  icon={Cpu}
                />

                <Metric
                  label="System RAM"
                  value={number(system?.ram?.used_gb, 2) + " GiB"}
                  detail={"Total: " + number(system?.ram?.total_gb, 2) + " GiB"}
                  icon={HardDrive}
                />

                <Metric
                  label="CPU logical cores"
                  value={system?.cpu?.logical_cores ?? "N/A"}
                  icon={Layers}
                />

              </div>

              <section className="panel">

                <h2>Live resource utilization</h2>

                <div className="chart">

                  <ResponsiveContainer width="100%" height={330}>

                    <LineChart data={telemetry}>

                      <CartesianGrid
                        stroke="var(--border)"
                        strokeDasharray="3 3"
                      />

                      <XAxis
                        dataKey="time"
                        tick={{
                          fill: "var(--muted)",
                          fontSize: 10
                        }}
                      />

                      <YAxis
                        domain={[0, 100]}
                        unit="%"
                        tick={{ fill: "var(--muted)" }}
                      />

                      <Tooltip
                        contentStyle={{
                          background: "var(--surface)",
                          borderColor: "var(--border)"
                        }}
                      />

                      <Legend />

                      <Line
                        dataKey="GPU"
                        stroke="#77955E"
                        strokeWidth={2}
                        dot={false}
                        isAnimationActive={false}
                      />

                      <Line
                        dataKey="CPU"
                        stroke="#B49B83"
                        strokeWidth={2}
                        dot={false}
                        isAnimationActive={false}
                      />

                      <Line
                        dataKey="VRAM"
                        stroke="#8296A8"
                        dot={false}
                        isAnimationActive={false}
                      />

                      <Line
                        dataKey="RAM"
                        stroke="#B68A9E"
                        dot={false}
                        isAnimationActive={false}
                      />

                    </LineChart>

                  </ResponsiveContainer>

                </div>

                <p className="small muted">
                  Sampled system telemetry may miss short CUDA kernels.
                  Kernel timing is measured separately using CUDA events.
                </p>

              </section>

            </>
          )}

          {page === "Architecture" && (
            <>

              <Heading
                eyebrow="04 / SYSTEM DESIGN"
                title="Architecture."
                description="From unstructured documents to GPU-resident semantic retrieval."
              />

              <section className="panel">

                <h2>Retrieval-augmented generation pipeline</h2>

                <div className="pipeline">

                  {[
                    ["01", "PDF ingestion",
                      "PyPDF extraction and page-aware token chunking"],

                    ["02", "Semantic embeddings",
                      "MiniLM - 384 dimensions - L2 normalization"],

                    ["03", "Persistent GPU index",
                      "Float32 document vectors stored in CUDA device memory"],

                    ["04", "Vectorized CUDA scoring",
                      "Coalesced float4 loads, shared memory and warp shuffle reduction"],

                    ["05", "GPU-resident Top-K",
                      "Local selection and hierarchical merging of ranked candidates"],

                    ["06", "Compact result transfer",
                      "Transfer only selected vector IDs and similarity scores"],

                    ["07", "Grounded generation",
                      "Gemini Flash-Lite with PDF page citations"]

                  ].map(([id, title, description]) => (

                    <div className="pipeline-step" key={id}>

                      <span>{id}</span>

                      <div>
                        <h3>{title}</h3>
                        <p>{description}</p>
                      </div>

                    </div>

                  ))}

                </div>

              </section>

              <div className="two-column">

                {[
                  [
                    "Sequential CPU",
                    "One vector at a time",
                    "A single CPU thread calculates the dot product across all 384 dimensions."
                  ],
                  [
                    "Naive CUDA",
                    "One thread per vector",
                    "Independent GPU threads calculate similarity scores in parallel."
                  ],
                  [
                    "Warp CUDA V1",
                    "One warp per vector",
                    "32 lanes cooperate using coalesced memory loads, shared memory and warp reduction."
                  ],
                  [
                    "Advanced CUDA V2",
                    "GPU-resident retrieval",
                    "Aligned float4 loads and hierarchical GPU-side Top-K ranking return compact candidate results."
                  ]
                ].map(([title, subtitle, description], i) => (

                  <section className="panel" key={title}>

                    <h2>{title}</h2>
                    <strong>{subtitle}</strong>

                    <div className="thread-grid">

                      {Array.from({ length: 32 }, (_, j) => (
                        <span
                          key={j}
                          className={
                            i === 0 && j !== 0 ? "inactive" : ""
                          }
                        />
                      ))}

                    </div>

                    <p>{description}</p>

                  </section>

                ))}

              </div>

              <section className="panel">

                <h2>GPU result-transfer efficiency</h2>

                <div className="metrics-grid">

                  <Metric
                    label="V1 result transfer"
                    value="4 MB"
                    detail="One million float32 scores"
                  />

                  <Metric
                    label="V2 result transfer"
                    value="40 bytes"
                    detail="Five IDs and five scores"
                  />

                  <Metric
                    label="Payload reduction"
                    value="100,000x"
                    detail="At 1M vectors and K=5"
                  />

                  <Metric
                    label="GPU Top-K"
                    value="1-20"
                    detail="Dynamic selection"
                  />

                </div>

                <p>
                  V1 copies all similarity scores to the CPU for ranking.
                  V2 ranks the scores on the GPU and copies only K results.
                  In scientific comparison mode, both paths execute.
                </p>

              </section>

              <section className="panel">

                <h2>Cosine similarity</h2>

                <div className="formula">
                  similarity(q, v) = dot(q, v)
                </div>

                <p>
                  For L2-normalized embeddings, cosine similarity
                  is equivalent to the dot product. CUDA parallelizes
                  the scoring operation across all indexed vectors.
                </p>

              </section>

            </>
          )}

          {page === "Validation Lab" && (
            <>

              <Heading
                eyebrow="05 / CORRECTNESS AND RELIABILITY"
                title="Validation Lab."
                description="Verify numerical correctness, GPU ranking and document-grounded answer quality."
              />

              <div className="metrics-grid">

                <Metric
                  label="V1 maximum error"
                  value={scientific(metrics?.max_error)}
                  detail="CPU vs warp CUDA"
                  icon={ShieldCheck}
                />

                <Metric
                  label="Naive maximum error"
                  value={scientific(metrics?.naive_max_error)}
                  detail="CPU vs naive CUDA"
                />

                <Metric
                  label="V1/V2 returned-score error"
                  value={scientific(metrics?.advanced_score_error)}
                  detail="Selected candidate scores"
                />

                <Metric
                  label="Advanced query validation"
                  value={verdict(metrics?.advanced_validation)}
                  detail="Latest live document query"
                />

              </div>

              <section className="panel">

                <h2>Live query validation</h2>

                {metrics ? (

                  <InfoRows rows={[
                    ["Error tolerance", "1e-5"],

                    [
                      "Warp CUDA numerical validation",
                      metrics.max_error == null
                        ? "Not measured"
                        : verdict(metrics.max_error < 1e-5)
                    ],

                    [
                      "Naive CUDA numerical validation",
                      metrics.naive_max_error == null
                        ? "Not measured"
                        : verdict(metrics.naive_max_error < 1e-5)
                    ],

                    ["CPU/V1 ranking agreement", verdict(metrics.topk_match)],

                    ["V1/V2 ranking agreement", verdict(metrics.advanced_topk_match)],

                    ["Advanced validation", verdict(metrics.advanced_validation)],

                    ["Selected strategy", metrics.selected_strategy || "N/A"]
                  ]}/>

                ) : (
                  <div className="empty">
                    Run a document query to populate validation metrics.
                  </div>
                )}

              </section>

              <section className="panel">

                <h2>Native benchmark validation</h2>

                <InfoRows rows={[
                  ["Naive maximum error", scientific(benchmark?.naive_max_error)],
                  ["Warp V1 maximum error", scientific(benchmark?.max_error)],
                  ["Advanced V2 maximum error", scientific(benchmark?.advanced_max_error)],
                  ["CPU/GPU Top-K agreement", verdict(benchmark?.topk_match)],
                  ["GPU selection agreement", verdict(benchmark?.gpu_selection_match)],
                  ["Advanced benchmark validation", verdict(benchmark?.advanced_validation)]
                ]}/>

              </section>

              <section className="panel">

                <h2>Advanced CUDA integration tests</h2>

                <Metric
                  label="Historical test pass count"
                  value="16/16"
                  detail="Previously executed on RTX 4500 Ada"
                  icon={ShieldCheck}
                />

                <p style={{ marginTop: 15 }}>
                  Dataset sizes: 1K, 10K, 100K and 1M.
                  Tested K values: 1, 5, 10 and 20.
                </p>

                <InfoRows rows={[
                  ["CPU reference ranking", "All tests matched"],
                  ["Maximum returned-score error", "2.98e-08"],
                  ["Result format", "Int32 IDs and FP32 scores"]
                ]}/>

              </section>

              <section className="panel">

                <h2>Document answer-quality tests</h2>

                <p className="small muted">
                  Historical manual smoke tests using the 12-page
                  Cache Coherence and NUMA PDF. These are not
                  comprehensive automated accuracy measurements.
                </p>

                <InfoRows rows={[
                  ["False sharing explanation", "Passed"],
                  ["MSI / MESI / MOESI comparison", "Passed"],
                  ["MOESI numerical table retrieval", "Passed"],
                  ["Exact GCC command", "Minor case error: -o2 instead of -O2"],
                  ["Unsupported NVIDIA H100 question", "Passed"],
                  ["Formal retrieval evaluation", "Completed"],
		  ["Evaluated documents", String(retrievalEvaluation.documents.length)],
		  ["Annotated questions", String(retrievalEvaluation.total_questions)],
		  ["Retrieval test cases", String(retrievalEvaluation.details.length)],
		  ["Page Recall@5", `${(retrievalEvaluation.summary["5"].recall * 100).toFixed(2)}%`],
  		  ["Page Recall@10", `${(retrievalEvaluation.summary["10"].recall * 100).toFixed(2)}%`],
		  ["Page Precision@5", `${(retrievalEvaluation.summary["5"].precision * 100).toFixed(2)}%`],
		  ["Page Precision@10", `${(retrievalEvaluation.summary["10"].precision * 100).toFixed(2)}%`],
		  ["Mean Reciprocal Rank@5", retrievalEvaluation.summary["5"].mrr.toFixed(4)],
		  ["Mean Reciprocal Rank@10", retrievalEvaluation.summary["10"].mrr.toFixed(4)],
		  ["Hit Rate@5", `${(retrievalEvaluation.summary["5"].hit_rate * 100).toFixed(2)}%`],
		  ["Hit Rate@10", `${(retrievalEvaluation.summary["10"].hit_rate * 100).toFixed(2)}%`],
		  ["CPU-GPU ranking agreement@5", `${(retrievalEvaluation.summary["5"].ranking_agreement * 100).toFixed(2)}%`],
		  ["CPU-GPU ranking agreement@10", `${(retrievalEvaluation.summary["10"].ranking_agreement * 100).toFixed(2)}%`],
		  ["Evaluation scope", "Small curated reference-page benchmark; not LLM answer accuracy"]
                ]}/>

                <p className="small muted">
                  Numerical search correctness does not guarantee
                  that every generated answer is factually correct.
                </p>

              </section>

            </>
          )}

          <footer>
            <span>GPU-Accelerated Vector Search for RAG</span>
            <span>CUDA C++ / FastAPI / React</span>
          </footer>

        </div>

      </main>

    </div>
  );
}

export default App;
