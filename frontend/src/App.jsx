
import React, { useState, useEffect, useRef } from "react";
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

const number = (value, digits = 3) =>
  value == null || !Number.isFinite(Number(value))
    ? "N/A"
    : Number(value).toFixed(digits);

const errorMessage = (error) =>
  typeof error.response?.data?.detail === "string"
    ? error.response.data.detail
    : error.message;

function Metric({ label, value, detail, icon: Icon }) {
  return (
    <div className="metric">
      <div className="metric-label">
        {label}
        {Icon && <Icon size={17} />}
      </div>
      <div className="metric-value">{value}</div>
      <div className="muted small">{detail}</div>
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

function PerformanceChart({ metrics }) {
  if (!metrics) return (
    <div className="empty">Run a query or benchmark to view measured performance.</div>
  );

  const data = [
    { name: "CPU", ms: metrics.cpu_ms, color: "#B49B83" },
    { name: "Naive CUDA", ms: metrics.naive_gpu_ms, color: "#A0A79A" },
    { name: "Optimized CUDA", ms: metrics.optimized_gpu_ms, color: "#77955E" }
  ].filter(item => item.ms != null);

  if (!data.length) return (
    <div className="empty">Timing fields unavailable. Check raw benchmark output.</div>
  );

  return (
    <div className="chart">
      <ResponsiveContainer width="100%" height={260}>
        <BarChart data={data} layout="vertical" margin={{ left: 15, right: 25 }}>
          <CartesianGrid stroke="var(--border)" strokeDasharray="4 4" horizontal={false} />
          <XAxis type="number" unit=" ms" tick={{ fill: "var(--muted)", fontSize: 11 }} />
          <YAxis type="category" dataKey="name" width={110}
            tick={{ fill: "var(--text)", fontSize: 12 }} />
          <Tooltip
            contentStyle={{
              background: "var(--surface)",
              border: "1px solid var(--border)",
              borderRadius: 10,
              color: "var(--text)"
            }}
            formatter={value => [`${number(value, 4)} ms`, "Scoring latency"]}
          />
          <Bar dataKey="ms" radius={[0, 6, 6, 0]} barSize={24}>
            {data.map(item => <Cell key={item.name} fill={item.color} />)}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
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

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    localStorage.setItem("gpu-rag-theme", theme);
  }, [theme]);

  useEffect(() => {
    let active = true;
    let busy = false;

    async function poll() {
      if (busy) return;
      busy = true;

      try {
        const response = await api.get("/api/system", { timeout: 4000 });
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
        busy = false;
      }
    }

    poll();

    const timer = setInterval(poll, 1500);

    api.get("/api/document").then(response => {
      if (active) setDocumentInfo(response.data);
    }).catch(() => {});

    api.get("/api/history").then(response => {
      if (!active) return;
      setMessages(response.data);
      setQueryResult(response.data.at(-1) || null);
    }).catch(() => {});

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
    if (!file || uploading || asking || running) return;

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
    } finally {
      setUploading(false);
      if (fileRef.current) fileRef.current.value = "";
    }
  }

  async function ask(event) {
    event?.preventDefault();

    const text = question.trim();
    if (!text || asking || uploading || running) return;

    setAsking(true);
    setError("");

    try {
      const response = await api.post("/api/query", {
        question: text,
        top_k: Number(topK)
      });

      setQueryResult(response.data);
      setMessages(previous => [...previous, response.data]);
      setQuestion("");
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setAsking(false);
    }
  }

  async function runBenchmark() {
    if (running || asking || uploading) return;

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

  const gpu = system?.gpu;
  const metrics = queryResult?.metrics;
  const latest = benchmark || metrics;

  return (
    <div className="app">
      {menu && <div className="overlay" onClick={() => setMenu(false)} />}

      <aside className={`sidebar ${menu ? "open" : ""}`}>
        <div className="brand">
          <div className="brand-icon"><Cpu size={24} /></div>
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
            <strong>{gpu?.name || "GPU telemetry unavailable"}</strong>
            <span className="muted small">Native CUDA C++ engine</span>
          </div>

          <div className="sidebar-footer">
            Parallel & GPU Computing
            <br />Research Prototype · v1.0
          </div>
        </div>
      </aside>

      <main className="main">
        <header className="topbar">
          <div className="topbar-left">
            <button className="icon-button mobile-menu"
              onClick={() => setMenu(!menu)}>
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
              onClick={() => setTheme(theme === "light" ? "dark" : "light")}
            >
              {theme === "light" ? <Moon size={19} /> : <Sun size={19} />}
            </button>
          </div>
        </header>

        <div className="content">
          {error && (
            <div className="error">
              <AlertCircle size={19} />
              {error}
              <button className="icon-button" onClick={() => setError("")}>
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

                <h1>GPU-ACCELERATED<br />VECTOR SEARCH<br /><em>FOR RAG.</em></h1>

                <p>
                  Precision in retrieval. Power in parallelism.
                  A native CUDA search engine for intelligent
                  document retrieval and measurable performance.
                </p>

                <div className="actions">
                  <button className="primary"
                    onClick={() => navigate("RAG Playground")}>
                    Explore RAG <ArrowUpRight size={17} />
                  </button>

                  <button className="secondary"
                    onClick={() => navigate("Benchmark Lab")}>
                    Run benchmark <Play size={15} />
                  </button>
                </div>

                <div className="hero-art" aria-hidden="true">
                  {Array.from({ length: 100 }, (_, i) =>
                    <span key={i} style={{ opacity: 0.2 + (i % 7) / 10 }} />
                  )}
                </div>
              </section>

              <div className="section-label">
                <h2>Measured performance</h2>
                <span className="muted small">Historical 1M-vector benchmark</span>
              </div>

              <div className="metrics-grid">
                <Metric label="Scoring speedup" value="32.31×"
                  detail="Optimized CUDA vs sequential CPU" icon={Zap} />
                <Metric label="CUDA latency" value="4.059 ms"
                  detail="One million vectors" icon={Activity} />
                <Metric label="Scoring throughput" value="246.36M/s"
                  detail="Vectors processed per second" icon={Gauge} />
                <Metric label="Embedding space" value="384D"
                  detail="MiniLM semantic embeddings" icon={Database} />
              </div>

              <div className="two-column">
                <section className="panel">
                  <div className="eyebrow">HISTORICAL BENCHMARK</div>
                  <h2>CPU versus CUDA</h2>
                  <PerformanceChart metrics={{
                    cpu_ms: 131.133,
                    naive_gpu_ms: 12.1755,
                    optimized_gpu_ms: 4.0591
                  }} />
                  <p className="small muted">
                    Previously measured on your RTX 4500 Ada.
                    Run Benchmark Lab for fresh measurements.
                  </p>
                </section>

                <section className="panel">
                  <div className="eyebrow">LIVE DEVICE STATUS</div>
                  <h2>Compute environment</h2>
                  <div className="info-row"><span>GPU</span><strong>{gpu?.name || "N/A"}</strong></div>
                  <div className="info-row"><span>GPU utilization</span><strong>{number(gpu?.utilization, 0)}%</strong></div>
                  <div className="info-row"><span>VRAM</span><strong>{number(gpu?.vram_used_gb, 2)} / {number(gpu?.vram_total_gb, 2)} GiB</strong></div>
                  <div className="info-row"><span>Temperature</span><strong>{number(gpu?.temperature, 0)} °C</strong></div>
                  <div className="info-row"><span>Generation</span><strong>Gemini Flash-Lite</strong></div>
                  <button className="secondary full"
                    onClick={() => navigate("Hardware Monitor")}>
                    View live telemetry <ArrowUpRight size={16} />
                  </button>
                </section>
              </div>
            </>
          )}

          {page === "RAG Playground" && (
            <>
              <Heading eyebrow="01 / INTELLIGENT RETRIEVAL"
                title="RAG Playground."
                description="Upload a document, ask questions and inspect native CUDA retrieval performance." />

              <div className="rag-grid">
                <div>
                  <section className="panel">
                    <h2>Document workspace</h2>

                    <input ref={fileRef} type="file"
                      accept=".pdf,application/pdf" hidden
                      onChange={e => upload(e.target.files[0])} />

                    <button className="upload-zone"
                      disabled={uploading || asking || running}
                      onClick={() => fileRef.current?.click()}>
                      {uploading
                        ? <Loader2 className="spin" size={32} />
                        : <UploadCloud size={32} />}
                      <strong>{uploading ? "Extracting and indexing..." : "Upload a PDF document"}</strong>
                      <span>Text-based PDF · Maximum 50 MB</span>
                    </button>

                    <p className="small muted">
                      Retrieved document excerpts are sent to Gemini
                      when AI generation is enabled.
                    </p>

                    {documentInfo?.filename && (
                      <div className="document-card">
                        <FileText size={24} />
                        <div>
                          <strong>{documentInfo.filename}</strong>
                          <p className="small muted">
                            {documentInfo.pages} pages · {documentInfo.chunks} vectors
                          </p>
                        </div>
                        <CheckCircle2 size={20} />
                      </div>
                    )}

                    {uploadInfo && (
                      <div className="small muted">
                        Indexing: {number(uploadInfo.total_indexing_ms, 1)} ms
                        · Embeddings: {number(uploadInfo.embedding_memory_mb, 2)} MB
                      </div>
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
                        <div className="user-message">{message.question}</div>
                        <div className="answer">
                          <div className="eyebrow">{message.answer_mode}</div>
                          <ReactMarkdown>{message.answer}</ReactMarkdown>

                          <details>
                            <summary>Retrieved evidence · {message.sources?.length || 0} passages</summary>
                            {message.sources?.map((source, i) => (
                              <div className="source" key={i}>
                                <strong>Page {source.page}</strong>
                                <span className="small muted">Cosine similarity: {number(source.score, 4)}</span>
                                <p>{source.text}</p>
                              </div>
                            ))}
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

                    <form onSubmit={ask} className="question-form">
                      <textarea value={question}
                        onChange={e => setQuestion(e.target.value)}
                        placeholder="Ask anything about your document..."
                        maxLength={2000} rows={3} />

                      <div className="form-bottom">
                        <label>Top-K
                          <select value={topK}
                            onChange={e => setTopK(e.target.value)}>
                            {[3, 5, 10, 15, 20].map(k =>
                              <option key={k}>{k}</option>
                            )}
                          </select>
                        </label>

                        <button className="primary"
                          disabled={!documentInfo?.filename || !question.trim() || asking || uploading || running}>
                          {asking ? <Loader2 className="spin" size={17} /> : <Send size={17} />}
                          Ask document
                        </button>
                      </div>
                    </form>
                  </section>
                </div>

                <div>
                  <section className="panel">
                    <div className="eyebrow">LIVE QUERY ANALYTICS</div>
                    <h2>Retrieval performance</h2>

                    <Metric label="Scoring speedup"
                      value={metrics ? `${number(metrics.kernel_speedup, 2)}×` : "—"}
                      detail="Sequential CPU vs CUDA kernel" />

                    <PerformanceChart metrics={metrics} />

                    {metrics && (
                      <>
                        <div className="info-row"><span>CPU retrieval</span><strong>{number(metrics.cpu_retrieval_ms)} ms</strong></div>
                        <div className="info-row"><span>GPU retrieval</span><strong>{number(metrics.gpu_retrieval_ms)} ms</strong></div>
                        <div className="info-row"><span>Retrieval speedup</span><strong>{number(metrics.retrieval_speedup, 2)}×</strong></div>
                        <div className="info-row"><span>Top-K agreement</span><strong>{metrics.topk_match ? "Matched" : "Different"}</strong></div>
                      </>
                    )}
                  </section>

                  <section className="panel">
                    <h2>Query pipeline</h2>

                    {[
                      ["Embedding", metrics?.embedding_ms],
                      ["Comparison wall time", metrics?.comparison_wall_ms],
                      ["LLM generation", metrics?.generation_ms],
                      ["Total query time", metrics?.total_query_ms]
                    ].map(([label, value]) => (
                      <div className="info-row" key={label}>
                        <span>{label}</span>
                        <strong>{value == null ? "—" : `${number(value, 2)} ms`}</strong>
                      </div>
                    ))}

                    <p className="small muted">
                      Retrieval speedup excludes embedding and LLM generation.
                      Small documents may be faster on the CPU.
                    </p>
                  </section>
                </div>
              </div>
            </>
          )}

          {page === "Benchmark Lab" && (
            <>
              <Heading eyebrow="02 / PERFORMANCE ENGINEERING"
                title="Benchmark Lab."
                description="Execute real native CUDA workloads and compare sequential and parallel search." />

              <section className="panel">
                <h2>Configure workload</h2>

                <div className="benchmark-controls">
                  <label>Dataset size
                    <select value={vectors} onChange={e => setVectors(e.target.value)}>
                      <option value={1000}>1,000 vectors</option>
                      <option value={10000}>10,000 vectors</option>
                      <option value={100000}>100,000 vectors</option>
                      <option value={1000000}>1,000,000 vectors</option>
                    </select>
                  </label>

                  <label>Dimensions<input value="384" readOnly /></label>
                  <label>Top-K<input value="5" readOnly /></label>

                  <button className="primary"
                    disabled={running || asking || uploading}
                    onClick={runBenchmark}>
                    {running ? <Loader2 className="spin" size={18} /> : <Play size={18} />}
                    {running ? "Benchmark running..." : "Execute benchmark"}
                  </button>
                </div>

                <p className="small muted">
                  Synthetic normalized vectors · Native executable ·
                  {number(Number(vectors) * 384 * 4 / 1e6, 2)} MB dataset
                </p>
              </section>

              <div className="metrics-grid">
                <Metric label="CPU scoring" value={`${number(benchmark?.cpu_ms)} ms`} icon={Cpu} />
                <Metric label="Optimized CUDA" value={`${number(benchmark?.optimized_gpu_ms)} ms`} icon={Zap} />
                <Metric label="Scoring speedup" value={`${number(benchmark?.speedup, 2)}×`} icon={Activity} />
                <Metric label="Throughput" value={benchmark?.throughput == null ? "N/A" : `${number(benchmark.throughput / 1e6, 2)}M/s`} icon={Gauge} />
              </div>

              <section className="panel">
                <h2>Execution latency</h2>
                <PerformanceChart metrics={benchmark} />
                {benchmark && (
                  <div className="info-row">
                    <span>Reported correctness validation</span>
                    <strong>{benchmark.validation ? "PASSED" : "Not confirmed — inspect output"}</strong>
                  </div>
                )}
              </section>

              {benchmarkHistory.length > 0 && (
                <section className="panel">
                  <h2>Benchmark session history</h2>
                  <div className="table-scroll">
                    <table>
                      <thead>
                        <tr><th>Vectors</th><th>CPU (ms)</th><th>Naive (ms)</th><th>Optimized (ms)</th><th>Speedup</th></tr>
                      </thead>
                      <tbody>
                        {benchmarkHistory.map((b, i) => (
                          <tr key={i}>
                            <td>{b.vectors.toLocaleString()}</td>
                            <td>{number(b.cpu_ms)}</td>
                            <td>{number(b.naive_gpu_ms)}</td>
                            <td>{number(b.optimized_gpu_ms)}</td>
                            <td>{number(b.speedup, 2)}×</td>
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
              <Heading eyebrow="03 / SYSTEM TELEMETRY"
                title="Hardware Monitor."
                description="Live NVIDIA NVML and CPU statistics sampled every 1.5 seconds." />

              <section className="panel device-banner">
                <Cpu size={45} />
                <div>
                  <div className="eyebrow">NVIDIA COMPUTE DEVICE</div>
                  <h2>{gpu?.name || "GPU unavailable"}</h2>
                  <span className="muted">Native CUDA execution environment</span>
                </div>
              </section>

              <div className="metrics-grid">
                <Metric label="GPU utilization" value={`${number(gpu?.utilization, 0)}%`} icon={Activity} />
                <Metric label="GPU temperature" value={`${number(gpu?.temperature, 0)} °C`} icon={Thermometer} />
                <Metric label="GPU power" value={`${number(gpu?.power_watts, 1)} W`} icon={Zap} />
                <Metric label="Graphics clock" value={`${number(gpu?.clock_mhz, 0)} MHz`} icon={Gauge} />
                <Metric label="VRAM used" value={`${number(gpu?.vram_used_gb, 2)} GiB`}
                  detail={`Total: ${number(gpu?.vram_total_gb, 2)} GiB`} icon={Database} />
                <Metric label="CPU utilization" value={`${number(system?.cpu?.utilization, 0)}%`} icon={Cpu} />
                <Metric label="System RAM" value={`${number(system?.ram?.used_gb, 2)} GiB`}
                  detail={`Total: ${number(system?.ram?.total_gb, 2)} GiB`} icon={HardDrive} />
                <Metric label="CPU logical cores" value={system?.cpu?.logical_cores ?? "N/A"} icon={Layers} />
              </div>

              <section className="panel">
                <h2>Live resource utilization</h2>
                <div className="chart">
                  <ResponsiveContainer width="100%" height={330}>
                    <LineChart data={telemetry}>
                      <CartesianGrid stroke="var(--border)" strokeDasharray="3 3" />
                      <XAxis dataKey="time" tick={{ fill: "var(--muted)", fontSize: 10 }} />
                      <YAxis domain={[0, 100]} unit="%" tick={{ fill: "var(--muted)" }} />
                      <Tooltip contentStyle={{ background: "var(--surface)", borderColor: "var(--border)" }} />
                      <Legend />
                      <Line dataKey="GPU" stroke="#77955E" strokeWidth={2} dot={false} isAnimationActive={false} />
                      <Line dataKey="CPU" stroke="#B49B83" strokeWidth={2} dot={false} isAnimationActive={false} />
                      <Line dataKey="VRAM" stroke="#8296A8" dot={false} isAnimationActive={false} />
                      <Line dataKey="RAM" stroke="#B68A9E" dot={false} isAnimationActive={false} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
                <p className="small muted">
                  Sampled system telemetry may miss very short CUDA kernels.
                  It is not a substitute for kernel-level profiling.
                </p>
              </section>
            </>
          )}

          {page === "Architecture" && (
            <>
              <Heading eyebrow="04 / SYSTEM DESIGN"
                title="Architecture."
                description="From unstructured documents to parallel semantic retrieval." />

              <section className="panel">
                <h2>Retrieval-augmented generation pipeline</h2>
                <div className="pipeline">
                  {[
                    ["01", "PDF ingestion", "PyPDF extraction and page-aware chunking"],
                    ["02", "Semantic embeddings", "MiniLM · 384 dimensions · L2 normalization"],
                    ["03", "Persistent GPU index", "CUDA device memory · Float32 vectors"],
                    ["04", "Parallel similarity scoring", "Native CUDA · Warp-level reduction"],
                    ["05", "Top-K selection", "CPU ranking and evidence retrieval"],
                    ["06", "Grounded generation", "Gemini Flash-Lite · Page citations"]
                  ].map(([id, title, description]) => (
                    <div className="pipeline-step" key={id}>
                      <span>{id}</span>
                      <div><h3>{title}</h3><p>{description}</p></div>
                    </div>
                  ))}
                </div>
              </section>

              <div className="three-column">
                {[
                  ["Sequential CPU", "One vector at a time", "A single CPU execution thread calculates the dot product across all 384 dimensions."],
                  ["Naive CUDA", "One thread per vector", "Each GPU thread computes an entire vector similarity score independently."],
                  ["Optimized CUDA", "One warp per vector", "32 lanes cooperate using coalesced loads, shared query memory and warp shuffle reduction."]
                ].map(([title, subtitle, description], i) => (
                  <section className="panel" key={title}>
                    <div className="eyebrow">EXECUTION MODEL 0{i + 1}</div>
                    <h2>{title}</h2>
                    <strong>{subtitle}</strong>
                    <div className="thread-grid">
                      {Array.from({ length: 32 }, (_, j) => (
                        <span key={j} className={i === 0 && j !== 0 ? "inactive" : ""} />
                      ))}
                    </div>
                    <p>{description}</p>
                  </section>
                ))}
              </div>

              <section className="panel">
                <h2>Cosine similarity</h2>
                <div className="formula">similarity(q, v) = Σ qᵢvᵢ</div>
                <p>
                  Because the embeddings are L2-normalized, cosine similarity
                  is equivalent to their dot product. CUDA parallelizes
                  this scoring operation across the indexed vectors.
                </p>
              </section>
            </>
          )}

          {page === "Validation Lab" && (
            <>
              <Heading eyebrow="05 / CORRECTNESS & RELIABILITY"
                title="Validation Lab."
                description="Inspect measured numerical correctness and CPU–GPU retrieval agreement." />

              <div className="metrics-grid">
                <Metric label="Optimized maximum error"
                  value={metrics?.max_error == null ? "—" : metrics.max_error.toExponential(3)}
                  detail="Absolute CPU–GPU score difference" icon={ShieldCheck} />
                <Metric label="Naive maximum error"
                  value={metrics?.naive_max_error == null ? "—" : metrics.naive_max_error.toExponential(3)}
                  detail="Absolute CPU–naive score difference" />
                <Metric label="Top-K agreement"
                  value={metrics ? metrics.topk_match ? "Matched" : "Different" : "—"}
                  detail="Latest document query" />
                <Metric label="Benchmark validation"
                  value={benchmark ? benchmark.validation ? "Passed" : "Unconfirmed" : "—"}
                  detail="Native executable output" />
              </div>

              <section className="panel">
                <h2>Numerical validation</h2>
                {metrics ? (
                  <>
                    <div className="info-row"><span>Error tolerance</span><strong>1e-5</strong></div>
                    <div className="info-row"><span>Optimized scoring</span><strong>{metrics.max_error < 1e-5 ? "PASS" : "FAIL"}</strong></div>
                    <div className="info-row"><span>Naive scoring</span><strong>{metrics.naive_max_error < 1e-5 ? "PASS" : "FAIL"}</strong></div>
                    <div className="info-row"><span>Ranking agreement</span><strong>{metrics.topk_match ? "PASS" : "DIFFERENT"}</strong></div>
                  </>
                ) : <div className="empty">Run a document query to populate live validation metrics.</div>}
              </section>

              <section className="panel">
                <h2>Answer-quality evaluation</h2>
                <p className="muted">
                  Numerical agreement verifies the search implementation,
                  not the factual correctness of generated answers.
                </p>
                <div className="info-row"><span>Retrieval Recall@K</span><strong>Evaluation pending</strong></div>
                <div className="info-row"><span>Answer correctness</span><strong>Evaluation pending</strong></div>
                <div className="info-row"><span>Citation accuracy</span><strong>Evaluation pending</strong></div>
                <div className="info-row"><span>Unsupported-question handling</span><strong>Evaluation pending</strong></div>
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
