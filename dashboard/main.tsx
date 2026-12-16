import { useState, useEffect, useRef } from "react";
import { createRoot } from "react-dom/client";
import {
  Plus,
  Cpu,
  RotateCcw,
  ArrowRight,
  Upload,
  X,
  Check,
  ChevronRight,
  Terminal,
  Layers,
  Zap,
  Activity,
  Database,
  Gauge,
  Server,
  CircleStop,
} from "lucide-react";
import "./style.css";
type Point = Record<string, number>;
type Job = {
  Preset: string;
  Steps: number;
  ID: string;
  Digest: string;
  Status: string;
  History: Point[] | null;
  Created: string;
  Error: string;
  Priority: number;
};
type Release = {
  Preset: string;
  ID: string;
  Bits: number;
  Loss: number;
  ProbeMS: number;
  Previous?: Release;
};
type Data = {
  canary?: { State: string; Passed: number };
  jobs: Job[];
  gpu: {
    Name: string;
    Util: number;
    Free: number;
    Used: number;
    Temperature: number;
    Watts: number;
    Available: boolean;
  };
  release: Release | null;
  metrics: Point;
};
const fmt = (v?: number, n = 0) =>
  v == null
    ? "—"
    : v.toLocaleString("en-US", {
        maximumFractionDigits: n,
        minimumFractionDigits: n,
      });
const short = (id: string) => "run-" + id.slice(0, 7);
async function api(path: string, method = "GET", body?: BodyInit) {
  const r = await fetch(path, {
    method,
    body,
    headers: {
      Authorization: "Bearer " + (sessionStorage.getItem("key") || ""),
    },
  });
  if (r.status === 401) throw Error("Access token required");
  const result = await r.json();
  if (!r.ok) throw Error(result.error.message);
  return result;
}
function Chart({ points, total }: { points: Point[]; total: number }) {
  const [hover, set] = useState(-1);
  const max = Math.max(1, ...points.flatMap((p) => [p.loss, p.validation]));
  const top = Math.ceil(max / 2) * 2,
    w = 690,
    h = 214;
  const x = (p: Point) => (p.step / total) * w,
    y = (v: number) => h - (v / top) * h;
  const path = (k: string) =>
    points.map((p, i) => (i ? "L" : "M") + x(p) + "," + y(p[k])).join(" ");
  const point = points[hover];
  if (!points.length)
    return (
      <div className="empty">
        <Activity />
        Loss appears after the first checkpoint.
      </div>
    );
  return (
    <div className="plot">
      <svg
        viewBox="-32 -10 738 258"
        onMouseLeave={() => set(-1)}
        onMouseMove={(e) => {
          const r = e.currentTarget.getBoundingClientRect(),
            v = ((((e.clientX - r.left) / r.width) * 738 - 32) / w) * total;
          set(
            points.reduce(
              (a, p, i) =>
                Math.abs(v - p.step) < Math.abs(v - points[a].step) ? i : a,
              0,
            ),
          );
        }}
      >
        <defs>
          <linearGradient id="fade" x2="0" y2="1">
            <stop stopColor="#f56536" stopOpacity=".14" />
            <stop offset="1" stopColor="#f56536" stopOpacity="0" />
          </linearGradient>
        </defs>
        {[0, 1, 2, 3, 4].map((i) => (
          <g key={i}>
            <line
              x2={w}
              y1={(h * i) / 4}
              y2={(h * i) / 4}
              stroke="#e5e7e9"
              strokeDasharray={i < 4 ? "4 4" : ""}
            />
            <text x="-14" y={(h * i) / 4 + 4} textAnchor="end">
              {top - (i * top) / 4}
            </text>
            <text x={(i * w) / 4} y={h + 24} textAnchor="middle">
              {(total * i) / 4}
            </text>
          </g>
        ))}
        <path
          d={
            path("validation") +
            " L" +
            x(points.at(-1)!) +
            "," +
            h +
            " L" +
            x(points[0]) +
            "," +
            h +
            " Z"
          }
          fill="url(#fade)"
        />
        {["loss", "validation"].map((k, i) => {
          const p = point || points.at(-1)!;
          const color = i ? "#ef5827" : "#4268cb";
          return (
            <g key={k}>
              <path
                d={path(k)}
                fill="none"
                stroke={color}
                strokeWidth="2.6"
                strokeLinejoin="round"
              />
              <circle
                cx={x(p)}
                cy={y(p[k])}
                r={4.5}
                fill={color}
                stroke="white"
                strokeWidth="2"
              />
            </g>
          );
        })}
        {point && (
          <line
            x1={x(point)}
            x2={x(point)}
            y2={h}
            stroke="#82888d"
            strokeDasharray="3 4"
          />
        )}
      </svg>
      {point && (
        <div
          className="tip"
          style={{ left: Math.min(70, (point.step * 100) / total) + "%" }}
        >
          Step {point.step}
          <br />
          Train {fmt(point.loss, 3)}
          <br />
          Validation {fmt(point.validation, 3)}
        </div>
      )}
    </div>
  );
}
function App() {
  const [data, update] = useState<Data>(),
    [error, err] = useState(""),
    [modal, show] = useState(false),
    [page, go] = useState("Overview"),
    [id, select] = useState(""),
    [busy, setBusy] = useState(false),
    [file, choose] = useState<File>(),
    [priority, rank] = useState(3),
    [bits, precision] = useState(8),
    [prompt, write] = useState("int "),
    [answer, reply] = useState(""),
    [online, connect] = useState(false);
  const [preset, setPreset] = useState("tiny");
  const dialog = useRef<HTMLDialogElement>(null);
  async function refresh() {
    try {
      update(await api("/api/status"));
      connect(true);
    } catch (e) {
      connect(false);
      err((e as Error).message);
    }
  }
  useEffect(() => {
    refresh();
    const timer = setInterval(refresh, 2000);
    return () => clearInterval(timer);
  }, []);
  useEffect(() => {
    if (modal) dialog.current?.showModal();
    else dialog.current?.close();
  }, [modal]);
  async function act(fn: () => Promise<void>) {
    setBusy(true);
    err("");
    try {
      await fn();
      await refresh();
    } catch (e) {
      err((e as Error).message);
    } finally {
      setBusy(false);
    }
  }
  const jobs = data?.jobs || [],
    release = data?.release,
    g = data?.gpu,
    m = data?.metrics;
  const job = jobs.find((j) => j.ID === (id || release?.ID)) || jobs[0],
    points = job?.History || [],
    last = points.at(-1);
  const metrics = [
    ["Training loss", fmt(last?.loss, 3), Activity],
    ["Validation loss", fmt(last?.validation, 3), Gauge],
    ["Perplexity", fmt(last?.perplexity, 2), Layers],
    ["Tokens / sec", fmt(last?.tokens_s), Zap],
  ] as const;
  const launch = () =>
    act(async () => {
      const body = file || (await (await fetch("/api/sample")).blob());
      const job = await api(
        "/api/jobs?preset=" + preset + "&priority=" + priority,
        "POST",
        body,
      );
      select(job.ID);
      show(false);
      go("Overview");
      choose(undefined);
    });
  const run = () =>
    act(async () => {
      const r = await api(
        "/v1/chat/completions",
        "POST",
        JSON.stringify({
          model: "forge",
          messages: [{ role: "user", content: prompt }],
          max_tokens: 12,
        }),
      );
      reply(r.choices[0].message.content);
    });
  return (
    <>
      <header>
        <div className="shell bar">
          <strong className="brand">
            <img src="/mark.svg" width="29" />
            Forge
          </strong>
          <nav>
            {["Overview", "Runs", "Playground"].map((x) => (
              <button
                key={x}
                className={page === x ? "current" : ""}
                onClick={() => go(x)}
              >
                {x}
              </button>
            ))}
          </nav>
          <span className="live">
            <i className={online ? "" : "off"} />
            {online ? "Local workspace" : "Disconnected"}
          </span>
        </div>
      </header>
      <main className="shell">
        <div className="heading">
          <div>
            <div className="eyebrow">WORKSPACE &nbsp; / &nbsp; LOCAL GPU</div>
            <h1>
              {page === "Overview"
                ? "Training overview"
                : page === "Runs"
                  ? "Training runs"
                  : "Playground"}
            </h1>
          </div>
          <button className="primary" onClick={() => show(true)}>
            <Plus />
            New run
          </button>
        </div>
        {error && (
          <div role="alert">
            {error}
            {error === "Access token required" ? (
              <form
                onSubmit={(e) => {
                  e.preventDefault();
                  sessionStorage.setItem(
                    "key",
                    String(new FormData(e.currentTarget).get("key")),
                  );
                  err("");
                  refresh();
                }}
              >
                <input name="key" type="password" required />
                <button>Connect</button>
              </form>
            ) : (
              <button aria-label="Dismiss" onClick={() => err("")}>
                <X />
              </button>
            )}
          </div>
        )}
        {page === "Overview" && (
          <>
            <section className="stats">
              {metrics.map(([label, v, I]) => (
                <div key={label}>
                  <span>
                    <I />
                    {label}
                  </span>
                  <b>{v}</b>
                </div>
              ))}
            </section>
            <div className="grid">
              <section className="card wide">
                <div className="row">
                  <h2>Loss history</h2>
                  {job && (
                    <select
                      aria-label="Run"
                      value={job.ID}
                      onChange={(e) => select(e.target.value)}
                    >
                      {jobs.map((j) => (
                        <option key={j.ID} value={j.ID}>
                          {short(j.ID)} · {j.Preset}
                        </option>
                      ))}
                    </select>
                  )}
                </div>
                <div className="legend">
                  <span>Training</span>
                  <span>Validation</span>
                  <small>
                    Step {last?.step || 0} / {job?.Steps || 200}
                  </small>
                </div>
                <Chart points={points} total={job?.Steps || 200} />
              </section>
              <section className="card hardware">
                <div className="row">
                  <h2>GPU telemetry</h2>
                  <span className="badge">
                    <i className={g?.Available ? "" : "off"} />
                    {g?.Available ? "Online" : "Offline"}
                  </span>
                </div>
                <div className="device">
                  <Cpu />
                  <div>
                    {g?.Name?.replace("NVIDIA GeForce ", "") ||
                      "Waiting for GPU"}
                    <small>CUDA · Device 0</small>
                  </div>
                </div>
                {(
                  [
                    ["Utilization", fmt(g?.Util) + "%", g?.Util || 0],
                    [
                      "VRAM",
                      fmt(g?.Used) + " MiB used",
                      g ? (g.Used / (g.Used + g.Free || 1)) * 100 : 0,
                    ],
                  ] as const
                ).map(([label, v, p]) => (
                  <div className="meter" key={label}>
                    <div className="row">
                      {label}
                      <b>{v}</b>
                    </div>
                    <progress max="100" value={p} />
                  </div>
                ))}
                <div className="foot">
                  <div>
                    Temperature<strong>{fmt(g?.Temperature)} °C</strong>
                  </div>
                  <div>
                    Power draw<strong>{fmt(g?.Watts, 1)} W</strong>
                  </div>
                </div>
              </section>
            </div>
          </>
        )}
        {page !== "Playground" && (
          <section className="card table">
            <div className="row">
              <h2>{page === "Overview" ? "Recent runs" : "All runs"}</h2>
              {page === "Overview" && (
                <button className="text" onClick={() => go("Runs")}>
                  View all <ArrowRight />
                </button>
              )}
            </div>
            <div className="scroll">
              <table>
                <thead>
                  <tr>
                    {[
                      "Run",
                      "Dataset SHA",
                      "Status",
                      "Steps",
                      "Val. loss",
                      "Created",
                      "",
                    ].map((t) => (
                      <th key={t}>{t}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {jobs
                    .slice(0, page === "Overview" ? 4 : undefined)
                    .map((j) => (
                      <tr key={j.ID}>
                        <td>
                          <button
                            className="text"
                            onClick={() => {
                              select(j.ID);
                              go("Overview");
                            }}
                          >
                            {short(j.ID)}
                            {release?.ID === j.ID && <em>Live</em>}
                          </button>
                        </td>
                        <td>{j.Digest.slice(0, 9)}</td>
                        <td>
                          <span title={j.Error} className={"badge " + j.Status}>
                            {j.Status === "ready" ? <Check /> : <Activity />}
                            {j.Status}
                          </span>
                        </td>
                        <td>
                          {j.History?.at(-1)?.step || 0} / {j.Steps}
                        </td>
                        <td>{fmt(j.History?.at(-1)?.validation, 3)}</td>
                        <td>
                          {new Date(j.Created).toLocaleString([], {
                            month: "short",
                            day: "numeric",
                            hour: "2-digit",
                            minute: "2-digit",
                          })}
                        </td>
                        <td>
                          {["running", "queued"].includes(j.Status) ? (
                            <button
                              onClick={() =>
                                act(() => api("/api/jobs/" + j.ID, "DELETE"))
                              }
                            >
                              <CircleStop />
                              Cancel
                            </button>
                          ) : (
                            <button
                              onClick={() => {
                                select(j.ID);
                                go("Playground");
                              }}
                              disabled={j.Status !== "ready"}
                            >
                              Open <ChevronRight />
                            </button>
                          )}
                        </td>
                      </tr>
                    ))}
                </tbody>
              </table>
            </div>
            {!jobs.length && (
              <div className="empty">
                <Database />
                Start a run with your own text or the included sample.
              </div>
            )}
            {job?.Error && <p>{job.Error}</p>}
          </section>
        )}
        {page === "Playground" && (
          <div className="grid">
            <section className="card">
              <h2>
                <Terminal />
                Text completion
              </h2>
              <p>
                Use a short code prefix. This teaching model has a{" "}
                {release?.Preset === "code" ? 256 : 32}-token context and
                generates 12 tokens.
              </p>
              <textarea
                aria-label="Prompt"
                value={prompt}
                onChange={(e) => write(e.target.value)}
              />
              <button
                className="primary"
                disabled={!release || busy}
                onClick={run}
              >
                Generate <ArrowRight />
              </button>
              <pre>{answer || "Output will appear here."}</pre>
              <div className="legend">
                Requests {fmt(m?.requests_total)} · P95{" "}
                {fmt(m?.latency_p95_ms, 1)} ms · Queue {fmt(m?.queue_depth)}
              </div>
            </section>
            <section className="card form">
              <h2>
                <Server />
                Deployment
              </h2>
              <p>
                {release
                  ? "Serving " +
                    short(release.ID) +
                    " · " +
                    release.Bits +
                    " bit"
                  : "No model deployed"}
              </p>
              <label>
                Candidate
                <select
                  value={job?.ID || ""}
                  onChange={(e) => select(e.target.value)}
                >
                  {jobs.map((j) => (
                    <option value={j.ID} key={j.ID}>
                      {short(j.ID)} · {j.Preset} · {j.Status}
                    </option>
                  ))}
                </select>
              </label>
              <label>
                Precision
                <select
                  value={bits}
                  onChange={(e) => precision(+e.target.value)}
                >
                  <option value={8}>INT8</option>
                  <option value={4}>INT4</option>
                  <option value={32}>FP32</option>
                </select>
              </label>
              <button
                disabled={busy || job?.Status !== "ready"}
                onClick={() =>
                  act(() =>
                    api("/api/deploy/" + job.ID + "?bits=" + bits, "POST"),
                  )
                }
              >
                Evaluate & deploy
              </button>
              {release && (
                <button
                  disabled={busy || job?.Status !== "ready"}
                  onClick={() =>
                    act(() =>
                      api("/api/canary/" + job.ID + "?bits=" + bits, "POST"),
                    )
                  }
                >
                  Start 20% canary
                </button>
              )}
              {data?.canary && (
                <p>
                  Canary {data.canary.State} · {data.canary.Passed}/8 samples
                </p>
              )}
              {data?.canary?.State === "sampling" && (
                <button
                  disabled={busy}
                  onClick={() => act(() => api("/api/canary", "DELETE"))}
                >
                  Cancel canary
                </button>
              )}
              <button
                disabled={!release?.Previous || busy}
                onClick={() => act(() => api("/api/rollback", "POST"))}
              >
                <RotateCcw />
                Roll back
              </button>
              {release && (
                <small>
                  Validation {fmt(release.Loss, 3)} · Probe{" "}
                  {fmt(release.ProbeMS, 1)} ms
                </small>
              )}
            </section>
          </div>
        )}
      </main>
      <dialog ref={dialog} onCancel={() => show(false)}>
        <div className="row">
          <h2>New training run</h2>
          <button aria-label="Close" onClick={() => show(false)}>
            <X />
          </button>
        </div>
        <p>
          Upload licensed UTF-8 text up to 4 MiB. The small code model requires
          at least 8 KiB. The tiny model also accepts the bundled sample.
        </p>
        <label>
          Model
          <select value={preset} onChange={(e) => setPreset(e.target.value)}>
            <option value="tiny">Tiny · 31K · 200 steps</option>
            <option value="code">Code · 12.84M · 512 steps</option>
          </select>
        </label>
        <label className="upload">
          <Upload />
          {file?.name || "Choose a text file"}
          <input type="file" onChange={(e) => choose(e.target.files?.[0])} />
        </label>
        <label>
          Priority
          <select value={priority} onChange={(e) => rank(+e.target.value)}>
            {[1, 3, 6, 9].map((n) => (
              <option value={n} key={n}>
                {n} {n === 9 ? "· Highest" : ""}
              </option>
            ))}
          </select>
        </label>
        {error && <p>{error}</p>}
        <button
          className="primary"
          disabled={busy || (preset === "code" && !file)}
          onClick={launch}
        >
          {file
            ? "Upload & train"
            : preset === "tiny"
              ? "Train with sample"
              : "Choose a file to train"}
          <ArrowRight />
        </button>
      </dialog>
    </>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
