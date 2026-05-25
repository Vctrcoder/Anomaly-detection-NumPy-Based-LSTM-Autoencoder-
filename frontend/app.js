/**
 * NetGuard AI — Dashboard Application Logic
 * Handles: live clock, SSE simulation, Chart.js charts,
 *          KPI counters, event log, controls, stats
 */

"use strict";

// ── API base URL ────────────────────────────────────────────
const API = "";          // same origin as the page

// ── DOM refs ────────────────────────────────────────────────
const $ = id => document.getElementById(id);

const el = {
  clock:        $("liveClock"),
  date:         $("liveDate"),
  statusBadge:  $("statusBadge"),
  statusText:   $("statusText"),

  // KPI values
  valAccuracy:  $("valAccuracy"),
  valPrecision: $("valPrecision"),
  valRecall:    $("valRecall"),
  valF1:        $("valF1"),
  valTotal:     $("valTotal"),
  valNormal:    $("valNormal"),
  valAnomalyCount: $("valAnomalyCount"),

  // KPI bars
  barAccuracy:  $("barAccuracy"),
  barPrecision: $("barPrecision"),
  barRecall:    $("barRecall"),
  barF1:        $("barF1"),

  // stats sidebar
  sTotal:    $("sTotal"),
  sNormal:   $("sNormal"),
  sAnomaly:  $("sAnomaly"),
  sRate:     $("sRate"),

  // model info
  threshVal:   $("threshVal"),
  featCount:   $("featCount"),

  // log
  logBody:     $("logBody"),
  donutPct:    $("donutPct"),

  // controls
  speedSlider: $("speedSlider"),
  speedVal:    $("speedVal"),
  btnStart:    $("btnStart"),
  btnStop:     $("btnStop"),
  btnInject:   $("btnInject"),
  btnClearLog: $("btnClearLog"),
};

// ── State ───────────────────────────────────────────────────
let evtSource  = null;
let simRunning = false;
let simSpeed   = 1.0;
let MAX_LOG    = 80;
let errorData  = [];   // [{x: timestamp, y: error}]
let MAX_CHART_PTS = 60;

// ── Live Clock ──────────────────────────────────────────────
function updateClock() {
  const now = new Date();
  el.clock.textContent = now.toLocaleTimeString("en-GB", { hour12: false });
  el.date.textContent  = now.toLocaleDateString("en-GB",
    { weekday:"short", day:"2-digit", month:"short", year:"numeric" });
}
setInterval(updateClock, 1000);
updateClock();

// ── Status badge ────────────────────────────────────────────
function setStatus(mode, text) {
  el.statusBadge.className = `status-badge status-${mode}`;
  el.statusText.textContent = text;
}

// ══════════════════════════════════════════════════════════
//   CHART.JS SETUP
// ══════════════════════════════════════════════════════════

// ── Reconstruction Error Chart ──────────────────────────────
const ctxError = $("errorChart").getContext("2d");
let thresholdValue = 0;

const errorChart = new Chart(ctxError, {
  type: "line",
  data: {
    labels: [],
    datasets: [
      {
        label: "Reconstruction Error",
        data: [],
        borderColor: "#00d4ff",
        backgroundColor: "rgba(0,212,255,0.06)",
        borderWidth: 2,
        pointRadius: 3,
        pointHoverRadius: 6,
        pointBackgroundColor: ctx => {
          const v = ctx.raw;
          return v >= thresholdValue ? "#ff4757" : "#00d4ff";
        },
        tension: 0.4,
        fill: true,
      },
      {
        label: "Threshold",
        data: [],
        borderColor: "#ff4757",
        borderWidth: 1.5,
        borderDash: [6, 4],
        pointRadius: 0,
        tension: 0,
        fill: false,
      },
    ],
  },
  options: {
    responsive: true,
    maintainAspectRatio: false,
    animation: { duration: 200 },
    interaction: { mode: "index", intersect: false },
    scales: {
      x: {
        ticks: { color: "#475569", maxTicksLimit: 8, font: { family: "JetBrains Mono", size: 10 } },
        grid:  { color: "rgba(255,255,255,0.04)" },
      },
      y: {
        ticks: { color: "#475569", font: { family: "JetBrains Mono", size: 10 } },
        grid:  { color: "rgba(255,255,255,0.04)" },
        min: 0,
      },
    },
    plugins: {
      legend: { display: false },
      tooltip: {
        backgroundColor: "rgba(10,14,26,0.9)",
        borderColor: "rgba(0,212,255,0.3)",
        borderWidth: 1,
        titleColor: "#94a3b8",
        bodyColor: "#e2e8f0",
        callbacks: {
          label: ctx => {
            const v = ctx.raw;
            return ctx.datasetIndex === 0
              ? ` Error: ${v.toFixed(6)} ${v >= thresholdValue ? "⚠️" : "✅"}`
              : ` Threshold: ${v.toFixed(6)}`;
          },
        },
      },
    },
  },
});

function addErrorPoint(timestamp, error) {
  const label = timestamp.slice(11, 19); // HH:MM:SS
  const data0 = errorChart.data.datasets[0].data;
  const data1 = errorChart.data.datasets[1].data;
  const labels = errorChart.data.labels;

  labels.push(label);
  data0.push(parseFloat(error.toFixed(8)));
  data1.push(parseFloat(thresholdValue.toFixed(8)));

  if (labels.length > MAX_CHART_PTS) {
    labels.shift(); data0.shift(); data1.shift();
  }
  errorChart.update("none");
}

// ── Donut Chart ──────────────────────────────────────────────
const ctxDonut = $("donutChart").getContext("2d");
const donutChart = new Chart(ctxDonut, {
  type: "doughnut",
  data: {
    labels: ["Normal", "Anomaly"],
    datasets: [{
      data: [1, 0],
      backgroundColor: ["rgba(57,255,20,0.7)", "rgba(255,71,87,0.7)"],
      borderColor:     ["#39ff14", "#ff4757"],
      borderWidth: 2,
      hoverOffset: 6,
    }],
  },
  options: {
    responsive: true,
    maintainAspectRatio: true,
    cutout: "72%",
    animation: { duration: 400 },
    plugins: {
      legend: { display: false },
      tooltip: {
        backgroundColor: "rgba(10,14,26,0.9)",
        borderColor: "rgba(0,212,255,0.2)",
        borderWidth: 1,
        bodyColor: "#e2e8f0",
      },
    },
  },
});

function updateDonut(normal, anomaly) {
  donutChart.data.datasets[0].data = [normal || 1, anomaly];
  donutChart.update("none");
  const total = normal + anomaly;
  const pct   = total > 0 ? ((anomaly / total) * 100).toFixed(1) : "0.0";
  el.donutPct.textContent = pct + "%";
}

// ══════════════════════════════════════════════════════════
//   KPI COUNTER ANIMATION
// ══════════════════════════════════════════════════════════

function animateCounter(el, from, to, suffix = "%", duration = 1200) {
  const start = performance.now();
  const range = to - from;
  const step = ts => {
    const progress = Math.min((ts - start) / duration, 1);
    const ease = 1 - Math.pow(1 - progress, 3); // ease-out-cubic
    el.textContent = (from + range * ease).toFixed(1) + suffix;
    if (progress < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

function setKPI(acc, prec, rec, f1) {
  animateCounter(el.valAccuracy,  0, acc * 100);
  animateCounter(el.valPrecision, 0, prec * 100);
  animateCounter(el.valRecall,    0, rec * 100);
  animateCounter(el.valF1,        0, f1 * 100);

  // colour-code based on target (>89%)
  [
    [el.valAccuracy,  acc],
    [el.valPrecision, prec],
    [el.valRecall,    rec],
    [el.valF1,        f1],
  ].forEach(([e, v]) => {
    e.style.color = v >= 0.89 ? "var(--green)" :
                    v >= 0.80 ? "var(--orange)" : "var(--red)";
  });

  setTimeout(() => {
    el.barAccuracy.style.width  = (acc  * 100) + "%";
    el.barPrecision.style.width = (prec * 100) + "%";
    el.barRecall.style.width    = (rec  * 100) + "%";
    el.barF1.style.width        = (f1   * 100) + "%";
  }, 200);
}

// ══════════════════════════════════════════════════════════
//   LOAD METRICS ON START
// ══════════════════════════════════════════════════════════

async function loadMetrics() {
  try {
    const res  = await fetch(`${API}/api/metrics`);
    const data = await res.json();

    if (data.accuracy > 0) {
      setKPI(data.accuracy, data.precision, data.recall, data.f1);
    }

    const health = await fetch(`${API}/api/health`).then(r => r.json());
    if (health.model_loaded) {
      thresholdValue = health.threshold;
      el.threshVal.textContent = thresholdValue.toFixed(6);
      el.featCount.textContent = health.n_features;
      setStatus("running", "Model Ready");
    } else {
      setStatus("idle", "Model not trained yet");
    }
  } catch (e) {
    setStatus("idle", "API Offline");
  }
}

// ══════════════════════════════════════════════════════════
//   EVENT LOG
// ══════════════════════════════════════════════════════════

let logCount = 0;

function addLogRow(d) {
  const isAnom = d.is_anomaly;
  const sev    = d.severity;
  const time   = d.timestamp ? d.timestamp.slice(11, 19) : "--:--:--";
  const err    = typeof d.reconstruction_error === "number"
    ? d.reconstruction_error.toFixed(6) : "—";

  const tag    = isAnom
    ? `<span class="tag tag-anomaly">ANOMALY</span>`
    : `<span class="tag tag-normal">NORMAL</span>`;

  const sevTag = sev
    ? (sev === "CRITICAL"
        ? `<span class="tag tag-sev-crit">${sev}</span>`
        : `<span class="tag tag-sev-high">${sev}</span>`)
    : `<span style="color:var(--text-muted)">—</span>`;

  const tr = document.createElement("tr");
  tr.className = "log-row-new";
  tr.innerHTML = `
    <td>${time}</td>
    <td>${tag}</td>
    <td>${d.src_ip || "—"}</td>
    <td>${d.dst_ip || "—"}</td>
    <td>${d.protocol || "—"}</td>
    <td style="max-width:160px;overflow:hidden;text-overflow:ellipsis">${d.traffic_type || "—"}</td>
    <td>${err}</td>
    <td>${sevTag}</td>`;

  if (isAnom) tr.style.background = "rgba(255,71,87,0.04)";

  el.logBody.insertBefore(tr, el.logBody.firstChild);
  logCount++;

  // trim to MAX_LOG
  while (el.logBody.rows.length > MAX_LOG) {
    el.logBody.deleteRow(el.logBody.rows.length - 1);
  }
}

el.btnClearLog.addEventListener("click", () => {
  el.logBody.innerHTML = ""; logCount = 0;
});

// ══════════════════════════════════════════════════════════
//   SIMULATION (SSE)
// ══════════════════════════════════════════════════════════

function startSimulation() {
  if (simRunning) return;
  simRunning = true;
  simSpeed   = parseFloat(el.speedSlider.value);

  el.btnStart.disabled = true;
  el.btnStop.disabled  = false;
  setStatus("running", "Simulation Running");

  const url = `${API}/api/simulate?speed=${simSpeed}`;
  evtSource = new EventSource(url);

  evtSource.onmessage = e => {
    let d;
    try { d = JSON.parse(e.data); } catch { return; }

    // chart
    addErrorPoint(d.timestamp, d.reconstruction_error);

    // log (show all anomalies + every 3rd normal to avoid flooding)
    if (d.is_anomaly || logCount % 3 === 0) addLogRow(d);
    if (d.is_anomaly) {
      setStatus("alert", `⚠️ Anomaly — ${d.traffic_type}`);
      setTimeout(() => simRunning && setStatus("running", "Simulation Running"), 3000);
    }

    // sidebar stats
    if (d.stats) {
      const s = d.stats;
      el.sTotal.textContent   = s.total.toLocaleString();
      el.sNormal.textContent  = s.normal.toLocaleString();
      el.sAnomaly.textContent = s.anomaly.toLocaleString();

      el.valTotal.textContent = s.total.toLocaleString();
      el.valNormal.textContent    = `${s.normal.toLocaleString()} Normal`;
      el.valAnomalyCount.textContent = `${s.anomaly.toLocaleString()} Anomaly`;

      updateDonut(s.normal, s.anomaly);
    }
  };

  evtSource.onerror = () => {
    if (simRunning) setStatus("idle", "Stream disconnected — retrying …");
  };
}

function stopSimulation() {
  if (!simRunning) return;
  simRunning = false;
  if (evtSource) { evtSource.close(); evtSource = null; }
  el.btnStart.disabled = false;
  el.btnStop.disabled  = true;
  setStatus("idle", "Simulation Stopped");
}

el.btnStart.addEventListener("click", startSimulation);
el.btnStop.addEventListener("click",  stopSimulation);

el.speedSlider.addEventListener("input", () => {
  simSpeed = parseFloat(el.speedSlider.value);
  el.speedVal.textContent = `${simSpeed} ev/s`;
  if (simRunning) { stopSimulation(); setTimeout(startSimulation, 200); }
});

// ── Stats rate updater ──────────────────────────────────────
setInterval(async () => {
  if (!simRunning) return;
  try {
    const s = await fetch(`${API}/api/stats`).then(r => r.json());
    el.sRate.textContent = s.rate_per_sec ?? "—";
  } catch {}
}, 3000);

// ── Inject anomaly ──────────────────────────────────────────
el.btnInject.addEventListener("click", async () => {
  try {
    await fetch(`${API}/api/inject_anomaly?n=5`, { method: "POST" });
    el.btnInject.textContent = "⚡ Injected!";
    el.btnInject.style.color = "var(--red)";
    setTimeout(() => {
      el.btnInject.textContent = "⚡ Inject ×5";
      el.btnInject.style.color = "";
    }, 2000);
  } catch { alert("Could not reach API."); }
});

loadMetrics();

// ── Manual Dataset Scan ───────────────────────────────────────
const btnScanDataset = $("btnScanDataset");
const fileDataset = $("fileDataset");

btnScanDataset.addEventListener("click", async () => {
  if (!fileDataset.files.length) {
    alert("Please select a CSV file first!");
    return;
  }

  const file = fileDataset.files[0];
  const formData = new FormData();
  formData.append("file", file);

  btnScanDataset.textContent = "scanning...";
  btnScanDataset.disabled = true;

  try {
    const res = await fetch(`${API}/api/scan_dataset`, {
      method: "POST",
      body: formData
    });
    
    const data = await res.json();
    if (data.error) {
      alert(`Error scanning dataset:\n${data.error}`);
    } else {
      // Show results in UI
      alert(
        `Dataset Scan Complete! 🎯\n\n` +
        `Total Sequences: ${data.total_sequences.toLocaleString()}\n` +
        `Normal Traffic: ${data.normal.toLocaleString()}\n` +
        `Anomalies Detected: ${data.anomalies.toLocaleString()} (${data.anomaly_percentage}%)\n\n` +
        `Threshold applied: ${data.threshold}`
      );
      
      // Update Donut & KPI for impact
      updateDonut(data.normal, data.anomalies);
      el.sTotal.textContent   = data.total_sequences.toLocaleString();
      el.sNormal.textContent  = data.normal.toLocaleString();
      el.sAnomaly.textContent = data.anomalies.toLocaleString();
      el.valTotal.textContent = data.total_sequences.toLocaleString();
      el.valNormal.textContent    = `${data.normal.toLocaleString()} Normal`;
      el.valAnomalyCount.textContent = `${data.anomalies.toLocaleString()} Anomaly`;
    }
  } catch (err) {
    alert(`Could not reach the scan API: ${err.message}`);
  } finally {
    btnScanDataset.textContent = "🔍 Scan Dataset";
    btnScanDataset.disabled = false;
  }
});
