const SEGMENT_COLORS = {
  F: "#dc2626",
  D: "#ea580c",
  C: "#d97706",
  B: "#ca8a04",
  A: "#65a30d",
  E: "#16a34a",
  O: "#2563eb",
};

// Exact fallback artifacts exported from run_pipeline.py so standalone HTML mode works identically
const FALLBACK_MODEL = {
  means: [4.465125, 65.986125, 78.815375, 65.6975],
  scales: [1.8252797687957318, 13.849173756378933, 10.419189081179736, 11.422739108900283],
  coefs: [4.97218718519249, 5.804135836896391, 2.0099050597164276, 2.7016232805741165],
  intercept: 61.11925,
};

const DEFAULT_GRADING_SCHEME = [
  { grade: "O", min_score: 90 },
  { grade: "E", min_score: 80 },
  { grade: "A", min_score: 70 },
  { grade: "B", min_score: 60 },
  { grade: "C", min_score: 50 },
  { grade: "D", min_score: 40 },
  { grade: "F", min_score: 0 },
];

const FALLBACK_OVERVIEW = {
  metrics: {
    dataset: { random_seed: 42, train_rows: 800, test_rows: 200 },
    cleaning_report: {
      raw_rows: 1005,
      clean_rows: 1000,
      dropped_columns: ["Student_ID", "Data_Source", "Grade"],
      missing_values_before_imputation: {
        Study_Hours: 3,
        Previous_Exam_Score: 3,
        Attendance: 3,
        Assignment_Score: 3,
      },
      out_of_range_fixed: {
        Study_Hours: 1,
        Previous_Exam_Score: 1,
        Attendance: 1,
        Assignment_Score: 1,
        Exam_Score: 0,
      },
    },
    model_comparison: [
      { Model: "Mean Baseline", MAE: 9.7208, RMSE: 11.9582, R2: -0.0089 },
      { Model: "Linear Regression", MAE: 3.2372, RMSE: 4.2388, R2: 0.8732 },
      { Model: "Decision Tree", MAE: 4.3042, RMSE: 5.4814, R2: 0.788 },
      { Model: "Random Forest", MAE: 3.5957, RMSE: 4.6222, R2: 0.8493 },
    ],
    best_model: "Linear Regression",
    selection_reason:
      "Linear Regression achieved the lowest test RMSE (4.2388), lowest MAE (3.2372), and highest R² (0.8732) on the 20% holdout test set.",
    linear_regression_standardized_coefficients: {
      Study_Hours: 4.9722,
      Previous_Exam_Score: 5.8041,
      Attendance: 2.0099,
      Assignment_Score: 2.7016,
    },
  },
  grading_scheme: DEFAULT_GRADING_SCHEME,
};

let apiAvailable = false;
let lastInputs = null;

// Theme switcher
const themeToggle = document.getElementById("theme-toggle");
const savedTheme = localStorage.getItem("theme") || "light";
applyTheme(savedTheme);

function applyTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme);
  document.getElementById("theme-icon").textContent = theme === "dark" ? "☀️" : "🌙";
  document.getElementById("theme-label").textContent = theme === "dark" ? "Light Mode" : "Dark Mode";
  localStorage.setItem("theme", theme);
  if (lastInputs) drawProfileChart(lastInputs);
}

themeToggle.addEventListener("click", () => {
  const current = document.documentElement.getAttribute("data-theme");
  applyTheme(current === "dark" ? "light" : "dark");
});

// Tab switching
document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
  });
});

// Sync range sliders with numeric inputs
["study_hours", "previous_exam_score", "attendance", "assignment_score"].forEach((id) => {
  const numInput = document.getElementById(id);
  const rangeInput = document.getElementById(`${id}_range`);
  rangeInput.addEventListener("input", () => {
    numInput.value = rangeInput.value;
  });
  numInput.addEventListener("input", () => {
    const val = parseFloat(numInput.value);
    if (!Number.isNaN(val)) rangeInput.value = val;
  });
});

// Presets
const PRESETS = {
  strong: { study_hours: 7.5, previous_exam_score: 88, attendance: 94, assignment_score: 90 },
  average: { study_hours: 4.5, previous_exam_score: 68, attendance: 82, assignment_score: 74 },
  weak: { study_hours: 1.5, previous_exam_score: 48, attendance: 62, assignment_score: 54 },
};

document.querySelectorAll(".preset-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    const preset = PRESETS[btn.dataset.preset];
    Object.entries(preset).forEach(([key, val]) => {
      document.getElementById(key).value = val;
      document.getElementById(`${key}_range`).value = val;
    });
    document.getElementById("predict-form").dispatchEvent(new Event("submit"));
  });
});

function validateFormInputs(data) {
  const errors = [];
  if (Number.isNaN(data.study_hours) || data.study_hours < 0 || data.study_hours > 16) {
    errors.push("Study Hours must be between 0 and 16 hours/day.");
  }
  if (Number.isNaN(data.previous_exam_score) || data.previous_exam_score < 0 || data.previous_exam_score > 100) {
    errors.push("Previous Exam Score must be between 0 and 100.");
  }
  if (Number.isNaN(data.attendance) || data.attendance < 0 || data.attendance > 100) {
    errors.push("Attendance must be between 0% and 100%.");
  }
  if (Number.isNaN(data.assignment_score) || data.assignment_score < 0 || data.assignment_score > 100) {
    errors.push("Assignment Score must be between 0 and 100.");
  }
  return errors;
}

function predictClientSide(data) {
  const vals = [data.study_hours, data.previous_exam_score, data.attendance, data.assignment_score];
  let raw = FALLBACK_MODEL.intercept;
  for (let i = 0; i < 4; i++) {
    raw += ((vals[i] - FALLBACK_MODEL.means[i]) / FALLBACK_MODEL.scales[i]) * FALLBACK_MODEL.coefs[i];
  }
  return Math.round(Math.min(100, Math.max(0, raw)) * 10) / 10;
}

function getLocalScheme() {
  const saved = localStorage.getItem("grading_scheme");
  return saved ? JSON.parse(saved) : DEFAULT_GRADING_SCHEME;
}

function assignGradeClient(score, scheme) {
  const sorted = [...scheme].sort((a, b) => b.min_score - a.min_score);
  for (const rule of sorted) {
    if (score >= rule.min_score) return rule.grade;
  }
  return sorted[sorted.length - 1].grade;
}

function generateAdviceClient(data, predictedScore) {
  const advice = [];
  if (data.attendance < 75) {
    advice.push({
      area: `Attendance (${data.attendance.toFixed(1)}%)`,
      priority: "High",
      tip: "Your attendance is below 75%. Attending lectures regularly keeps core concepts fresh and prevents missed exam hints.",
    });
  } else if (data.attendance < 85) {
    advice.push({
      area: `Attendance (${data.attendance.toFixed(1)}%)`,
      priority: "Medium",
      tip: "Raise attendance above 85% to benefit consistently from problem-solving tutorials.",
    });
  }
  if (data.study_hours < 2.5) {
    advice.push({
      area: `Daily Study Hours (${data.study_hours.toFixed(1)} hrs/day)`,
      priority: "High",
      tip: "Increase focused self-study to 3–4 hours daily using structured Pomodoro blocks.",
    });
  } else if (data.study_hours < 4) {
    advice.push({
      area: `Daily Study Hours (${data.study_hours.toFixed(1)} hrs/day)`,
      priority: "Medium",
      tip: "Adding 1 extra hour daily for past-paper numerical practice can boost your final grade.",
    });
  }
  if (data.assignment_score < 60) {
    advice.push({
      area: `Assignment Score (${data.assignment_score.toFixed(1)}/100)`,
      priority: "High",
      tip: "Review graded assignment feedback and solve tutorial sheets independently.",
    });
  } else if (data.assignment_score < 75) {
    advice.push({
      area: `Assignment Score (${data.assignment_score.toFixed(1)}/100)`,
      priority: "Medium",
      tip: "Check grading rubrics closely and clarify tricky questions during lab hours.",
    });
  }
  if (data.previous_exam_score < 55) {
    advice.push({
      area: `Previous Exam Score (${data.previous_exam_score.toFixed(1)}/100)`,
      priority: "High",
      tip: "Revisit foundational chapters from the last exam and take timed mock tests.",
    });
  } else if (data.previous_exam_score < 70) {
    advice.push({
      area: `Previous Exam Score (${data.previous_exam_score.toFixed(1)}/100)`,
      priority: "Medium",
      tip: "Target weak chapters from the previous exam with structured answer-writing practice.",
    });
  }
  if (advice.length === 0) {
    advice.push({
      area: "Overall Academic Profile",
      priority: "On Track",
      tip: `Strong profile (estimated score: ${predictedScore.toFixed(1)}/100). Maintain consistency and solve timed past papers.`,
    });
  }
  return advice;
}

function updateGauge(score, grade) {
  const arc = document.getElementById("gauge-arc");
  const circumference = 2 * Math.PI * 64; // 402.12
  const offset = circumference - (Math.min(100, Math.max(0, score)) / 100) * circumference;
  arc.style.strokeDashoffset = offset.toFixed(2);
  arc.style.stroke = SEGMENT_COLORS[grade] || "#2563eb";
}

function renderGradeScale(predictedScore, scheme) {
  const container = document.getElementById("grade-scale-chart");
  container.innerHTML = "";

  const sortedAsc = [...scheme].sort((a, b) => a.min_score - b.min_score);
  sortedAsc.forEach((rule, idx) => {
    const start = Number(rule.min_score);
    const end = idx + 1 < sortedAsc.length ? Number(sortedAsc[idx + 1].min_score) : 100;
    const widthPct = Math.max(0, end - start);
    if (widthPct <= 0) return;

    const seg = document.createElement("div");
    seg.className = "grade-segment";
    seg.style.width = `${widthPct}%`;
    seg.style.backgroundColor = SEGMENT_COLORS[rule.grade] || "#475569";
    seg.textContent = widthPct >= 7 ? `${rule.grade} (${start}+)` : rule.grade;
    seg.title = `${rule.grade}: ${start} to ${end}`;
    container.appendChild(seg);
  });

  const marker = document.createElement("div");
  marker.className = "score-marker";
  marker.style.left = `calc(${Math.min(100, Math.max(0, predictedScore))}% - 1.5px)`;
  container.appendChild(marker);
}

function drawProfileChart(inputs) {
  const canvas = document.getElementById("profile-chart");
  const dpr = window.devicePixelRatio || 1;
  const cssWidth = canvas.clientWidth || 520;
  const cssHeight = 250;
  canvas.width = cssWidth * dpr;
  canvas.height = cssHeight * dpr;

  const ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, cssWidth, cssHeight);

  const isDark = document.documentElement.getAttribute("data-theme") === "dark";
  const gridColor = isDark ? "#263554" : "#e2e8f0";
  const textColor = isDark ? "#cbd5e1" : "#334155";
  const mutedColor = isDark ? "#94a3b8" : "#64748b";

  const items = [
    { label: "Study (x10)", value: Math.min(100, inputs.study_hours * 10), target: 40 },
    { label: "Prev Exam", value: inputs.previous_exam_score, target: 70 },
    { label: "Attendance", value: inputs.attendance, target: 80 },
    { label: "Assignments", value: inputs.assignment_score, target: 75 },
  ];

  const padLeft = 38;
  const padBottom = 36;
  const padTop = 22;
  const chartW = cssWidth - padLeft - 18;
  const chartH = cssHeight - padTop - padBottom;

  ctx.strokeStyle = gridColor;
  ctx.fillStyle = mutedColor;
  ctx.font = "11px Segoe UI, sans-serif";
  [0, 25, 50, 75, 100].forEach((tick) => {
    const y = padTop + chartH - (tick / 100) * chartH;
    ctx.beginPath();
    ctx.moveTo(padLeft, y);
    ctx.lineTo(cssWidth - 14, y);
    ctx.stroke();
    ctx.fillText(String(tick), 6, y + 4);
  });

  const groupW = chartW / items.length;
  const barW = Math.min(34, groupW * 0.28);

  items.forEach((item, idx) => {
    const cx = padLeft + groupW * idx + groupW / 2;
    const valH = (item.value / 100) * chartH;
    const tgtH = (item.target / 100) * chartH;

    ctx.fillStyle = item.value >= item.target ? "#16a34a" : "#d97706";
    ctx.fillRect(cx - barW - 3, padTop + chartH - valH, barW, valH);

    ctx.fillStyle = "#94a3b8";
    ctx.fillRect(cx + 3, padTop + chartH - tgtH, barW, tgtH);

    ctx.fillStyle = textColor;
    ctx.font = "bold 11px Segoe UI, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(item.value.toFixed(1), cx - barW / 2 - 3, padTop + chartH - valH - 5);

    ctx.font = "12px Segoe UI, sans-serif";
    ctx.fillText(item.label, cx, cssHeight - 12);
  });
}

function renderWhatIf(inputs, currentScore) {
  const scenarios = [
    {
      label: "+1 hr/day Study",
      next: { ...inputs, study_hours: Math.min(16, inputs.study_hours + 1) },
    },
    {
      label: "+10% Attendance",
      next: { ...inputs, attendance: Math.min(100, inputs.attendance + 10) },
    },
    {
      label: "+10 Assignment",
      next: { ...inputs, assignment_score: Math.min(100, inputs.assignment_score + 10) },
    },
  ];

  const container = document.getElementById("what-if-grid");
  container.innerHTML = "";
  scenarios.forEach((s) => {
    const simulated = predictClientSide(s.next);
    const delta = Math.max(0, simulated - currentScore);
    const div = document.createElement("div");
    div.className = "what-if-pill";
    div.innerHTML = `<span>${s.label}</span><strong>+${delta.toFixed(1)} pts</strong>`;
    container.appendChild(div);
  });
}

function renderAdvice(adviceList) {
  const container = document.getElementById("advice-list");
  container.innerHTML = "";
  adviceList.forEach((item) => {
    const div = document.createElement("div");
    const cls = item.priority === "High" ? "high" : item.priority === "Medium" ? "medium" : "ok";
    div.className = `advice-item ${cls}`;
    div.innerHTML = `
      <div class="advice-header">
        <span>${item.area}</span>
        <span>Priority: ${item.priority}</span>
      </div>
      <div>${item.tip}</div>
    `;
    container.appendChild(div);
  });
}

function renderOverview(data) {
  const { metrics, grading_scheme } = data;
  const tbody = document.querySelector("#metrics-table tbody");
  tbody.innerHTML = "";

  metrics.model_comparison.forEach((row) => {
    const tr = document.createElement("tr");
    if (row.Model === metrics.best_model) tr.className = "best-row";
    tr.innerHTML = `
      <td>${row.Model}${row.Model === metrics.best_model ? " (Best)" : ""}</td>
      <td>${row.MAE.toFixed(4)}</td>
      <td>${row.RMSE.toFixed(4)}</td>
      <td>${row.R2.toFixed(4)}</td>
    `;
    tbody.appendChild(tr);
  });

  document.getElementById("best-model-reason").textContent =
    `Selected Best Model: ${metrics.best_model} — ${metrics.selection_reason}`;

  const weightsContainer = document.getElementById("feature-weights");
  weightsContainer.innerHTML = "";
  const weights = metrics.linear_regression_standardized_coefficients || {};
  const maxW = Math.max(...Object.values(weights), 1);
  Object.entries(weights).forEach(([feature, val]) => {
    const pct = (Math.abs(val) / maxW) * 100;
    const row = document.createElement("div");
    row.className = "weight-row";
    row.innerHTML = `
      <span>${feature.replace(/_/g, " ")}</span>
      <div class="weight-track"><div class="weight-bar" style="width:${pct.toFixed(1)}%"></div></div>
      <strong>+${val.toFixed(2)}</strong>
    `;
    weightsContainer.appendChild(row);
  });

  const ds = metrics.dataset;
  const cr = metrics.cleaning_report;
  document.getElementById("cleaning-details").innerHTML = `
    <li><strong>Data Source:</strong> Synthetic dataset (<code>seed=${ds.random_seed}</code>), ${cr.raw_rows} raw rows &rarr; ${cr.clean_rows} clean unique rows.</li>
    <li><strong>Train / Test Split:</strong> ${ds.train_rows} training (80%) / ${ds.test_rows} test (20%).</li>
    <li><strong>Dropped Redundant / Leaking Columns:</strong> <code>${cr.dropped_columns.join(", ")}</code>.</li>
    <li><strong>Missing Values (imputed on train only):</strong> <code>${JSON.stringify(cr.missing_values_before_imputation)}</code></li>
    <li><strong>Out-of-Range Values Clipped:</strong> <code>${JSON.stringify(cr.out_of_range_fixed)}</code></li>
  `;

  renderGradingEditor(grading_scheme);
}

function renderGradingEditor(scheme) {
  const container = document.getElementById("grading-fields");
  container.innerHTML = "";
  const sortedDesc = [...scheme].sort((a, b) => b.min_score - a.min_score);
  sortedDesc.forEach((rule) => {
    const field = document.createElement("div");
    field.className = "field";
    if (rule.grade === "F") {
      field.innerHTML = `
        <label>Grade F</label>
        <input type="text" value="Below D threshold" disabled />
      `;
    } else {
      field.innerHTML = `
        <label for="grade-input-${rule.grade}">Min Score for Grade ${rule.grade}</label>
        <input type="number" id="grade-input-${rule.grade}" data-grade="${rule.grade}" min="0" max="100" step="1" value="${rule.min_score}" />
      `;
    }
    container.appendChild(field);
  });
}

async function initApp() {
  const badge = document.getElementById("connection-mode");
  try {
    const res = await fetch("/api/overview");
    if (!res.ok) throw new Error("API unavailable");
    const data = await res.json();
    apiAvailable = true;
    badge.textContent = "Live Python API Connected";
    renderOverview(data);
  } catch {
    apiAvailable = false;
    badge.textContent = "Standalone Browser Mode";
    renderOverview({
      metrics: FALLBACK_OVERVIEW.metrics,
      grading_scheme: getLocalScheme(),
    });
  }

  // Trigger an initial prediction on load so the dashboard looks immediately alive
  document.getElementById("predict-form").dispatchEvent(new Event("submit"));
}

document.getElementById("predict-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const errorBox = document.getElementById("form-errors");
  errorBox.classList.add("hidden");

  const payload = {
    study_hours: parseFloat(document.getElementById("study_hours").value),
    previous_exam_score: parseFloat(document.getElementById("previous_exam_score").value),
    attendance: parseFloat(document.getElementById("attendance").value),
    assignment_score: parseFloat(document.getElementById("assignment_score").value),
  };

  const clientErrors = validateFormInputs(payload);
  if (clientErrors.length > 0) {
    errorBox.innerHTML = clientErrors.join("<br />");
    errorBox.classList.remove("hidden");
    return;
  }

  let result;
  if (apiAvailable) {
    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok) {
      const err = await res.json();
      errorBox.textContent = Array.isArray(err.detail) ? err.detail.join(" ") : String(err.detail);
      errorBox.classList.remove("hidden");
      return;
    }
    result = await res.json();
  } else {
    const score = predictClientSide(payload);
    const scheme = getLocalScheme();
    result = {
      predicted_score: score,
      predicted_grade: assignGradeClient(score, scheme),
      active_model: "Linear Regression",
      grading_scheme: scheme,
      advice: generateAdviceClient(payload, score),
      disclaimer:
        "This prediction is a statistical estimate based on synthetic academic data and is not a guaranteed exam result.",
    };
  }

  lastInputs = payload;
  document.getElementById("result-placeholder").classList.add("hidden");
  document.getElementById("result-content").classList.remove("hidden");
  document.getElementById("insights-row").classList.remove("hidden");

  document.getElementById("res-score").textContent = result.predicted_score.toFixed(1);
  document.getElementById("res-grade").textContent = result.predicted_grade;
  document.getElementById("res-model").textContent = result.active_model;
  document.getElementById("res-disclaimer").textContent = result.disclaimer;

  updateGauge(result.predicted_score, result.predicted_grade);
  renderGradeScale(result.predicted_score, result.grading_scheme);
  drawProfileChart(payload);
  renderWhatIf(payload, result.predicted_score);
  renderAdvice(result.advice);
});

document.getElementById("grading-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const statusEl = document.getElementById("grading-status");
  statusEl.className = "alert hidden";

  const inputs = document.querySelectorAll("#grading-fields input[data-grade]");
  const scheme = Array.from(inputs).map((input) => ({
    grade: input.dataset.grade,
    min_score: parseFloat(input.value),
  }));
  scheme.push({ grade: "F", min_score: 0 });

    const thresholds = scheme.filter((r) => r.grade !== "F").map((r) => r.min_score);
    const sortedDesc = [...thresholds].sort((a, b) => b - a);
    if (
      thresholds.some((v) => Number.isNaN(v) || v <= 0 || v > 100) ||
      JSON.stringify(thresholds) !== JSON.stringify(sortedDesc) ||
      new Set(thresholds).size !== thresholds.length
    ) {
      statusEl.className = "alert error";
      statusEl.textContent = "Thresholds from O down to D must be strictly decreasing (> 0 and <= 100).";
      return;
    }

    if (apiAvailable) {
      const res = await fetch("/api/grading-scheme", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ scheme }),
      });
      const data = await res.json();
      if (!res.ok) {
        statusEl.className = "alert error";
        statusEl.textContent = data.detail || "Could not update grading scheme.";
        return;
      }
      statusEl.className = "alert success";
      statusEl.textContent = data.message;
      renderGradingEditor(data.grading_scheme);
    } else {
      localStorage.setItem("grading_scheme", JSON.stringify(scheme));
      statusEl.className = "alert success";
      statusEl.textContent = "Grading scheme saved in browser.";
      renderGradingEditor(scheme);
    }

    document.getElementById("predict-form").dispatchEvent(new Event("submit"));
  });

document.getElementById("reset-grading-btn").addEventListener("click", async () => {
  const statusEl = document.getElementById("grading-status");
  if (apiAvailable) {
    const res = await fetch("/api/grading-scheme/reset", { method: "POST" });
    const data = await res.json();
    statusEl.className = "alert success";
    statusEl.textContent = data.message;
    renderGradingEditor(data.grading_scheme);
  } else {
    localStorage.removeItem("grading_scheme");
    statusEl.className = "alert success";
    statusEl.textContent = "Grading scheme reset to default.";
    renderGradingEditor(DEFAULT_GRADING_SCHEME);
  }
  document.getElementById("predict-form").dispatchEvent(new Event("submit"));
});

window.addEventListener("resize", () => {
  if (lastInputs) drawProfileChart(lastInputs);
});

initApp();
