const uploadForm = document.getElementById("upload-form");
const imageInput = document.getElementById("image-input");
const fileNameEl = document.getElementById("file-name");
const statusBanner = document.getElementById("status-banner");
const apiStatusBadge = document.getElementById("api-status-badge");

const emptyState = document.getElementById("empty-state");
const resultsContent = document.getElementById("results-content");

const triagePill = document.getElementById("triage-pill");
const predictedClassEl = document.getElementById("predicted-class");
const fractureProbabilityEl = document.getElementById("fracture-probability");
const thresholdUsedEl = document.getElementById("threshold-used");
const bodyPartEl = document.getElementById("body-part");
const requestIdEl = document.getElementById("request-id");
const recommendationEl = document.getElementById("recommendation");
const notesListEl = document.getElementById("notes-list");
const gradcamStatusEl = document.getElementById("gradcam-status");
const mcpResultsEl = document.getElementById("mcp-results");

const loadAuditBtn = document.getElementById("load-audit-btn");
const auditEmptyState = document.getElementById("audit-empty-state");
const auditTableWrap = document.getElementById("audit-table-wrap");
const auditTbody = document.getElementById("audit-tbody");

imageInput.addEventListener("change", () => {
  fileNameEl.textContent = imageInput.files.length
    ? imageInput.files[0].name
    : "No file selected";
});

uploadForm.addEventListener("submit", async (event) => {
  event.preventDefault();

  if (!imageInput.files.length) {
    setStatus("Please choose an image first.", "error");
    return;
  }

  const formData = new FormData();
  formData.append("image", imageInput.files[0]);

  setStatus("Analyzing image...", "info");

  try {
    const response = await fetch("/api/analyze", {
      method: "POST",
      body: formData,
    });

    const data = await response.json();

    if (!response.ok || !data.success) {
      setStatus(data.error || "Analysis failed.", "error");
      return;
    }

    renderReport(data);
    setStatus("Analysis complete.", "success");
    loadAuditLog();
  } catch (error) {
    setStatus(`Request failed: ${error}`, "error");
  }
});

loadAuditBtn.addEventListener("click", loadAuditLog);

async function checkApiHealth() {
  try {
    const response = await fetch("/api/health");
    const data = await response.json();

    if (response.ok && data.status === "ok") {
      apiStatusBadge.textContent = `API online · ${data.device}`;
      return;
    }
  } catch (error) {
    // fall through
  }

  apiStatusBadge.textContent = "API unavailable";
}

function setStatus(message, type) {
  statusBanner.textContent = message;
  statusBanner.classList.remove("hidden", "status-info", "status-success", "status-error");

  if (type === "success") {
    statusBanner.classList.add("status-success");
  } else if (type === "error") {
    statusBanner.classList.add("status-error");
  } else {
    statusBanner.classList.add("status-info");
  }
}

function renderReport(payload) {
  const report = payload.report || {};

  emptyState.classList.add("hidden");
  resultsContent.classList.remove("hidden");

  const triageLevel = report.triage_level || "unknown";
  triagePill.textContent = capitalize(triageLevel);
  triagePill.className = `triage-pill ${triageLevel}`;

  predictedClassEl.textContent = report.predicted_class || "—";
  fractureProbabilityEl.textContent = formatPercent(report.fracture_probability);
  thresholdUsedEl.textContent = formatDecimal(report.threshold_used);
  bodyPartEl.textContent = report.body_part || "unknown";
  requestIdEl.textContent = payload.request_id || "—";
  recommendationEl.textContent = report.recommendation || "—";

  notesListEl.innerHTML = "";
  const notes = Array.isArray(report.notes) ? report.notes : [];
  if (!notes.length) {
    const li = document.createElement("li");
    li.textContent = "No notes available.";
    notesListEl.appendChild(li);
  } else {
    notes.forEach((note) => {
      const li = document.createElement("li");
      li.textContent = note;
      notesListEl.appendChild(li);
    });
  }

  gradcamStatusEl.textContent = report.gradcam_image_url
    ? `Available at: ${report.gradcam_image_url}`
    : "Not integrated yet.";

  const mcpResults = report.mcp_results || {};
  const hasMcpResults = Object.keys(mcpResults).length > 0;
  mcpResultsEl.textContent = hasMcpResults
    ? JSON.stringify(mcpResults, null, 2)
    : "No MCP data returned.";
}

async function loadAuditLog() {
  try {
    const response = await fetch("/api/audit-log");
    const data = await response.json();

    const entries = Array.isArray(data.entries) ? data.entries : [];

    if (!entries.length) {
      auditEmptyState.classList.remove("hidden");
      auditTableWrap.classList.add("hidden");
      auditTbody.innerHTML = "";
      return;
    }

    auditEmptyState.classList.add("hidden");
    auditTableWrap.classList.remove("hidden");
    auditTbody.innerHTML = "";

    const newestFirst = [...entries].reverse();

    newestFirst.forEach((entry) => {
      const tr = document.createElement("tr");

      tr.innerHTML = `
        <td>${escapeHtml(formatTime(entry.timestamp_utc))}</td>
        <td>${escapeHtml(entry.image_filename || "—")}</td>
        <td>${escapeHtml(entry.predicted_class || "—")}</td>
        <td>${escapeHtml(formatPercent(entry.fracture_probability))}</td>
        <td>${escapeHtml(capitalize(entry.triage_level || "—"))}</td>
      `;

      auditTbody.appendChild(tr);
    });
  } catch (error) {
    auditEmptyState.classList.remove("hidden");
    auditEmptyState.textContent = `Could not load audit log: ${error}`;
    auditTableWrap.classList.add("hidden");
  }
}

function formatPercent(value) {
  if (value === undefined || value === null || Number.isNaN(Number(value))) {
    return "—";
  }
  return `${(Number(value) * 100).toFixed(2)}%`;
}

function formatDecimal(value) {
  if (value === undefined || value === null || Number.isNaN(Number(value))) {
    return "—";
  }
  return Number(value).toFixed(4);
}

function formatTime(value) {
  if (!value) {
    return "—";
  }
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) {
    return value;
  }
  return date.toLocaleString();
}

function capitalize(value) {
  if (!value || typeof value !== "string") {
    return "—";
  }
  return value.charAt(0).toUpperCase() + value.slice(1);
}

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

checkApiHealth();
loadAuditLog();