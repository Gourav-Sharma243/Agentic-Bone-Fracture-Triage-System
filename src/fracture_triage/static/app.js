const uploadForm = document.getElementById("upload-form");
const imageInput = document.getElementById("image-input");
const fileNameEl = document.getElementById("file-name");
const fileDropzone = document.getElementById("file-dropzone");
const statusBanner = document.getElementById("status-banner");
const apiStatusBadge = document.getElementById("api-status-badge");
const imagePreview = document.getElementById("image-preview");
const previewEmpty = document.getElementById("preview-empty");
const primaryButton = uploadForm.querySelector('button[type="submit"]');

const emptyState = document.getElementById("empty-state");
const resultsContent = document.getElementById("results-content");

const triagePill = document.getElementById("triage-pill");
const predictedClassEl = document.getElementById("predicted-class");
const fractureProbabilityEl = document.getElementById("fracture-probability");
const thresholdUsedEl = document.getElementById("threshold-used");
const bodyPartEl = document.getElementById("body-part");
const requestIdEl = document.getElementById("request-id");
const recommendationEl = document.getElementById("recommendation");

const loadAuditBtn = document.getElementById("load-audit-btn");
const auditEmptyState = document.getElementById("audit-empty-state");
const auditTableWrap = document.getElementById("audit-table-wrap");
const auditTbody = document.getElementById("audit-tbody");

imageInput.addEventListener("change", () => {
  syncSelectedFile();
});

["dragenter", "dragover"].forEach((eventName) => {
  fileDropzone.addEventListener(eventName, (event) => {
    event.preventDefault();
    fileDropzone.classList.add("is-active");
  });
});

["dragleave", "drop"].forEach((eventName) => {
  fileDropzone.addEventListener(eventName, (event) => {
    event.preventDefault();
    fileDropzone.classList.remove("is-active");
  });
});

fileDropzone.addEventListener("drop", (event) => {
  const files = event.dataTransfer?.files;
  if (!files || !files.length) {
    return;
  }

  imageInput.files = files;
  syncSelectedFile();
});

uploadForm.addEventListener("submit", async (event) => {
  event.preventDefault();

  if (!imageInput.files.length) {
    setStatus("Choose an image from your computer first.", "info");
    imageInput.click();
    return;
  }

  const formData = new FormData();
  formData.append("image", imageInput.files[0]);

  setBusyState(true);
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
  } finally {
    setBusyState(false);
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

function setBusyState(isBusy) {
  primaryButton.disabled = isBusy;
  primaryButton.textContent = isBusy ? "Analyzing..." : "Analyze Image";
}

function syncSelectedFile() {
  const file = imageInput.files[0];
  fileNameEl.textContent = file ? file.name : "No file selected";

  if (!file) {
    imagePreview.src = "";
    imagePreview.classList.add("hidden");
    previewEmpty.classList.remove("hidden");
    return;
  }

  const previewUrl = URL.createObjectURL(file);
  imagePreview.src = previewUrl;
  imagePreview.classList.remove("hidden");
  previewEmpty.classList.add("hidden");
  imagePreview.onload = () => URL.revokeObjectURL(previewUrl);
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
