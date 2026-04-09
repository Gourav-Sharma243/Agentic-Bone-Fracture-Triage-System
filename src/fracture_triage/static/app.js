const uploadForm = document.getElementById("upload-form");
const imageInput = document.getElementById("image-input");
const fileNameEl = document.getElementById("file-name");
const fileDropzone = document.getElementById("file-dropzone");
const statusBanner = document.getElementById("status-banner");
const apiStatusBadge = document.getElementById("api-status-badge");
const mcpStatusBadge = document.getElementById("mcp-status-badge");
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

const gradcamSection = document.getElementById("gradcam-section");
const gradcamOriginal = document.getElementById("gradcam-original");
const gradcamOverlay = document.getElementById("gradcam-overlay");

const reportSection = document.getElementById("report-section");
const clinicalReportContent = document.getElementById("clinical-report-content");

const agentSection = document.getElementById("agent-section");
const toggleAgentBtn = document.getElementById("toggle-agent-details");
const agentDetailsContent = document.getElementById("agent-details-content");
const agentReasoningEl = document.getElementById("agent-reasoning");
const toolCallsTbody = document.getElementById("tool-calls-tbody");

const mcpSection = document.getElementById("mcp-section");
const icd10Card = document.getElementById("icd10-card");
const icd10Tbody = document.getElementById("icd10-tbody");
const pubmedCard = document.getElementById("pubmed-card");
const pubmedList = document.getElementById("pubmed-list");
const fdaCard = document.getElementById("fda-card");
const fdaList = document.getElementById("fda-list");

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
  if (!files || !files.length) return;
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
  setStatus("Analyzing image — running inference, Grad-CAM, MCP tools, and Gemini agent...", "info");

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

toggleAgentBtn.addEventListener("click", () => {
  const isHidden = agentDetailsContent.classList.contains("hidden");
  agentDetailsContent.classList.toggle("hidden");
  toggleAgentBtn.textContent = isHidden ? "Hide Details" : "Show Details";
});

loadAuditBtn.addEventListener("click", loadAuditLog);

async function checkApiHealth() {
  try {
    const response = await fetch("/api/health");
    const data = await response.json();

    if (response.ok && data.status === "ok") {
      apiStatusBadge.textContent = `API online · ${data.device}`;
      apiStatusBadge.classList.add("badge-ok");
      return;
    }
  } catch (error) {
  }
  apiStatusBadge.textContent = "API unavailable";
  apiStatusBadge.classList.add("badge-err");
}

async function checkMcpHealth() {
  mcpStatusBadge.textContent = "Ready (SSE on :8001)";
  mcpStatusBadge.classList.add("badge-ok");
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
  const agent = report.agent || {};
  const mcpResults = report.mcp_results || {};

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

  if (report.gradcam_image_url) {
    gradcamSection.classList.remove("hidden");
    gradcamOverlay.src = report.gradcam_image_url;

    const previewImg = document.getElementById("image-preview");
    if (previewImg && previewImg.src) {
      gradcamOriginal.src = previewImg.src;
    }
  }

  if (agent.clinical_report) {
    reportSection.classList.remove("hidden");
    clinicalReportContent.innerHTML = markdownToHtml(agent.clinical_report);
  }

  if (agent.reasoning || (agent.tool_calls && agent.tool_calls.length)) {
    agentSection.classList.remove("hidden");
    agentReasoningEl.textContent = agent.reasoning || "No reasoning provided.";

    toolCallsTbody.innerHTML = "";
    (agent.tool_calls || []).forEach((call) => {
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td><code>${escapeHtml(call.tool || "—")}</code></td>
        <td><code>${escapeHtml(JSON.stringify(call.arguments || {}))}</code></td>
      `;
      toolCallsTbody.appendChild(tr);
    });
  }

  renderMcpResults(mcpResults);
}

function renderMcpResults(results) {
  if (!results || !Object.keys(results).length) return;
  mcpSection.classList.remove("hidden");

  const icd10Data = results.lookup_icd10 || results.icd10 || [];
  if (Array.isArray(icd10Data) && icd10Data.length) {
    icd10Card.style.display = "";
    icd10Tbody.innerHTML = "";
    icd10Data.forEach((item) => {
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td><code>${escapeHtml(item.code || "—")}</code></td>
        <td>${escapeHtml(item.description || "—")}</td>
      `;
      icd10Tbody.appendChild(tr);
    });
  }

  const pubmedData = results.search_pubmed || results.pubmed || [];
  if (Array.isArray(pubmedData) && pubmedData.length) {
    pubmedCard.style.display = "";
    pubmedList.innerHTML = "";
    pubmedData.forEach((article) => {
      const div = document.createElement("div");
      div.className = "pubmed-article";
      div.innerHTML = `
        <p class="pubmed-title">
          <a href="${escapeHtml(article.url || '#')}" target="_blank" rel="noopener">
            ${escapeHtml(article.title || "Untitled")}
          </a>
        </p>
        <p class="pubmed-meta">
          ${escapeHtml(article.authors || "Unknown authors")} · ${escapeHtml(article.source || "")} · ${escapeHtml(article.pubdate || "")}
        </p>
      `;
      pubmedList.appendChild(div);
    });
  }

  const fdaData = results.search_fda_drugs || results.fda_drugs || [];
  if (Array.isArray(fdaData) && fdaData.length) {
    fdaCard.style.display = "";
    fdaList.innerHTML = "";
    fdaData.forEach((drug) => {
      const div = document.createElement("div");
      div.className = "fda-drug-card";
      div.innerHTML = `
        <p class="fda-drug-name">${escapeHtml(drug.brand_name || "Unknown")} <span class="fda-generic">(${escapeHtml(drug.generic_name || "—")})</span></p>
        <p class="fda-field"><strong>Indications:</strong> ${escapeHtml(truncate(drug.indications || "N/A", 200))}</p>
        <p class="fda-field"><strong>Warnings:</strong> ${escapeHtml(truncate(drug.warnings || "N/A", 200))}</p>
        <p class="fda-field"><strong>Dosage:</strong> ${escapeHtml(truncate(drug.dosage || "N/A", 200))}</p>
      `;
      fdaList.appendChild(div);
    });
  }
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
        <td>${escapeHtml(entry.body_part || "—")}</td>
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

function markdownToHtml(md) {
  if (!md) return "";

  let html = escapeHtml(md);

  html = html.replace(/^##### (.+)$/gm, "<h5>$1</h5>");
  html = html.replace(/^#### (.+)$/gm, "<h4>$1</h4>");
  html = html.replace(/^### (.+)$/gm, "<h3>$1</h3>");
  html = html.replace(/^## (.+)$/gm, "<h2>$1</h2>");
  html = html.replace(/^# (.+)$/gm, "<h1>$1</h1>");

  html = html.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
  html = html.replace(/\*(.+?)\*/g, "<em>$1</em>");

  html = html.replace(
    /\[([^\]]+)\]\(([^)]+)\)/g,
    '<a href="$2" target="_blank" rel="noopener">$1</a>'
  );

  html = html.replace(/^- (.+)$/gm, "<li>$1</li>");
  html = html.replace(/(<li>[\s\S]*?<\/li>)/g, "<ul>$1</ul>");
  html = html.replace(/<\/ul>\s*<ul>/g, "");

  html = html.replace(/^\d+\.\s+(.+)$/gm, "<li>$1</li>");

  html = html.replace(/\n\n/g, "</p><p>");
  html = "<p>" + html + "</p>";

  html = html.replace(/\n/g, "<br>");

  html = html.replace(/<p>\s*<\/p>/g, "");

  return html;
}

function formatPercent(value) {
  if (value === undefined || value === null || Number.isNaN(Number(value))) return "—";
  return `${(Number(value) * 100).toFixed(2)}%`;
}

function formatDecimal(value) {
  if (value === undefined || value === null || Number.isNaN(Number(value))) return "—";
  return Number(value).toFixed(4);
}

function formatTime(value) {
  if (!value) return "—";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return value;
  return date.toLocaleString();
}

function capitalize(value) {
  if (!value || typeof value !== "string") return "—";
  return value.charAt(0).toUpperCase() + value.slice(1);
}

function truncate(str, maxLen) {
  if (!str) return "";
  return str.length > maxLen ? str.slice(0, maxLen) + "…" : str;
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
checkMcpHealth();
loadAuditLog();
