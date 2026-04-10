const uploadForm = document.getElementById("upload-form");
const imageInput = document.getElementById("image-input");
const fileDropzone = document.getElementById("file-dropzone");
const previewStrip = document.getElementById("preview-strip");
const imagePreview = document.getElementById("image-preview");
const fileNameEl = document.getElementById("file-name");
const clearBtn = document.getElementById("clear-btn");
const analyzeBtn = document.getElementById("analyze-btn");
const btnText = analyzeBtn.querySelector(".btn-text");
const btnLoader = document.getElementById("btn-loader");
const statusMsg = document.getElementById("status-msg");

const resultsSection = document.getElementById("results");
const verdictEl = document.getElementById("verdict");
const ringFill = document.getElementById("ring-fill");
const ringLabel = document.getElementById("ring-label");
const thresholdVal = document.getElementById("threshold-val");
const triageVal = document.getElementById("triage-val");
const bodyVal = document.getElementById("body-val");
const gradcamRow = document.getElementById("gradcam-row");
const gradcamOriginal = document.getElementById("gradcam-original");
const gradcamOverlay = document.getElementById("gradcam-overlay");
const agentReportBody = document.getElementById("agent-report-body");

let currentPreviewUrl = null;

imageInput.addEventListener("change", syncFile);

clearBtn.addEventListener("click", () => {
  imageInput.value = "";
  syncFile();
});

["dragenter", "dragover"].forEach((e) => {
  fileDropzone.addEventListener(e, (ev) => {
    ev.preventDefault();
    fileDropzone.classList.add("is-active");
  });
});

["dragleave", "drop"].forEach((e) => {
  fileDropzone.addEventListener(e, (ev) => {
    ev.preventDefault();
    fileDropzone.classList.remove("is-active");
  });
});

fileDropzone.addEventListener("drop", (ev) => {
  const files = ev.dataTransfer?.files;
  if (!files || !files.length) return;
  imageInput.files = files;
  syncFile();
});

function syncFile() {
  const file = imageInput.files[0];
  if (!file) {
    if (currentPreviewUrl) { URL.revokeObjectURL(currentPreviewUrl); currentPreviewUrl = null; }
    previewStrip.classList.add("hidden");
    fileDropzone.classList.remove("hidden");
    return;
  }

  if (currentPreviewUrl) URL.revokeObjectURL(currentPreviewUrl);
  currentPreviewUrl = URL.createObjectURL(file);

  fileNameEl.textContent = file.name;
  imagePreview.src = currentPreviewUrl;

  previewStrip.classList.remove("hidden");
  fileDropzone.classList.add("hidden");
}

uploadForm.addEventListener("submit", async (ev) => {
  ev.preventDefault();

  if (!imageInput.files.length) {
    setStatus("Select an X-ray image first.", "info");
    imageInput.click();
    return;
  }

  const formData = new FormData();
  formData.append("image", imageInput.files[0]);

  setBusy(true);
  setStatus("Running inference and agent analysis…", "info");

  try {
    const res = await fetch("/api/analyze", { method: "POST", body: formData });
    const data = await res.json();

    if (!res.ok || !data.success) {
      setStatus(data.error || "Analysis failed.", "error");
      return;
    }

    renderResults(data);
    clearStatus();
  } catch (err) {
    setStatus(`Request failed: ${err}`, "error");
  } finally {
    setBusy(false);
  }
});

function renderResults(payload) {
  const report = payload.report || {};
  const agent = report.agent || {};

  resultsSection.classList.remove("hidden");

  resultsSection.scrollIntoView({ behavior: "smooth", block: "start" });

  const predicted = report.predicted_class || "—";
  verdictEl.textContent = predicted;
  verdictEl.className = "verdict " + (predicted === "fractured" ? "fractured" : "not-fractured");

  const prob = report.fracture_probability ?? 0;
  const pct = (prob * 100).toFixed(1);
  const circumference = 2 * Math.PI * 34;
  const offset = circumference * (1 - prob);
  ringFill.style.strokeDashoffset = offset;
  ringLabel.textContent = `${pct}%`;

  if (predicted === "fractured") {
    ringFill.style.stroke = "var(--danger)";
  } else {
    ringFill.style.stroke = "var(--accent)";
  }

  thresholdVal.textContent = report.threshold_used != null
    ? Number(report.threshold_used).toFixed(4)
    : "—";

  const triage = report.triage_level || "—";
  triageVal.textContent = capitalize(triage);
  triageVal.className = "detail-val triage-" + triage;

  bodyVal.textContent = report.body_part || "unknown";

  if (report.gradcam_image_url) {
    gradcamRow.classList.remove("hidden");
    gradcamOverlay.src = report.gradcam_image_url;

    if (imagePreview.src) {
      gradcamOriginal.src = imagePreview.src;
    }
  }

  if (agent.clinical_report) {
    agentReportBody.innerHTML = markdownToHtml(agent.clinical_report);
  } else if (agent.reasoning) {
    agentReportBody.innerHTML = `<p>${escapeHtml(agent.reasoning)}</p>`;
  } else {
    agentReportBody.innerHTML = `<p class="placeholder-text">No agent report available.</p>`;
  }
}

function setBusy(busy) {
  analyzeBtn.disabled = busy;
  btnText.textContent = busy ? "Analyzing…" : "Analyze";
  btnLoader.classList.toggle("hidden", !busy);
}

function setStatus(msg, type) {
  statusMsg.textContent = msg;
  statusMsg.className = "status-msg " + (type || "info");
}

function clearStatus() {
  statusMsg.className = "status-msg hidden";
}

function capitalize(s) {
  if (!s || typeof s !== "string") return "—";
  return s.charAt(0).toUpperCase() + s.slice(1);
}

function escapeHtml(val) {
  return String(val)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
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
