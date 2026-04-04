const uploadForm = document.getElementById("upload-form");
const imageInput = document.getElementById("image-input");
const statusEl = document.getElementById("status");
const resultsPanel = document.getElementById("results-panel");
const auditPanel = document.getElementById("audit-panel");
const loadAuditBtn = document.getElementById("load-audit-btn");

uploadForm.addEventListener("submit", async (event) => {
  event.preventDefault();

  if (!imageInput.files.length) {
    statusEl.textContent = "Please choose an image first.";
    return;
  }

  const formData = new FormData();
  formData.append("image", imageInput.files[0]);

  statusEl.textContent = "Analyzing...";
  resultsPanel.textContent = "";

  try {
    const response = await fetch("/api/analyze", {
      method: "POST",
      body: formData,
    });

    const data = await response.json();
    resultsPanel.textContent = JSON.stringify(data, null, 2);

    if (response.ok) {
      statusEl.textContent = "Analysis complete.";
    } else {
      statusEl.textContent = "Analysis failed.";
    }
  } catch (error) {
    statusEl.textContent = "Request failed.";
    resultsPanel.textContent = String(error);
  }
});

loadAuditBtn.addEventListener("click", loadAuditLog);

async function loadAuditLog() {
  auditPanel.textContent = "Loading audit log...";
  try {
    const response = await fetch("/api/audit-log");
    const data = await response.json();
    auditPanel.textContent = JSON.stringify(data, null, 2);
  } catch (error) {
    auditPanel.textContent = String(error);
  }
}