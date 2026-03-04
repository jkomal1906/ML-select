let predictionChart; // global chart variable
// =============================
// CONFIG
// =============================
const BASE_URL = "http://127.0.0.1:8000";
const PREDICT_URL = `${BASE_URL}/predict/run`;
const FILES_URL = `${BASE_URL}/predict/files`;
const UPLOAD_URL = `${BASE_URL}/predict/upload`;

// =============================
// ELEMENTS
// =============================
const datasetSelect = document.getElementById("datasetSelect");
const modelSelect = document.getElementById("modelSelect");
const predictBtn = document.getElementById("predictBtn");
const resultsSection = document.getElementById("predictionResultsSection");
const resultsTableBody = document.getElementById("predictionResultsTableBody");
const loading = document.getElementById("loading");

const uploadForm = document.getElementById("uploadForm");
const uploadInput = document.getElementById("predictionFile");
const uploadStatus = document.getElementById("uploadStatus");

const summaryCard = document.getElementById("predictionSummary");
const summaryProblemType = document.getElementById("summaryProblemType");
const summaryTotal = document.getElementById("summaryTotal");
const summaryLatency = document.getElementById("summaryLatency");
const downloadBtn = document.getElementById("downloadBtn");

let lastDownloadFile = null;

// =============================
// LOAD DATASETS & MODELS
// =============================
async function loadDatasetsAndModels() {
    try {
        const res = await fetch(FILES_URL);
        const data = await res.json();

        datasetSelect.innerHTML = `<option value="">-- Select Dataset --</option>`;
        data.datasets.forEach(file => {
            datasetSelect.innerHTML += `<option value="${file}">${file}</option>`;
        });

        modelSelect.innerHTML = `<option value="">-- Select Model --</option>`;
        data.models.forEach(model => {
            modelSelect.innerHTML += `<option value="${model}">${model}</option>`;
        });

    } catch (err) {
        console.error("Error loading datasets/models:", err);
        alert("Failed to load datasets and models.");
    }
}

// =============================
// UPLOAD DATASET
// =============================
uploadForm.addEventListener("submit", async (e) => {
    e.preventDefault();

    const file = uploadInput.files[0];
    if (!file) return alert("Please select a CSV file");

    const formData = new FormData();
    formData.append("file", file);

    uploadStatus.innerHTML = "Uploading...";

    try {
        const res = await fetch(UPLOAD_URL, {
            method: "POST",
            body: formData
        });

        const data = await res.json();

        if (!res.ok) throw new Error(data.detail || "Upload failed");

        uploadStatus.innerHTML = `<span class="text-success">${data.message}</span>`;
        uploadInput.value = "";
        await loadDatasetsAndModels();

    } catch (err) {
        console.error(err);
        uploadStatus.innerHTML = `<span class="text-danger">${err.message}</span>`;
    }
});

// =============================
// RUN PREDICTION
// =============================
predictBtn.addEventListener("click", async () => {

    const dataset = datasetSelect.value;
    const modelName = modelSelect.value;

    if (!dataset || !modelName) {
        alert("Please select both dataset and model.");
        return;
    }

    // Reset UI
    loading.classList.remove("d-none");
    resultsSection.classList.add("d-none");
    summaryCard.classList.add("d-none");
    resultsTableBody.innerHTML = "";
    downloadBtn.classList.add("d-none");
    lastDownloadFile = null;

    try {

        const payload = {
            file_name: dataset,
            model_name: modelName,
            return_proba: true,
            download: false
        };

        const res = await fetch(PREDICT_URL, {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify(payload)
        });

        const data = await res.json();

        if (!res.ok) {
            throw new Error(data.detail || "Prediction failed");
        }

        displayResults(data);

    } catch (err) {
        console.error("Prediction error:", err);
        alert("Prediction failed: " + err.message);
    } finally {
        loading.classList.add("d-none");
    }
});

// =============================
// DISPLAY RESULTS
// =============================
function displayResults(data) {

    console.log("Prediction Response:", data);

    // Summary
    summaryProblemType.textContent = data.problem_type;
    summaryTotal.textContent = data.total_predictions;
    summaryLatency.textContent = data.latency_ms;

    summaryCard.classList.remove("d-none");

    const predictions = data.sample_predictions || [];
    const probabilities = data.sample_probabilities;

    if (predictions.length === 0) {
        resultsTableBody.innerHTML = `
            <tr>
                <td colspan="3" class="text-center">No predictions returned.</td>
            </tr>
        `;
    } else {
        predictions.forEach((p, index) => {

            let probaCell = "—";

            if (probabilities && probabilities[index]) {
                probaCell = Object.entries(probabilities[index])
                    .map(([cls, prob]) => `${cls}: ${(prob * 100).toFixed(2)}%`)
                    .join(" | ");
            }

            resultsTableBody.innerHTML += `
                <tr>
                    <td>${index + 1}</td>
                    <td>${p}</td>
                    <td>${probaCell}</td>
                </tr>
            `;
        });
    }

    resultsSection.classList.remove("d-none");

    // Save download file
    lastDownloadFile = data.download_file;
    downloadBtn.classList.remove("d-none");
}

// =============================
// DOWNLOAD FILE (FIXED PATH)
// =============================
downloadBtn.addEventListener("click", () => {

    if (!lastDownloadFile) return;

    // 🔥 Correct mounted path from main.py
    window.open(`${BASE_URL}/data_Raw/${lastDownloadFile}`, "_blank");
});

// =============================
// INIT
// =============================
loadDatasetsAndModels();
