const API_BASE = "http://127.0.0.1:8000";

const datasetSelect = document.getElementById("datasetSelect");
const targetColumnSelect = document.getElementById("targetColumn");
const trainBtn = document.getElementById("trainBtn");
const resultsSection = document.getElementById("resultsSection");
const resultsTableBody = document.getElementById("resultsTableBody");
const loading = document.getElementById("loading");

let currentDataset = null;

/* ============================= */
/* LOAD DATASETS */
/* ============================= */
async function loadDatasets() {
    try {
        const res = await fetch(`${API_BASE}/dataset/list`);
        if (!res.ok) throw new Error("Failed to fetch datasets");

        const data = await res.json();

        datasetSelect.innerHTML = `<option value="">-- Select Dataset --</option>`;
        data.datasets.forEach(file => {
            const option = document.createElement("option");
            option.value = file;
            option.textContent = file;
            datasetSelect.appendChild(option);
        });

    } catch (err) {
        console.error(err);
        alert("Error loading datasets: " + err.message);
    }
}

/* ============================= */
/* LOAD COLUMNS */
/* ============================= */
datasetSelect.addEventListener("change", async () => {
    const fileName = datasetSelect.value;
    targetColumnSelect.innerHTML = `<option value="">-- Select Target Column --</option>`;
    if (!fileName) return;

    try {
        const res = await fetch(
            `${API_BASE}/dataset/columns?file_name=${encodeURIComponent(fileName)}`
        );

        if (!res.ok) throw new Error("Failed to fetch columns");

        const data = await res.json();

        data.columns.forEach(col => {
            const option = document.createElement("option");
            option.value = col;
            option.textContent = col;
            targetColumnSelect.appendChild(option);
        });

    } catch (err) {
        console.error(err);
        alert("Error loading columns: " + err.message);
    }
});

/* ============================= */
/* START TRAINING */
/* ============================= */
trainBtn.addEventListener("click", async () => {
    const fileName = datasetSelect.value;
    const targetColumn = targetColumnSelect.value;

    if (!fileName || !targetColumn) {
        alert("Please select dataset and target column.");
        return;
    }

    currentDataset = fileName;

    const selectedAlgos = Array.from(
        document.querySelectorAll("input.form-check-input:checked")
    ).map(cb => cb.value);

    if (!selectedAlgos.length) {
        alert("Select at least one algorithm.");
        return;
    }

    const payload = {
        file_name: fileName,
        target_column: targetColumn,
        selected_algorithms: selectedAlgos,
        test_size: 0.2,
        feature_selection_k: null,
        selection_metric: "accuracy"
    };

    loading.classList.remove("d-none");
    resultsSection.classList.add("d-none");
    resultsTableBody.innerHTML = "";

    // Hide best model section if exists
    const bestSection = document.getElementById("bestModelSection");
    if (bestSection) bestSection.classList.add("d-none");

    try {
        const res = await fetch(`${API_BASE}/train/train`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload)
        });

        if (!res.ok) {
            const errData = await res.json();
            throw new Error(errData.detail || "Training start failed");
        }

        pollTrainingStatus(fileName);

    } catch (err) {
        loading.classList.add("d-none");
        alert(err.message);
    }
});

/* ============================= */
/* POLLING TRAINING STATUS */
/* ============================= */
function pollTrainingStatus(datasetName) {
    const maxAttempts = 40;
    let attempts = 0;

    const interval = setInterval(async () => {
        attempts++;

        try {
            const res = await fetch(
                `${API_BASE}/train/training_status/${encodeURIComponent(datasetName)}`
            );

            if (!res.ok) throw new Error();

            const statusData = await res.json();

            if (statusData.status === "completed") {
                clearInterval(interval);
                displayResults(statusData);
                displayBestModel(statusData); // SHOW BEST MODEL HERE
            }

            if (statusData.status === "failed") {
                clearInterval(interval);
                loading.classList.add("d-none");
                alert("Training failed: " + statusData.error);
            }

            if (attempts >= maxAttempts) {
                clearInterval(interval);
                loading.classList.add("d-none");
                alert("Training timeout.");
            }

        } catch {
            clearInterval(interval);
            loading.classList.add("d-none");
            alert("Error checking training status.");
        }

    }, 3000);
}

/* ============================= */
/* DISPLAY RESULTS TABLE */
/* ============================= */
function displayResults(statusData) {
    loading.classList.add("d-none");
    resultsTableBody.innerHTML = "";

    const metrics = statusData.metrics || {};
    const bestModel = statusData.best_model;

    for (const [algo, m] of Object.entries(metrics)) {
        const row = document.createElement("tr");

        row.innerHTML = `
            <td>${algo}</td>
            <td>${m.accuracy?.toFixed(4) ?? '-'}</td>
            <td>${m.precision?.toFixed(4) ?? '-'}</td>
            <td>${m.recall?.toFixed(4) ?? '-'}</td>
            <td>${m.f1_score?.toFixed(4) ?? '-'}</td>
        `;

        if (algo === bestModel) row.classList.add("table-success");

        resultsTableBody.appendChild(row);
    }

    resultsSection.classList.remove("d-none");
}

/* ============================= */
/* DISPLAY BEST MODEL SECTION */
/* ============================= */
function displayBestModel(statusData) {
    const section = document.getElementById("bestModelSection");
    const nameElement = document.getElementById("bestModelName");
    const metricsContainer = document.getElementById("bestModelMetrics");

    if (!section) return;

    section.classList.remove("d-none");

    nameElement.innerText = statusData.best_model;

    const bestMetrics = statusData.metrics[statusData.best_model];
    metricsContainer.innerHTML = "";

    for (const key in bestMetrics) {
        const value = bestMetrics[key];

        metricsContainer.innerHTML += `
            <div class="col-md-3 mb-2">
                <div class="border rounded p-2 text-center bg-light">
                    <small class="text-muted">${key}</small>
                    <div class="fw-bold">${Number(value).toFixed(4)}</div>
                </div>
            </div>
        `;
    }

    document.getElementById("downloadBestModelBtn").onclick = function () {
        downloadBestModel(currentDataset);
    };
}

/* ============================= */
/* DOWNLOAD BEST MODEL */
/* ============================= */
async function downloadBestModel(datasetName) {
    const res = await fetch(
        `${API_BASE}/train/download_model/${encodeURIComponent(datasetName)}`
    );

    if (!res.ok) {
        alert("Failed to download model.");
        return;
    }

    const blob = await res.blob();
    const url = URL.createObjectURL(blob);

    const a = document.createElement("a");
    a.href = url;
    a.download = `${datasetName}_best_model.pkl`;
    a.click();

    URL.revokeObjectURL(url);
}

/* ============================= */
/* INIT */
/* ============================= */
loadDatasets();
