document.getElementById("uploadForm").addEventListener("submit", async function (e) {
    e.preventDefault();

    const fileInput = document.getElementById("datasetFile");
    const statusDiv = document.getElementById("uploadStatus");

    statusDiv.innerHTML = "";

    // Validation
    if (fileInput.files.length === 0) {
        statusDiv.innerHTML = "<span class='text-danger'>Please select a file.</span>";
        return;
    }

    const file = fileInput.files[0];

    if (!file.name.toLowerCase().endsWith(".csv")) {
        statusDiv.innerHTML = "<span class='text-danger'>Only CSV files are allowed.</span>";
        fileInput.value = "";
        return;
    }

    if (file.size > 5 * 1024 * 1024) {
        statusDiv.innerHTML = "<span class='text-danger'>File size must be less than 5MB.</span>";
        return;
    }

    statusDiv.innerHTML = `<div class="text-info">Uploading dataset...</div>`;

    const formData = new FormData();
    formData.append("file", file);  // MUST be 'file'

    try {
        const response = await fetch("http://localhost:8000/dataset/upload", {
            method: "POST",
            body: formData
        });

        // SHOW REAL BACKEND ERROR
        if (!response.ok) {
            const err = await response.json();
            throw new Error(err.detail || "Upload failed");
        }

        const data = await response.json();

        // Success UI
        statusDiv.innerHTML = `
            <div class="text-success fw-semibold">
                ${data.message || "Dataset uploaded successfully ✔"}
            </div>
        `;

        // Save filename for training step
        localStorage.setItem("uploaded_dataset", data.file_name);

        fileInput.value = "";

    } catch (error) {
        console.error("Upload error:", error);

        statusDiv.innerHTML = `
            <div class="text-danger fw-semibold">
                ${error.message}
            </div>
        `;
    }
});
