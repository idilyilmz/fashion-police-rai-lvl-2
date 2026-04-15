const startBtn = document.getElementById("startBtn");
const stopBtn = document.getElementById("stopBtn");
const snapshotBtn = document.getElementById("snapshotBtn");
const statusText = document.getElementById("statusText");
const errorDiv = document.getElementById("error");
const feedPlaceholder = document.getElementById("feedPlaceholder");
const cameraFeed = document.getElementById("cameraFeed");
const loadingDiv = document.getElementById("loading");
const resultsDiv = document.getElementById("results");
const predictionCard = document.getElementById("predictionCard");

const BASE_URL = window.location.origin;
const DIRECTIONS = ["Finance", "Corporate", "Research", "Startup", "Creative"];
let lastPrediction = null;

function formatPercent(value) {
    return `${(Number(value) * 100).toFixed(1)}%`;
}

function renderRanking(data) {
    const top1 = data.predicted_direction;

    const topPrediction = document.getElementById("topPrediction");
    topPrediction.innerHTML = top1
        ? `<div class="top-chip">Prediction: ${top1}</div>`
        : "<div class=\"top-chip\">No direction predicted</div>";
}

function renderDetectedItems(data) {
    const items = data.detected_items || [];
    const container = document.getElementById("detectedItems");

    if (!items.length) {
        container.innerHTML = "<p class=\"detected-items-title\">Detected items: none</p>";
        return;
    }

    const chips = items
        .slice(0, 8)
        .map((item) => {
            return `<span class="item-chip">${item.class_name} (${formatPercent(item.confidence)})</span>`;
        })
        .join("");

    container.innerHTML = `<p class="detected-items-title">Detected items</p><div class="item-chip-wrap">${chips}</div>`;
}

async function runPrediction() {
    snapshotBtn.disabled = true;
    loadingDiv.style.display = "block";
    resultsDiv.style.display = "none";
    predictionCard.style.display = "none";
    errorDiv.style.display = "none";

    try {
        const snapshotResponse = await fetch(`${BASE_URL}/camera/snapshot`);
        if (!snapshotResponse.ok) {
            throw new Error(`Failed to take picture. Server responded with ${snapshotResponse.status}. Is stream online?`);
        }

        const blob = await snapshotResponse.blob();
        if (blob.size === 0) {
            throw new Error("Failed to capture specific frame");
        }

        document.getElementById("originalImage").src = URL.createObjectURL(blob);

        const formData = new FormData();
        formData.append("file", blob, "snapshot.jpg");

        const response = await fetch("/work-direction/predict", {
            method: "POST",
            body: formData,
        });

        if (!response.ok) {
            let errorMessage = "Work direction prediction failed.";
            try {
                const err = await response.json();
                errorMessage = err.detail || errorMessage;
            } catch {
                errorMessage = await response.text();
            }
            throw new Error(errorMessage);
        }

        const data = await response.json();
        lastPrediction = data;
        const annotatedSrc = `data:image/png;base64,${data.annotated_image}`;

        document.getElementById("annotatedImage").src = annotatedSrc;
        document.getElementById("downloadAnnotated").href = annotatedSrc;

        document.getElementById("styleNote").textContent =
            data.note || "Style-based estimate based on segmented clothing features";
        document.getElementById("explanation").textContent = data.explanation || "";

        renderRanking(data);
        renderDetectedItems(data);
        renderFeedbackButtons(data.predicted_direction);

        resultsDiv.style.display = "flex";
        predictionCard.style.display = "block";
    } catch (err) {
        errorDiv.textContent = `Error: ${err.message}`;
        errorDiv.style.display = "block";
    } finally {
        loadingDiv.style.display = "none";
        snapshotBtn.disabled = false;
    }
}

function renderFeedbackButtons(predictedDirection) {
    const section = document.getElementById("feedbackSection");
    const container = document.getElementById("feedbackButtons");
    const status = document.getElementById("feedbackStatus");

    status.textContent = "";
    container.innerHTML = "";

    if (!predictedDirection) {
        section.style.display = "none";
        return;
    }

    const correctBtn = document.createElement("button");
    correctBtn.className = "upload-button feedback-btn";
    correctBtn.textContent = `AI is juist (${predictedDirection})`;
    correctBtn.addEventListener("click", () => submitFeedback(predictedDirection, true));
    container.appendChild(correctBtn);

    DIRECTIONS.filter((direction) => direction !== predictedDirection).forEach((direction) => {
        const btn = document.createElement("button");
        btn.className = "upload-button feedback-btn";
        btn.textContent = direction;
        btn.addEventListener("click", () => submitFeedback(direction, false));
        container.appendChild(btn);
    });

    section.style.display = "block";
}

async function submitFeedback(selectedDirection, aiCorrect) {
    if (!lastPrediction || !lastPrediction.predicted_direction) {
        return;
    }

    const status = document.getElementById("feedbackStatus");
    status.textContent = "Feedback opslaan...";

    try {
        const response = await fetch("/work-direction/feedback", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                predicted_direction: lastPrediction.predicted_direction,
                selected_direction: selectedDirection,
                ai_correct: aiCorrect,
            }),
        });

        if (!response.ok) {
            let message = "Feedback kon niet worden opgeslagen.";
            try {
                const err = await response.json();
                message = err.detail || message;
            } catch {
                message = await response.text();
            }
            throw new Error(message);
        }

        status.textContent = `Feedback opgeslagen: ${selectedDirection}`;
    } catch (err) {
        status.textContent = `Feedback fout: ${err.message}`;
    }
}

async function checkStatus() {
    try {
        const response = await fetch(`${BASE_URL}/camera/status`);
        const data = await response.json();
        updateUI(data.is_streaming);
    } catch {
        showError("Failed to fetch camera status");
        updateUI(false);
    }
}

async function startStream() {
    errorDiv.style.display = "none";
    updateUI(true);
}

async function stopStream() {
    errorDiv.style.display = "none";
    try {
        const response = await fetch(`${BASE_URL}/camera/stop`, { method: "POST" });
        const data = await response.json();
        if (response.ok) {
            updateUI(false);
        } else {
            showError(data.message || "Failed to stop stream");
        }
    } catch {
        showError("Network error: Could not connect to API");
    }
}

function updateUI(isStreaming) {
    if (isStreaming) {
        statusText.textContent = "Online";
        statusText.className = "status-online";
        startBtn.disabled = true;
        stopBtn.disabled = false;
        snapshotBtn.disabled = false;

        feedPlaceholder.style.display = "none";
        cameraFeed.style.display = "block";

        if (!cameraFeed.src || !cameraFeed.src.includes("/camera/start?disable_standing=true")) {
            cameraFeed.src = `${BASE_URL}/camera/start?disable_standing=true&_t=${Date.now()}`;
        }
    } else {
        statusText.textContent = "Offline";
        statusText.className = "status-offline";
        startBtn.disabled = false;
        stopBtn.disabled = true;
        snapshotBtn.disabled = true;

        feedPlaceholder.style.display = "flex";
        cameraFeed.style.display = "none";
        cameraFeed.src = "";
    }
}

function showError(message) {
    errorDiv.textContent = message;
    errorDiv.style.display = "block";
    setTimeout(() => {
        errorDiv.style.display = "none";
    }, 5000);
}

startBtn.addEventListener("click", startStream);
stopBtn.addEventListener("click", stopStream);
snapshotBtn.addEventListener("click", runPrediction);
cameraFeed.addEventListener("click", runPrediction);
document.addEventListener("DOMContentLoaded", checkStatus);
