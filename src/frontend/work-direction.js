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
const DEFAULT_LOADING_TEXT = "Running segmentation and style scoring, please wait...";
const AUTO_WAITING_TEXT = "Auto mode: raise both hands next to your head to capture.";
const AUTO_CAPTURED_TEXT = "Pose detected. Picture captured.";
let lastPrediction = null;
let autoCaptureInterval = null;
let isPredictionRunning = false;
let lastAutoCaptureAt = 0;
const AUTO_CAPTURE_INTERVAL_MS = 900;
const AUTO_CAPTURE_COOLDOWN_MS = 7000;

function setSnapshotState(state) {
    snapshotBtn.classList.remove("pose-waiting", "pose-capturing");
    if (state === "waiting") {
        snapshotBtn.classList.add("pose-waiting");
    }
    if (state === "capturing") {
        snapshotBtn.classList.add("pose-capturing");
    }
}

function setAutoFeedback(message, state) {
    loadingDiv.textContent = message;
    loadingDiv.style.display = "block";
    setSnapshotState(state);
}

function clearAutoFeedback() {
    loadingDiv.textContent = DEFAULT_LOADING_TEXT;
    loadingDiv.style.display = "none";
    setSnapshotState("idle");
}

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

function applyPredictionData(data) {
    lastPrediction = data;

    if (data.captured_image) {
        document.getElementById("originalImage").src = `data:image/png;base64,${data.captured_image}`;
    }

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
}

async function runPrediction(
    requireSurrenderPose = false,
    suppressPoseMiss = false,
    silentUi = false,
    loadingMessage = DEFAULT_LOADING_TEXT,
) {
    if (isPredictionRunning || snapshotBtn.disabled) {
        return false;
    }

    isPredictionRunning = true;
    if (!silentUi) {
        snapshotBtn.disabled = true;
        setSnapshotState("capturing");
        loadingDiv.textContent = loadingMessage;
        loadingDiv.style.display = "block";
        errorDiv.style.display = "none";
    }

    try {
        const response = await fetch(`/work-direction/predict-camera?require_surrender_pose=${requireSurrenderPose}`, {
            method: "POST",
        });

        if (suppressPoseMiss && response.status === 422) {
            return false;
        }

        if (!response.ok) {
            let errorMessage = "Work direction prediction failed.";
            try {
                const err = await response.json();
                errorMessage = err.user_message || err.detail || errorMessage;
            } catch {
                errorMessage = await response.text();
            }
            throw new Error(errorMessage);
        }

        const data = await response.json();
        if (data.waiting_for_pose) {
            return false;
        }

        applyPredictionData(data);
        return true;
    } catch (err) {
        if (!silentUi) {
            errorDiv.textContent = `Error: ${err.message}`;
            errorDiv.style.display = "block";
        }
        return false;
    } finally {
        if (!silentUi) {
            loadingDiv.style.display = "none";
            loadingDiv.textContent = DEFAULT_LOADING_TEXT;
            snapshotBtn.disabled = false;
            setSnapshotState("idle");
            if (autoCaptureInterval) {
                setAutoFeedback(AUTO_WAITING_TEXT, "waiting");
            }
        }
        isPredictionRunning = false;
    }
}

async function isSurrenderPoseReady() {
    const response = await fetch("/work-direction/pose-status");
    if (!response.ok) {
        return false;
    }

    const data = await response.json();
    return Boolean(data.has_surrender_pose);
}

async function tryAutoCapture() {
    if (isPredictionRunning) {
        return;
    }

    if (Date.now() - lastAutoCaptureAt < AUTO_CAPTURE_COOLDOWN_MS) {
        return;
    }

    try {
        const poseReady = await isSurrenderPoseReady();
        if (!poseReady) {
            setAutoFeedback(AUTO_WAITING_TEXT, "waiting");
            return;
        }

        const captured = await runPrediction(true, true, false, AUTO_CAPTURED_TEXT);
        if (captured) {
            lastAutoCaptureAt = Date.now();
        }
    } catch {
        // Keep loop resilient; a temporary check failure should not break auto mode.
        setAutoFeedback(AUTO_WAITING_TEXT, "waiting");
    }
}

function startAutoCaptureLoop() {
    stopAutoCaptureLoop();
    snapshotBtn.disabled = false;
    setAutoFeedback(AUTO_WAITING_TEXT, "waiting");
    autoCaptureInterval = setInterval(() => {
        void tryAutoCapture();
    }, AUTO_CAPTURE_INTERVAL_MS);
}

function stopAutoCaptureLoop() {
    if (autoCaptureInterval) {
        clearInterval(autoCaptureInterval);
        autoCaptureInterval = null;
    }
    clearAutoFeedback();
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

function checkStatus() {
    updateUI(false);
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
        snapshotBtn.disabled = true; // blijft disabled tot eerste frame binnenkomt

        feedPlaceholder.style.display = "none";
        cameraFeed.style.display = "block";

        cameraFeed.onload = async () => {
            try {
                const res = await fetch("/work-direction/pose-status");
                if (!res.ok) {
                    updateUI(false);
                    errorDiv.textContent = "Camera niet beschikbaar. Controleer de aansluiting.";
                    errorDiv.style.display = "block";
                    return;
                }
            } catch {
                updateUI(false);
                errorDiv.textContent = "Camera niet beschikbaar. Controleer de aansluiting.";
                errorDiv.style.display = "block";
                return;
            }
            errorDiv.style.display = "none";
            snapshotBtn.disabled = false;
            startAutoCaptureLoop();
        };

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
        cameraFeed.onload = null;
        cameraFeed.src = "";

        stopAutoCaptureLoop();
    }
}

function showError(message) {
    errorDiv.textContent = message;
    errorDiv.style.display = "block";
    setTimeout(() => {
        errorDiv.style.display = "none";
    }, 5000);
}

cameraFeed.addEventListener("error", async () => {
    if (!cameraFeed.src.includes("/camera/start")) return;
    updateUI(false);
    errorDiv.textContent = "Camera niet beschikbaar. Controleer de aansluiting.";
    errorDiv.style.display = "block";
});

startBtn.addEventListener("click", startStream);
stopBtn.addEventListener("click", stopStream);
snapshotBtn.addEventListener("click", () => {
    void runPrediction(false, false, false);
});
cameraFeed.addEventListener("click", () => {
    void runPrediction(false, false, false);
});
document.addEventListener("DOMContentLoaded", checkStatus);
