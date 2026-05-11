const startBtn = document.getElementById('startBtn');
const stopBtn = document.getElementById('stopBtn');
const snapshotBtn = document.getElementById('snapshotBtn');
const statusText = document.getElementById('statusText');
const errorDiv = document.getElementById('error');
const feedPlaceholder = document.getElementById('feedPlaceholder');
const cameraFeed = document.getElementById('cameraFeed');
const imageModal = document.getElementById('imageModal');
const overlayImage = document.getElementById('overlayImage');
const closeModalBtn = document.getElementById('closeModalBtn');
const loadingDiv = document.getElementById('loading');

// Use current origin, useful if hosted
const BASE_URL = window.location.origin;
const RESULTS_AUTO_RETURN_MS = 20_000;

let resultsAutoReturnTimer = null;

function cancelResultsAutoReturn() {
    if (resultsAutoReturnTimer !== null) {
        clearTimeout(resultsAutoReturnTimer);
        resultsAutoReturnTimer = null;
    }
}

function returnToCaptureView() {
    cancelResultsAutoReturn();
    imageModal.style.display = 'none';
}

function scheduleResultsAutoReturn() {
    cancelResultsAutoReturn();
    resultsAutoReturnTimer = setTimeout(() => {
        returnToCaptureView();
    }, RESULTS_AUTO_RETURN_MS);
}

async function checkStatus() {
    try {
        const response = await fetch(`${BASE_URL}/camera/status`);
        const data = await response.json();
        updateUI(data.is_streaming);
    } catch (err) {
        showError("Failed to fetch camera status");
        updateUI(false);
    }
}

async function startStream() {
    errorDiv.style.display = 'none';
    returnToCaptureView();
    // The stream is started by setting the image src to /camera/start.
    // We skip a separate fetch call to avoid opening a second stream connection.
    updateUI(true);
}

async function stopStream() {
    errorDiv.style.display = 'none';
    try {
        const response = await fetch(`${BASE_URL}/camera/stop`, {
            method: 'POST'
        });
        const data = await response.json();
        
        if (response.ok) {
            updateUI(false);
        } else {
            showError(data.message || "Failed to stop stream");
        }
    } catch (err) {
        console.error(err);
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
        
        // Setup frame source
        feedPlaceholder.style.display = 'none';
        cameraFeed.style.display = 'block';
        
        // Classification flow should not run dataset capture checks.
        if (!cameraFeed.src || !cameraFeed.src.includes('/camera/start?disable_standing=true')) {
            cameraFeed.src = `${BASE_URL}/camera/start?disable_standing=true&_t=${Date.now()}`;
        }
    } else {
        statusText.textContent = "Offline";
        statusText.className = "status-offline";
        startBtn.disabled = false;
        stopBtn.disabled = true;
        snapshotBtn.disabled = true;
        returnToCaptureView();

        feedPlaceholder.style.display = 'flex';
        cameraFeed.style.display = 'none';
        cameraFeed.src = ""; // Clear source
    }
}

function showError(message) {
    errorDiv.textContent = message;
    errorDiv.style.display = 'block';
    setTimeout(() => {
        errorDiv.style.display = 'none';
    }, 5000);
}

// Segmentation flow
async function takePictureAndSegment() {
    snapshotBtn.disabled = true;
    returnToCaptureView();
    loadingDiv.style.display = "flex";
    errorDiv.style.display = "none";

    try {
        // Fetch static snapshot from backend
        // Requires endpoint /camera/snapshot
        const response = await fetch(`${BASE_URL}/camera/snapshot`);
        if (!response.ok) {
            throw new Error(`Failed to take picture. Server responded with ${response.status}. Is stream online?`);
        }
        const blob = await response.blob();
        if(blob.size === 0){
             throw new Error(`Failed to capture specific frame`)
        }
        
        // Predict
        const formData = new FormData();
        formData.append("file", blob, "snapshot.jpg");
        
        const predictResponse = await fetch("/predict", {
            method: "POST",
            body: formData,
        });

        if (!predictResponse.ok) {
            let errorMessage = "Segmentation failed.";
            try {
                const err = await predictResponse.json();
                errorMessage = err.detail || errorMessage;
            } catch {
                errorMessage = await predictResponse.text();
            }
            throw new Error(errorMessage);
        }

        const data = await predictResponse.json();

        // Display results
        const overlaySrc = `data:image/png;base64,${data.overlay}`;

        overlayImage.src = overlaySrc;
        imageModal.style.display = "flex";

        scheduleResultsAutoReturn();
    } catch (err) {
        console.error(err);
        document.getElementById("error").textContent = `Error: ${err.message}`;
        document.getElementById("error").style.display = "block";
    } finally {
        loadingDiv.style.display = "none";
        snapshotBtn.disabled = false;
    }
}


// Event Listeners
startBtn.addEventListener('click', startStream);
stopBtn.addEventListener('click', stopStream);
snapshotBtn.addEventListener('click', takePictureAndSegment);
cameraFeed.addEventListener('click', takePictureAndSegment); // Make clicking video also take a photo!
closeModalBtn.addEventListener('click', returnToCaptureView);

document.addEventListener('keydown', (event) => {
    const hasNoModifiers = !event.ctrlKey && !event.shiftKey && !event.altKey && !event.metaKey;
    const key = event.key.toLowerCase();
    const isStartKey = hasNoModifiers && key === 'a';
    const isStopKey = hasNoModifiers && key === 'd';
    const isCaptureKey = !event.ctrlKey && !event.shiftKey && !event.altKey && !event.metaKey && event.key.toLowerCase() === 'w';
    const isDeveloperShortcut = event.ctrlKey && !event.shiftKey && !event.altKey && !event.metaKey && event.key.toLowerCase() === 'd';

    if (isStartKey && !event.repeat && !startBtn.disabled) {
        event.preventDefault();
        startStream();
        return;
    }

    if (isStopKey && !event.repeat && !stopBtn.disabled) {
        event.preventDefault();
        stopStream();
        return;
    }

    if (isCaptureKey && !event.repeat && !snapshotBtn.disabled) {
        event.preventDefault();
        takePictureAndSegment();
        return;
    }

    if (isDeveloperShortcut) {
        event.preventDefault();
        window.location.href = 'index.html';
    }
});

// Check current status on load
document.addEventListener('DOMContentLoaded', checkStatus);