const startBtn = document.getElementById('startBtn');
const stopBtn = document.getElementById('stopBtn');
const snapshotBtn = document.getElementById('snapshotBtn');
const statusText = document.getElementById('statusText');
const errorDiv = document.getElementById('error');
const feedPlaceholder = document.getElementById('feedPlaceholder');
const cameraFeed = document.getElementById('cameraFeed');
const loadingDiv = document.getElementById('loading');
const resultsDiv = document.getElementById('results');

// Use current origin, useful if hosted
const BASE_URL = window.location.origin;

// interval variable
let segmentationInterval = null

let isSegmenting = false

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
        
        // Only set the stream source once to avoid reopening the stream on each status poll.
        if (!cameraFeed.src || !cameraFeed.src.includes('/camera/start?disable_standing=true')) {
            cameraFeed.src = `${BASE_URL}/camera/start?disable_standing=true&_t=${Date.now()}`;
        }

        // Start periodic segmentation if not already started
        if (!segmentationInterval) {
            segmentationInterval = setInterval(takePictureAndSegment, 3000); // Every 3 seconds
        }

    } else {
        statusText.textContent = "Offline";
        statusText.className = "status-offline";
        startBtn.disabled = false;
        stopBtn.disabled = true;
        snapshotBtn.disabled = true;

        feedPlaceholder.style.display = 'flex';
        cameraFeed.style.display = 'none';
        cameraFeed.src = ""; // Clear source

        if (segmentationInterval) {
            clearInterval(segmentationInterval);
            segmentationInterval = null;
        }

        document.getElementById("legend").style.display = "none";
        resultsDiv.style.display = "none";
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
    if (isSegmenting) return;
    isSegmenting = true;
    snapshotBtn.disabled = true;
    loadingDiv.style.display = "block";
    resultsDiv.style.display = "none";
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
        
        // Render into original snapshot
        document.getElementById("originalImage").src = URL.createObjectURL(blob);
        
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
        const maskSrc = `data:image/png;base64,${data.mask}`;
        const overlaySrc = `data:image/png;base64,${data.overlay}`;

        document.getElementById("maskImage").src = maskSrc;
        document.getElementById("overlayImage").src = overlaySrc;
        document.getElementById("downloadMask").href = maskSrc;
        document.getElementById("downloadOverlay").href = overlaySrc;

        resultsDiv.style.display = "flex";
        document.getElementById("error").style.display = "flex";
    } catch (err) {
        console.error(err);
        document.getElementById("error").textContent = `Error: ${err.message}`;
        document.getElementById("error").style.display = "block";
    } finally {
        loadingDiv.style.display = "none";
        snapshotBtn.disabled = false;
        isSegmenting = false;
    }
}


// Event Listeners
startBtn.addEventListener('click', startStream);
stopBtn.addEventListener('click', stopStream);
snapshotBtn.addEventListener('click', takePictureAndSegment);
cameraFeed.addEventListener('click', takePictureAndSegment); // Make clicking video also take a photo!

// Check current status on load
document.addEventListener('DOMContentLoaded', checkStatus);