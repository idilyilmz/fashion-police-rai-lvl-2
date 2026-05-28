const startBtn = document.getElementById('startBtn');
const stopBtn = document.getElementById('stopBtn');
const statusText = document.getElementById('statusText');
const errorDiv = document.getElementById('error');
const feedPlaceholder = document.getElementById('feedPlaceholder');
const cameraFeed = document.getElementById('cameraFeed');

// Use current origin, useful if hosted
const BASE_URL = window.location.origin;
const CAMERA_SOURCE = new URLSearchParams(window.location.search).get('camera_source') || '0';

async function checkStatus() {
    try {
        const response = await fetch(`${BASE_URL}/camera/status`);
        const data = await response.json();
        updateUI(data.is_streaming);

        if (!data.is_streaming) {
            showError("Geen camera verbonden. Klik op 'Start Stream' om te beginnen.", true);
        } else {
            errorDiv.style.display = 'none'; // verberg melding als camera wél actief is
        }
    } catch (err) {
        showError("Camera status kon niet worden opgehaald.");
        updateUI(false);
    }
}

async function startStream() {
    errorDiv.style.display = 'none';

    try {
        const controller = new AbortController();
        const timeout = setTimeout(() => controller.abort(), 1000);

        const response = await fetch(
            `${BASE_URL}/camera/start?dataset_mode=true&camera_source=${encodeURIComponent(CAMERA_SOURCE)}`,
            { signal: controller.signal }
        );
        clearTimeout(timeout);

        if (!response.ok) {
            const data = await response.json().catch(() => ({}));
            showError(data.user_message || "Geen camera beschikbaar. Controleer de aansluiting.", true);
            return;
        }
    } catch (err) {
        if (err.name !== 'AbortError') {
            showError("Geen camera beschikbaar. Controleer de aansluiting.", true);
            return;
        }
        // AbortError = stream actief, doorgaan
    }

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

        // Setup frame source
        feedPlaceholder.style.display = 'none';
        cameraFeed.style.display = 'block';
        
        // Dataset Creation flow: set stream source only once to avoid reconnect loops that hurt tracking stability.
        if (!cameraFeed.src || !cameraFeed.src.includes(`/camera/start?dataset_mode=true&camera_source=${encodeURIComponent(CAMERA_SOURCE)}`)) {
            cameraFeed.src = `${BASE_URL}/camera/start?dataset_mode=true&camera_source=${encodeURIComponent(CAMERA_SOURCE)}&_t=${Date.now()}`;
        }
    } else {
        statusText.textContent = "Offline";
        statusText.className = "status-offline";
        startBtn.disabled = false;
        stopBtn.disabled = true;

        feedPlaceholder.style.display = 'flex';
        cameraFeed.style.display = 'none';
        cameraFeed.src = ""; // Clear source
    }
}

function showError(message, persistent = false) {
    errorDiv.textContent = message;
    errorDiv.style.display = 'block';
    if (!persistent) {
        setTimeout(() => {
            errorDiv.style.display = 'none';
        }, 5000);
    }
}

// Event Listeners
startBtn.addEventListener('click', startStream);
stopBtn.addEventListener('click', stopStream);
cameraFeed.addEventListener('error', () => {
    showError("Geen camera beschikbaar. Controleer de aansluiting.", true);
    updateUI(false);
});
        
// Check current status on load
document.addEventListener('DOMContentLoaded', checkStatus);

// Optionally poll status every few seconds to keep sync
setInterval(checkStatus, 5000);
