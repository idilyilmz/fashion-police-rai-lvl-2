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
const RESULTS_AUTO_RETURN_MS = 40_000;
const ERROR_DISPLAY_MS = 10_000;
const STREAM_START_TIMEOUT_MS = 10_000;
const STATUS_CHECK_INTERVAL_MS = 500;

let resultsAutoReturnTimer = null;
let errorDismissTimer = null;
let lastSegmentationError = null;

function cancelResultsAutoReturn() {
    if (resultsAutoReturnTimer !== null) {
        clearTimeout(resultsAutoReturnTimer);
        resultsAutoReturnTimer = null;
    }
}

function returnToCaptureView() {
    cancelResultsAutoReturn();
    imageModal.style.display = 'none';
    hideStudySelection();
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
    startBtn.disabled = true;
    
    try {
        // The stream is started by setting the image src to /camera/start.
        // We skip a separate fetch call to avoid opening a second stream connection.
        updateUI(true);
        
        // Verify stream actually started with timeout
        const startTime = Date.now();
        while (Date.now() - startTime < STREAM_START_TIMEOUT_MS) {
            const response = await fetch(`${BASE_URL}/camera/status`);
            const data = await response.json();
            
            if (data.is_streaming) {
                console.log("Stream started successfully");
                return;
            }
            
            if (data.last_error) {
                throw new Error(`Camera failed to start: ${data.last_error}`);
            }
            
            await new Promise(resolve => setTimeout(resolve, STATUS_CHECK_INTERVAL_MS));
        }
        
        // If we get here, stream didn't confirm within timeout
        throw new Error("Stream startup timed out. Check camera connection.");
    } catch (err) {
        console.error(err);
        showError(err.message);
        updateUI(false);
        startBtn.disabled = false;
    }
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

function showError(message, isSegmentationError = false) {
    // Clear previous dismiss timer
    if (errorDismissTimer !== null) {
        clearTimeout(errorDismissTimer);
    }
    
    let errorText = message;
    
    // Add retry button hint for segmentation errors
    if (isSegmentationError) {
        lastSegmentationError = message;
        errorText += ' [Click snapshot button to retry]';
    }
    
    errorDiv.textContent = errorText;
    errorDiv.style.display = 'block';
    
    // Auto-hide after extended timeout
    errorDismissTimer = setTimeout(() => {
        errorDiv.style.display = 'none';
    }, ERROR_DISPLAY_MS);
}

function dismissError() {
    if (errorDismissTimer !== null) {
        clearTimeout(errorDismissTimer);
        errorDismissTimer = null;
    }
    errorDiv.style.display = 'none';
    lastSegmentationError = null;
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

           // Keep the raw captured snapshot for human correction saving (no overlay).
           window.__lastCapturedBlob = blob;
           window.__lastCapturedMime = blob.type || 'image/jpeg';
        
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
        // Save last overlay data so user can confirm / save a correction
        window.__lastOverlayBase64 = data.overlay;
        window.__lastOverlayMime = 'image/png';

        // Show study selection UI in modal
        showStudySelection();

        scheduleResultsAutoReturn();
    } catch (err) {
        console.error(err);
        showError(`Segmentation Error: ${err.message}`, true);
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
closeModalBtn.addEventListener('click', returnToCaptureView);  // Close button for modal
errorDiv.addEventListener('click', dismissError);  // Allow clicking error to dismiss it

function showStudySelection(){
    const list = document.getElementById('studyList');
    if(!list){
        const container = document.createElement('div');
        container.id = 'studyList';
        container.style.display = 'flex';
        container.style.flexDirection = 'column';
        container.style.alignItems = 'center';
        container.style.justifyContent = 'center';
        container.style.gap = '12px';
        container.style.marginTop = '12px';
        container.style.background = 'rgba(0,0,0,0.45)';
        container.style.color = 'white';
        container.style.padding = '12px 18px';
        container.style.borderRadius = '10px';
        container.style.fontSize = '16px';

        // keyboard icon (reuse bean-keyboard markup) with numbers inside keys
        const icon = document.createElement('span');
        icon.className = 'bean-keyboard';
        icon.setAttribute('aria-hidden', 'true');
        icon.innerHTML = `
            <span class="bean-key key-top-left" data-index="1"><span class="key-label">1</span></span>
            <span class="bean-key key-bottom-left" data-index="2"><span class="key-label">2</span></span>
            <span class="bean-key key-center" data-index="3"><span class="key-label">3</span></span>
            <span class="bean-key key-right key-capture" data-index="4"><span class="key-label">4</span></span>`;

        // clicking a key in the keyboard icon selects that study
        icon.addEventListener('click', (ev) => {
            const keyEl = ev.target.closest('.bean-key');
            if(!keyEl) return;
            const idx = Number(keyEl.getAttribute('data-index'));
            if(idx) saveHumanCorrection(idx);
        });

        const title = document.createElement('div');
        title.style.fontWeight = '700';
        title.textContent = 'Select study';

        // numbered list of studies
        const ol = document.createElement('ol');
        ol.style.marginTop = '6px';
        ol.style.color = 'white';
        ol.style.textAlign = 'left';
        ol.innerHTML = `<li style="margin:6px 0">(A) Aviation</li>
            <li style="margin:6px 0">(S) Toegepaste Psychologie</li>
            <li style="margin:6px 0">(D) Social Work</li>
            <li style="margin:6px 0">(W) HBO-ICT</li>`;

        const mappingNote = document.createElement('div');
        mappingNote.style.fontSize = '12px';
        mappingNote.style.opacity = '0.9';
        mappingNote.style.marginTop = '6px';
        mappingNote.textContent = '(use WASD if keyboard icon not available)';

        container.appendChild(icon);
        container.appendChild(title);
        container.appendChild(ol);
        container.appendChild(mappingNote);

        // place centered below the image within the modal
        imageModal.appendChild(container);
    } else {
        list.style.display = 'flex';
    }
}

function hideStudySelection(){
    const list = document.getElementById('studyList');
    if(list) list.style.display = 'none';
}

async function saveHumanCorrection(studyIndex){
    if(![1, 2, 3, 4].includes(studyIndex)){
        console.warn('Invalid study index', studyIndex);
        return;
    }

    // Prefer the raw captured frame (face-blurred, no segmentation overlay).
    let blob = window.__lastCapturedBlob || null;

    // Fallback to overlay if raw frame is unavailable.
    if(!blob){
        const base64 = window.__lastOverlayBase64;
        const mime = window.__lastOverlayMime || 'image/png';
        if(!base64){
            showError('No image available to save');
            return;
        }
        const res = await fetch(`data:${mime};base64,${base64}`);
        blob = await res.blob();
    }

    const form = new FormData();
    form.append('file', blob, 'correction.jpg');
    form.append('study', String(studyIndex));

    try{
        const resp = await fetch('/human_correction', { method: 'POST', body: form });
        if(!resp.ok){
            const txt = await resp.text();
            throw new Error(txt || 'Save failed');
        }
        // success
        hideStudySelection();
        returnToCaptureView();
    }catch(err){
        console.error(err);
        showError('Failed to save correction');
    }
}

// When modal is open, map WASD keys to choices. Mapping: w=4, d=3, s=2, a=1
document.addEventListener('keydown', (ev) => {
    if(imageModal.style.display !== 'flex') return;
    const key = ev.key.toLowerCase();
    if(['w','a','s','d'].includes(key)){
        ev.preventDefault();
        const map = { 'w':4, 'd':3, 's':2, 'a':1 };
        const idx = map[key];
        saveHumanCorrection(idx);
    }
});

document.addEventListener('keydown', (event) => {
    // If modal is visible, suppress other global shortcuts
    if(imageModal.style.display === 'flex') return;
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