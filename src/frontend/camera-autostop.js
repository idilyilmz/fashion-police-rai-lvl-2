(async function stopCameraOnDisallowedPage() {
    const path = window.location.pathname.toLowerCase();
    const allowedPages = ["/segmentation.html", "/classification-flow.html", "/work-direction.html"];

    if (allowedPages.some((allowed) => path.endsWith(allowed))) {
        return;
    }

    try {
        await fetch("/camera/stop", { method: "POST" });
    } catch (err) {
        // Ignore network errors; this is best-effort cleanup.
        console.debug("Auto-stop camera request failed", err);
    }
})();
