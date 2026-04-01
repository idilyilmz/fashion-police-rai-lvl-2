const fileInput = document.getElementById("fileInput");
const fileName = document.getElementById("fileName");
const predictButton = document.getElementById("predictButton");

// Show filename and predict button when a file is selected.
fileInput.addEventListener("change", () => {
	const file = fileInput.files[0];
	if (file) {
		fileName.textContent = file.name;
		fileName.style.display = "block";
		predictButton.style.display = "inline-block";

		// Show original image preview.
		const reader = new FileReader();
		reader.onload = (e) => {
			document.getElementById("originalImage").src = e.target.result;
		};
		reader.readAsDataURL(file);

		// Hide previous results.
		document.getElementById("results").style.display = "none";
		document.getElementById("error").style.display = "none";
	}
});

async function runPrediction() {
	const file = fileInput.files[0];
	if (!file) return;

	// Show loading state.
	predictButton.disabled = true;
	document.getElementById("loading").style.display = "block";
	document.getElementById("results").style.display = "none";
	document.getElementById("error").style.display = "none";

	try {
		const formData = new FormData();
		formData.append("file", file);

		const response = await fetch("/predict", {
			method: "POST",
			body: formData,
		});

		if (!response.ok) {
			let errorMessage = "Something went wrong.";
			try {
				const err = await response.json();
				errorMessage = err.detail || errorMessage;
			} catch {
				errorMessage = await response.text();
			}
			throw new Error(errorMessage);
		}

		const data = await response.json();

		// Display results.
		const maskSrc = `data:image/png;base64,${data.mask}`;
		const overlaySrc = `data:image/png;base64,${data.overlay}`;

		document.getElementById("maskImage").src = maskSrc;
		document.getElementById("overlayImage").src = overlaySrc;
		document.getElementById("downloadMask").href = maskSrc;
		document.getElementById("downloadOverlay").href = overlaySrc;

		document.getElementById("results").style.display = "flex";
	} catch (err) {
		document.getElementById("error").textContent = `Error: ${err.message}`;
		document.getElementById("error").style.display = "block";
	} finally {
		document.getElementById("loading").style.display = "none";
		predictButton.disabled = false;
	}
}
