## File Watching (Current Implementation)

The API starts a background file watcher at startup and stops it cleanly on shutdown.

Current behavior:
- Watches the input folder for new files.
- Processes only supported image extensions.
- Ignores files inside `processed` and `failed` folders.
- Waits until a file is stable before processing.
- Uses a short cooldown per file path to reduce duplicate triggers.
- Logs each run as `success`, `skipped`, or `failed`.

Result: new images are handled automatically with basic safeguards against partial writes and duplicate events.
