import os
import subprocess
import time
import sys
import webbrowser


DEFAULT_START_PATH = "/"

def main():
    # Path to the Fashion-Police directory
    target_dir = os.path.expanduser("~/Documents/studio-rai-group-project-HX1R")
    
    # Change to the target directory
    try:
        os.chdir(target_dir)
        print(f"Changed directory to: {target_dir}")
    except FileNotFoundError:
        print(f"Error: Directory not found - {target_dir}")
        return

    # Start main.py in the background
    print("Starting main.py...")
    # Use the same Python interpreter that started this script.
    process = subprocess.Popen([sys.executable, "main.py"])

    # Give the server a few seconds to start up before opening the browser
    print("Waiting for server to start...")
    time.sleep(5)

    # Open the browser to the specified URL in fullscreen (kiosk) mode.
    # You can override the default page with APP_START_PATH, e.g.:
    # APP_START_PATH=/work-direction.html
    start_path = os.getenv("APP_START_PATH", DEFAULT_START_PATH).strip() or DEFAULT_START_PATH
    if not start_path.startswith("/"):
        start_path = "/" + start_path
    url = f"http://localhost:8000{start_path}"
    print(f"Opening browser in fullscreen to {url}...")
    
    # Using chromium-browser (default on Raspberry Pi) in kiosk mode
    try:
        subprocess.Popen(["chromium-browser", "--kiosk", "--incognito", url])
    except FileNotFoundError:
        # Fallback if chromium is not found
        print("Chromium not found, falling back to default browser...")
        webbrowser.open(url)

    # Keep the script alive so the child process (main.py) doesn't become a zombie,
    # or allow it to be terminated cleanly if this startup script is stopped.
    try:
        process.wait()
    except KeyboardInterrupt:
        process.terminate()
        print("\nServer stopped.")

if __name__ == "__main__":
    main()
