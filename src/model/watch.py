import time

from watchdog.events import FileSystemEventHandler
from watchdog.observers import Observer


class NewFileHandler(FileSystemEventHandler):
    def on_created(self, event):
        if event.is_directory:
            return
        print(f"Nieuw bestand gedetecteerd: {event.src_path}")


def watch(input_dir: str) -> None:
    handler = NewFileHandler()
    observer = Observer()
    observer.schedule(handler, input_dir, recursive=False)
    observer.start()

    print(f"Watching: {input_dir}")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        observer.stop()
    observer.join()


if __name__ == "__main__":
    watch("data/input")
