# Folder Processing

## Overview

Folder processing in `src/backend/face_blur/file_processor.py` iterates through the selected directory, prints progress, and processes each file according to its extension.

The implementation is in:

- `process_folder(path: Path)`

## How Folder Selection Reaches This Function

In `select_path()`:

1. The user selects a file or folder via `tkinter` dialogs.
2. If the selected path is a directory, `process_folder(selected_path)` is called.
3. Otherwise, the selected file is passed to `determine_file_type(...)`.

## How It Works

Current implementation logic:

1. Build a list of files in the folder:
   `total_files = [file for file in path.iterdir() if file.is_file()]`
2. Iterate over all direct children with `enumerate(path.iterdir(), start=FOLDER_ITERATION_START)`.
3. Print progress as:
   `Processing <name>: <index>/<len(total_files)>`
4. If the item is a file, call:
   `determine_file_type(file, raise_on_unsupported=False)`

## File Type Routing

`determine_file_type(...)` routes files as follows:

- Image extension in `IMAGE_EXTENSIONS`:
  call `process_image(...)`
- Video extension in `VIDEO_EXTENSIONS`:
  call `process_video(...)`
- Other extension:
  print `Skipping unsupported file: <name>` (because `raise_on_unsupported=False`)

## Scope and Behavior

- Only top-level items in the selected folder are iterated.
- Subdirectories are not recursively processed.
- Unsupported files in folder mode are skipped without stopping execution.
- Progress starts at `FOLDER_ITERATION_START` (currently `1`).

## Notes on Progress Counters

`len(total_files)` counts only files.

The current `index` comes from iterating over `path.iterdir()` (files and folders), so if subfolders exist, the printed index may not represent "file number" exactly.

If you want exact file-only progress (`1/N`, `2/N`, ...), iterate over `total_files` directly.

## Related Functions

- `select_path()`
- `determine_file_type(...)`
- `process_image(...)`
- `process_video(...)`