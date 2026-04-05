# Duplicate Detection
 
**Source**: `src/model/utils/duplicate_detector.py`
 
Detects duplicate images in the dataset using MD5 hashing (exact duplicates) and perceptual hashing (visually identical images). Duplicates are skipped and logged, keeping the dataset clean when integrating new data.
 
## Usage
 
```python
from pathlib import Path
from src.model.utils.duplicate_detector import (
    find_duplicates,
    load_hash_index,
    save_hash_index,
    log_summary,
)
 
index_path = Path("data/hash_index.json")
index = load_hash_index(index_path)
 
new_files = list(Path("data/new_images").glob("*.png"))
 
unique, duplicates = find_duplicates(new_files, index)
 
log_summary(unique, duplicates)
 
save_hash_index(index, index_path)
```
 
## What It Computes
 
Per new image:
 
- `compute_md5` — computes an MD5 hash of the raw file bytes for exact comparison
- `compute_phash` — computes a perceptual hash of the image content for visual comparison
- Hamming distance between phashes determines whether two images are visually identical
 
Returned payload from `find_duplicates`:
 
- `unique` — list of files not present in the index
- `duplicates` — list of dicts containing `file`, `reason`, and `matched_with`
 
## Hash-Index Format
 
The index is stored as JSON:
 
```json
{
  "md5": {
    "a1b2c3d4...": "img_0001.png",
    "e5f6g7h8...": "img_0002.png"
  },
  "phash": {
    "f0e1d2c3...": "img_0001.png",
    "b4a5c6d7...": "img_0002.png"
  }
}
```
 
## Phash Threshold
 
The default threshold is a Hamming distance of 5:
 
- **0**: visually identical
- **1–5**: very similar (treated as duplicate)
- **6+**: treated as unique
 
Configurable via the `phash_threshold` parameter in `find_duplicates()`.
 
## Example Log Output
 
```text
INFO: Exact duplicate: shirt_copy.png matches img_0001.png
INFO: Perceptual duplicate: shirt_resized.png matches img_0001.png (distance=3)
INFO: Integration complete: 8 new, 2 duplicates skipped
```
 
## Error Handling
 
- `load_hash_index` returns an empty index if the file does not exist
- `save_hash_index` creates parent directories if they do not exist
- Corrupt or unreadable images are passed to Pillow, which raises an appropriate error
 
## Related Tests
 
Coverage is implemented in:
 
- `tests/test_duplicate_detector.py`
 
Test cases verify:
 
- MD5 hash consistency (same file, identical copy, different file)
- Phash consistency (identical images, visually different images)
- Hash-index load, save, and roundtrip
- Parent directory creation on save
- Exact duplicate detection
- Perceptual duplicate detection
- Index grows after unique files
- Duplicate log contains filename, reason, and match
- Log summary runs without errors
 
## User Story Traceability
 
### Taken (Tasks)
 
- [x] **Implementeer een hash-gebaseerde vergelijking per afbeelding**  
    `compute_md5` en `compute_phash` berekenen respectievelijk een exacte en visuele hash per afbeelding. Gevalideerd door `TestComputeMd5` en `TestComputePhash`.
 
- [x] **Sla hashes op in een index-bestand bij de dataset**  
    `load_hash_index` en `save_hash_index` beheren een JSON-bestand met alle bekende MD5- en phashes. Gevalideerd door `TestHashIndex`.
 
- [x] **Sla duplicaten over tijdens integratie en log ze apart**  
    `find_duplicates` returned een aparte lijst met gedetecteerde duplicaten inclusief bestandsnaam en reden. Logging via `logger.info`. Gevalideerd door `test_exact_duplicate_detected` en `test_duplicate_log_contains_filename_and_reason`.
 
- [x] **Toon het aantal overgeslagen duplicaten in de integratie-samenvatting**  
    `log_summary` logt het totaal aantal nieuwe en overgeslagen bestanden. Gevalideerd door `test_log_summary_runs_without_error`.
 
### Acceptatiecriteria
 
- [x] **Exacte duplicaten (zelfde bestand) worden altijd gedetecteerd en uitgesloten**  
    MD5 hash vergelijking in `find_duplicates`. Gevalideerd door `test_exact_duplicate_detected` en `test_identical_copies_give_same_hash`.
 
- [x] **Visueel vrijwel identieke afbeeldingen worden gedetecteerd via perceptual hashing**  
    Phash vergelijking met Hamming distance threshold. Gevalideerd door `test_perceptual_duplicate_detected`.
 
- [x] **Overgeslagen duplicaten worden gelogd met bestandsnaam en reden**  
    Elk duplicaat bevat `file`, `reason` en `matched_with`. Gevalideerd door `test_duplicate_log_contains_filename_and_reason`.
 
- [x] **De hash-index wordt bijgewerkt na elke succesvolle integratie**  
    `find_duplicates` voegt hashes van unieke bestanden toe aan de index. Gevalideerd door `test_index_grows_after_unique_files`.