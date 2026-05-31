#!/bin/bash
# Test error handling endpoints

BASE="${BASE_URL:-http://localhost:8000}"

echo "=== Health check ==="
curl -s "$BASE/health" | python3 -m json.tool

echo ""
echo "=== Invalid file type (verwacht 400) ==="
curl -s -X POST "$BASE/predict" -F "file=@README.md;type=text/plain" | python3 -m json.tool

echo ""
echo "=== Bestand te groot (verwacht 413) ==="
dd if=/dev/zero bs=1M count=11 of=/tmp/bigfile.jpg 2>/dev/null
curl -s -X POST "$BASE/predict" -F "file=@/tmp/bigfile.jpg;type=image/jpeg" | python3 -m json.tool

echo ""
echo "=== Camera status (last_error veld) ==="
curl -s "$BASE/camera/status" | python3 -m json.tool

echo ""
echo "=== Normale predict met testafbeelding (verwacht 200) ==="
curl -s -X POST "$BASE/predict" -F "file=@test_mask.png;type=image/png" | python3 -m json.tool | head -5
