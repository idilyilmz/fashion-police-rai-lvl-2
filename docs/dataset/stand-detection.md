# Standing Detection System

## What We Built
A real-time frame filter that **only saves dataset frames when a person is clearly standing**.

- **Prevents sitting/lying/incomplete frames** from being saved to training dataset
- **Uses dual-mode posture detection**: Live preview (lenient) + Save gate (strict)
- **Temporal smoothing**: Requires consistent standing across multiple frames before saving
- **Full-body framing validation**: Ensures people aren't cropped at edges/top

---

## How It Works

### Detection Pipeline (Pose-First Strategy)
1. **MediaPipe Pose** - Estimates full-body landmarks (17 keypoints: shoulders, hips, knees, ankles, etc.)
2. **Landmark Angle Analysis** - Checks knee angle, leg extension, torso verticality
3. **Fallback Setup Check** - If person detector (HOG) misses bounding box, uses pose landmarks to verify full-body visibility

### Dual-Mode Posture Classification

| Mode | Purpose | Thresholds | Usage |
|------|---------|-----------|--------|
| **Lenient** | Real-time UI feedback | Knee ≥148°, visibility ≥0.5 | Live display (every frame) |
| **Strict** | Save quality gate | Knee ≥152°, visibility ≥0.57 | Save decision (every 0.25s) |

### Temporal Confirmation Window
- **Sliding window**: Keeps last 4 strict pose checks
- **Save rule**: Frame saved only if 2+ of 4 recent checks = "standing" + latest check = true
- **Effect**: Prevents jitter; requires ~1-2 second sustained standing posture

### Three-Condition Save Gate
Frame only saves when ALL are true:
1.  Sampling time reached (every ~1 second)
2.  Temporal window confirms standing (2 of 4 recent checks)
3.  Most recent strict check = positive

---

## Key Configuration (Tunable)

**File:** `src/model/face_blur/standing_filter.py`

```python
# Lenient thresholds (live display)
STANDING_KNEE_ANGLE_MIN = 148.0  # degrees; 180=fully extended
LEG_EXTENSION_MIN = 0.18         # normalized to frame height
POSE_MIN_VISIBILITY = 0.5        # landmark confidence

# Strict thresholds (save gate) - more conservative
STRICT_STANDING_KNEE_ANGLE_MIN = 152.0
STRICT_LEG_EXTENSION_MIN = 0.20
STRICT_POSE_MIN_VISIBILITY = 0.57

# Setup quality gates - ensure full-body visibility
STRICT_MIN_BBOX_HEIGHT_RATIO = 0.35  # Person ≥35% of frame height
STRICT_MIN_BBOX_BOTTOM_RATIO = 0.75  # Person bottom in lower 75% (not cropped)
```

**File:** `src/model/face_blur/face_blurrer.py`

```python
STRICT_CONFIRMATION_WINDOW_SIZE = 4        # Keep last 4 checks
STRICT_CONFIRMATION_MIN_POSITIVES = 2      # Need 2/4 to save
STRICT_EVALUATION_INTERVAL_SECONDS = 0.25  # Evaluate strict every 250ms
SAVE_INTERVAL_SECONDS = 1.0                # Sample decision every 1 second
```

---

## Testing

**Unit tests:** `tests/test_standing_filter.py` (17 tests)
- Pose landmark classification (standing/sitting/lying)
- Strict vs lenient mode differences
- Setup quality frame coverage validation
- Temporal window logic (3 tests in `test_confirmation_window.py`)

**Run tests:**
```bash
pytest tests/test_standing_filter.py tests/test_confirmation_window.py -v
```



