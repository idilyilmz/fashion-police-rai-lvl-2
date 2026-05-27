# CI/CD Pipeline

**Source**: `.gitlab-ci.yml`

Automatically verifies that new changes work correctly by running pytest tests on every merge request and push to `main` and/or `dev`. Additionally, the pipeline builds the MkDocs documentation site and publishes it via GitLab Pages.

## Stages

The pipeline consists of two stages that run sequentially:

| Stage | Purpose | When |
|---|---|---|
| `test` | Runs the pytest test suite | On merge requests and pushes to `main` or `dev` |
| `deploy` | Builds and publishes the MkDocs site | Only on pushes to `main` or `dev` |

## Test Stage

The test stage installs dependencies via `uv` and then runs all tests in `tests/`:

```
uv sync --extra dev
uv run pytest tests/ -v --tb=short
```

### What is tested

The test suite in `tests/test_predictor.py` covers three components of the segmentation model:

| Component | Tests | What is verified |
|---|---|---|
| `pre_process` | Dimensions, type, normalization | Input image is correctly converted to a `(1, 3, 512, 512)` tensor with normalized values |
| `load_model` | Loading, singleton, eval mode | Model loads correctly, is reused on subsequent calls, and is set to eval mode |
| `predict` | Output shape, class indices, dtype | Mask is a 2D numpy array of `(512, 512)` with valid class indices (0–8) |

### Mocking

The tests use `unittest.mock.patch` to mock `torch.load`. This removes the need for an actual checkpoint file (`.pth`) in the CI environment. Instead, `make_fake_checkpoint()` creates a fake state dict with the correct structure:

```python
def make_fake_checkpoint():
    from src.model.segmentation.model import get_model
    model = get_model(num_classes=9)
    return {"model_state_dict": model.state_dict()}
```

This simulates a trained model without containing real weights.

### Singleton reset

The model uses a singleton pattern (load once, then reuse). Between tests, the singleton is reset via an `autouse` fixture so that tests do not affect each other's state:

```python
@pytest.fixture(autouse=True)
def reset_model():
    predictor_module._model = None
```

## Deploy Stage

The deploy stage builds the MkDocs documentation site and places the output in `public/`, after which GitLab Pages makes it automatically available.

```
mkdocs build --site-dir public
```

## Pipeline Configuration

### Python image

The pipeline runs on `python:3.12-slim`, matching the `requires-python = ">=3.12,<3.13"` in `pyproject.toml`.

### Package management

Dependencies are installed with `uv` instead of `pip`. This is faster and more consistent with the local development environment. Test dependencies (pytest) are in a separate optional dependency group `dev`:

```toml
[project.optional-dependencies]
dev = ["pytest"]
```

### Python path

Pytest discovers the project modules via the `pythonpath` setting in `pyproject.toml`:

```toml
[tool.pytest.ini_options]
pythonpath = [".", "src/model", "src"]
```

### Trigger rules

| Trigger | test | deploy |
|---|---|---|
| Merge request | ✓ | ✗ |
| Push to `main` | ✓ | ✓ |

## Related Changes

This user story also included changes outside the pipeline itself:

| File | Change |
|---|---|
| `pyproject.toml` | Python version restricted to `3.12.x`, pytest added as dev dependency, pythonpath extended |
| `tests/test_predictor.py` | Mocking added so tests run without a checkpoint file |
| `main.py` | `/health` endpoint added for availability checks |

## Related Files

| File | Role |
|---|---|
| `.gitlab-ci.yml` | Pipeline definition |
| `tests/test_predictor.py` | Test suite for the segmentation model |
| `pyproject.toml` | Project configuration, dependencies, pytest settings |
| `src/model/segmentation/predictor.py` | The module under test |
| `src/model/segmentation/model.py` | Provides `get_model()` for the mock checkpoint |