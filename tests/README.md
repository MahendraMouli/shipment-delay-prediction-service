# Inference API tests

Copy the `tests/` directory into the project root and merge the entries into the existing `requirements-dev.txt` (or install the two test dependencies directly).

Install test dependencies from the project root:

```bash
python -m pip install pytest httpx
```

Run the test suite from the project root:

```bash
python -m pytest -q
```

These tests use a deterministic fake estimator. They do not require the local MLflow server, the real logged model, or GCP. The model-loader tests mock MLflow's model-loading call; API tests patch the application's `load_model()` function before FastAPI lifespan starts.

The tests expect the application modules discussed in the project walkthrough:

- `src/inference/main.py`
- `src/inference/model_loader.py`
- `src/inference/predictor.py`
- `src/inference/schemas.py`

The shared fixtures are in `tests/conftest.py`.
