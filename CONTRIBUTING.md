# Contributing

Install the project in a compatible training environment, make a focused change, and describe the affected observation/action contract or training behavior. Preserve upstream copyright and Apache-2.0 notices.

Source-only checks:

```bash
python -m pip install -r requirements-dev.txt
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests/test_wf_acceptance.py tests/test_release.py
python scripts/prepare_release.py
```

Use the Ruff settings in `pyproject.toml`. For algorithm changes, test a meaningful invariant and report the exact runtime validation performed. Asset-dependent tests need a private bundle; do not describe syntax checks as physical validation. Duet requires a separate validation task before runtime claims.

Do not commit robot geometry, calibration bundles, workspace banks, checkpoints, logs, credentials or presentation outputs. Before publication, inspect the audited `.release/` snapshot and its manifest. Use [the publishing guide](docs/PUBLISHING.md).

When reporting an issue, include a minimal reproduction, framework versions, seed and relevant configuration. Remove confidential assets and credential values from logs. Contributions use the existing [Apache-2.0 license](LICENSE).
