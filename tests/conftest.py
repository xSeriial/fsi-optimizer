"""Auto-marks tests by directory so the test tiers are easy to select.

* ``tests/unit/``       -> ``unit``       (fast, one component)
* ``tests/physics/``    -> ``physics``    (fast, analytic physics validation)
* ``tests/benchmarks/`` -> ``benchmark``  (reads stored slow-benchmark results)
* ``tests/ui/``         -> ``ui``         (web UI: simulated user and browser)

Select a tier with e.g. ``poetry run pytest -m unit``.
"""

import matplotlib
import pytest

matplotlib.use("Agg")  # headless plotting in all tests


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Adds a tier marker to each test based on its directory."""
    tiers = {
        "unit": "unit",
        "physics": "physics",
        "benchmarks": "benchmark",
        "ui": "ui",
    }
    for item in items:
        for part in item.path.parts:
            if part in tiers:
                item.add_marker(getattr(pytest.mark, tiers[part]))
