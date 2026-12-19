"""Sphinx configuration of the TSRadar documentation."""

import importlib.util
import sys
from pathlib import Path
from urllib.request import urlopen

DOC_DIR = Path(__file__).parent
sys.path.insert(0, str(DOC_DIR / "_ext"))
# benchmark_utils is imported by autodoc and the registry directive.
sys.path.insert(0, str(DOC_DIR.parent))

# The landing page figures live in benchopt/communication_materials. Fetch
# them before the build, keeping the last copy when offline.
COMM_URL = (
    "https://raw.githubusercontent.com/benchopt/communication_materials/main/"
)
for name in ["benchopt_add_method.svg", "benchopt_add_method_v.svg"]:
    path = DOC_DIR / "_static" / name
    try:
        url = f"{COMM_URL}landing_figures/web/{name}"
        path.write_bytes(urlopen(url, timeout=30).read())
    except OSError:
        if not path.exists():
            raise

project = "TSRadar"
author = "TSRadar contributors"
copyright = "TSRadar contributors"

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "benchopt_doc",
]

# The doc builds without the models: mock what only some components need,
# when it is not installed.
autodoc_mock_imports = [
    name
    for name in [
        "torch",
        "tabicl",
        "tabpfn",
        "bencheval",
        "huggingface_hub",
        "pooch",
        "tqdm",
        "einops",
    ]
    if importlib.util.find_spec(name) is None
]
autosummary_generate = True
autodoc_default_options = {"members": True, "show-inheritance": True}
autodoc_typehints = "description"
napoleon_numpy_docstring = True
napoleon_google_docstring = False

benchopt_source_url = "https://github.com/benchopt/tsradar/blob/main/{path}"
benchopt_group_titles = {
    "forecasting": "Forecasting",
    "classification": "Classification",
    "anomaly_detection": "Anomaly detection",
    "event_detection": "Event detection",
    "BaseTSFMSolver": "Time series foundation models",
    "TabularFMSolver": "Tabular foundation models",
    "BaseSolver": "Solvers with their own adapters",
}

exclude_patterns = ["_build"]
templates_path = ["_templates"]

html_theme = "pydata_sphinx_theme"
html_title = "TSRadar"
html_sidebars = {p: [] for p in ("adding_a_model", "adding_a_dataset", "tabular_fm")}
html_show_sourcelink = False
html_static_path = ["_static"]
html_favicon = "_static/favicon.svg"
html_theme_options = {
    "logo": {
        "image_light": "_static/logo_light.svg",
        "image_dark": "_static/logo_dark.svg",
        "text": "TSRadar",
    },
    "github_url": "https://github.com/benchopt/tsradar",
    "navigation_with_keys": False,
}
