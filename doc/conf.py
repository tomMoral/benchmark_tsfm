"""Sphinx configuration of the TSRadar documentation."""

import importlib.util
import re
import sys
from pathlib import Path
from urllib.request import urlopen

DOC_DIR = Path(__file__).parent
sys.path.insert(0, str(DOC_DIR / "_ext"))
# benchmark_utils is imported by autodoc and the registry directive.
sys.path.insert(0, str(DOC_DIR.parent))

# The landing page figures live in benchopt/communication_materials. Fetch
# them before the build, keeping the last copy when offline. They hold one
# example per domain: keep only the time series one, and fail loudly if the
# figure no longer has what doc/index.rst relies on.
COMM_URL = (
    "https://raw.githubusercontent.com/benchopt/communication_materials/main/"
)
FIGURE_EXAMPLE = "ts"


def _drop_group(svg, start):
    """Remove the <g> element starting at index ``start`` of ``svg``."""
    depth, pos = 0, start
    for match in re.finditer(r"<g[\s>]|</g>", svg[start:]):
        depth += 1 if match.group().startswith("<g") else -1
        if depth == 0:
            pos = start + match.end()
            break
    return svg[:start] + svg[pos:]


def _keep_example(svg, name):
    """Keep only the FIGURE_EXAMPLE example of a landing page figure."""
    svg_id = "bo-add-v" if name.endswith("_v.svg") else "bo-add"
    keep = f'<g class="ex ex-{FIGURE_EXAMPLE}"'
    if f'id="{svg_id}"' not in svg or keep not in svg:
        raise RuntimeError(
            f"{name} from benchopt/communication_materials has no "
            f"'{FIGURE_EXAMPLE}' example or no id '{svg_id}': update "
            "doc/conf.py and doc/index.rst"
        )
    while (match := re.search(r'<g class="ex ex-(?!%s")' % FIGURE_EXAMPLE,
                              svg)):
        svg = _drop_group(svg, match.start())
    # Select the example in the file, so the page needs no script for it.
    return svg.replace(f'id="{svg_id}"',
                       f'data-example="{FIGURE_EXAMPLE}" id="{svg_id}"', 1)


for name in ["benchopt_add_method.svg", "benchopt_add_method_v.svg"]:
    path = DOC_DIR / "_static" / name
    try:
        url = f"{COMM_URL}landing_figures/web/{name}"
        svg = urlopen(url, timeout=30).read().decode()
    except OSError:
        if not path.exists():
            raise
    else:
        path.write_text(_keep_example(svg, name))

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
