"""Sphinx configuration for the qlearn documentation."""

import os
import sys
from datetime import datetime

sys.path.insert(0, os.path.abspath("../.."))

import qlearn  # noqa: E402

project = "qlearn"
author = "Marius Snella Köppel"
copyright = f"{datetime.now().year}, {author}"
release = qlearn.__version__
version = ".".join(release.split(".")[:2])

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
    "sphinx_autodoc_typehints",
    "myst_parser",
]

source_suffix = {".rst": "restructuredtext", ".md": "markdown"}
templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

# -- API documentation ----------------------------------------------------
autosummary_generate = True
napoleon_google_docstring = True
napoleon_numpy_docstring = False
autodoc_typehints = "description"
autodoc_member_order = "bysource"
autodoc_default_options = {
    "members": True,
    "undoc-members": False,
    "private-members": False,
    "show-inheritance": True,
}
# Optional adapter packages are imported lazily inside qlearn.ext, so nothing needs mocking.
always_document_param_types = False
typehints_fully_qualified = False

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "sklearn": ("https://scikit-learn.org/stable/", None),
}
if os.environ.get("QLEARN_DOCS_OFFLINE"):  # build without network access (no cross-links to other projects)
    intersphinx_mapping = {}

# -- MyST ------------------------------------------------------------------
myst_enable_extensions = ["colon_fence", "deflist"]
myst_heading_anchors = 3

# -- HTML ------------------------------------------------------------------
html_theme = "sphinx_rtd_theme"
html_static_path = ["_static"]
html_logo = "_static/qlearn_logo_dark.svg"
html_favicon = "_static/qlearn_icon.svg"
html_title = f"qlearn {release}"
html_theme_options = {"logo_only": True, "navigation_depth": 3}
