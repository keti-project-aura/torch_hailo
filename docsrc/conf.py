"""Sphinx configuration for torch-hailo."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

project = "torch-hailo"
copyright = "2026, torch-hailo contributors"
author = "torch-hailo contributors"
release = "0.1.0"
version = "0.1"

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
]

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

html_theme = "pydata_sphinx_theme"
html_static_path = ["_static"]
html_title = "torch-hailo documentation"
html_theme_options = {
    "logo": {"text": "torch-hailo"},
    "github_url": "https://github.com/keti-project-aura/torch_hailo",
    "show_toc_level": 2,
    "navigation_with_keys": True,
    "header_links_before_dropdown": 4,
    "secondary_sidebar_items": ["page-toc", "edit-this-page", "sourcelink"],
}
html_context = {
    "github_user": "keti-project-aura",
    "github_repo": "torch_hailo",
    "github_version": "main",
    "doc_path": "docsrc",
}

autodoc_default_options = {
    "members": True,
    "undoc-members": False,
    "show-inheritance": True,
    "member-order": "bysource",
}
autodoc_typehints = "description"
autosummary_generate = True
napoleon_google_docstring = False
napoleon_numpy_docstring = True

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "torch": ("https://docs.pytorch.org/docs/stable", None),
    "numpy": ("https://numpy.org/doc/stable", None),
}

# Project Pages URL once Pages is enabled for the repository.
html_baseurl = "https://keti-project-aura.github.io/torch_hailo/"
