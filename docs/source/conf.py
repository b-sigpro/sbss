# Copyright (C) 2025 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

# Configuration file for the Sphinx documentation builder.
# Full options: https://www.sphinx-doc.org/en/master/usage/configuration.html

from pathlib import Path
import sys

# import sbss
# -- Path setup --------------------------------------------------------------
root_path = Path(__file__).parent.parent.parent
sys.path.insert(0, str(root_path.absolute()))

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

project = "Scalable BSS Toolkit"
author = "National Institute of Advanced Industrial Science And Technology (AIST)"
project_copyright = author
# release = sbss.__version__

html_logo = f"{root_path}/docs/image/logo_sbss.png"
html_favicon = f"{root_path}/docs/image/favicon.ico"

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    "sphinx.ext.autosummary",
    "sphinx.ext.autodoc",
    "sphinx.ext.githubpages",
    "sphinx.ext.napoleon",
    "sphinx.ext.todo",
    "sphinx.ext.viewcode",
    "myst_parser",
    "sphinx.ext.doctest",
    "sphinx_design",
    "sphinx_copybutton",
]

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

source_suffix = {
    ".rst": "restructuredtext",
    ".txt": "markdown",
    ".md": "markdown",
}

language = "en"

# ATST-Frame imports transformers, which is not part of the docs environment.
autodoc_mock_imports = ["transformers"]

# -- HTML output -------------------------------------------------
html_theme = "shibuya"
html_show_sourcelink = False
html_show_sphinx = False

html_static_path = ["_static"]
html_theme_options = {
    "accent_color": "blue",
    "nav_links": [
        {"title": "User Guide", "url": "user_guide/index"},
        {
            "title": "API Reference",
            "url": "api_reference/index",
            "children": [
                {
                    "title": "Supervised Separation",
                    "url": "api_reference/sup",
                    "summary": "sbss.sup",
                },
                {
                    "title": "Permutation Invariant Training (PIT)",
                    "url": "api_reference/pit",
                    "summary": "sbss.pit",
                },
                {
                    "title": "S5",
                    "url": "api_reference/s5",
                    "summary": "sbss.s5",
                },
                {
                    "title": "Neural FCA",
                    "url": "api_reference/nfca",
                    "summary": "sbss.nfca",
                },
                {
                    "title": "Common Utilities",
                    "url": "api_reference/common",
                    "summary": "sbss.common",
                },
            ],
        },
        {
            "title": "Recipes",
            "url": "recipes/index",
            "children": [
                {"title": "Spatialized WSJ0-2mix", "url": "recipes/sp_wsj02mix", "summary": "sp_wsj02mix"},
                {"title": "WHAMR!", "url": "recipes/whamr", "summary": "whamr"},
                {"title": "DCASE 2026 Task 4", "url": "recipes/dcase2026_task4", "summary": "dcase2026_task4"},
            ],
        },
    ],
    "github_url": "https://github.com/b-sigpro/sbss",
    "globaltoc_expand_depth": 1,
}
