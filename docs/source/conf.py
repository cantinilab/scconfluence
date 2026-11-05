# Configuration file for the Sphinx documentation builder.
#
# This file only contains a selection of the most common options. For a full
# list see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Path setup --------------------------------------------------------------

# If extensions (or modules to document with autodoc) are in another directory,
# add these directories to sys.path here. If the directory is relative to the
# documentation root, use os.path.abspath to make it absolute, like shown here.
#
import os
from pathlib import Path
import shutil
import sys
from importlib.metadata import version as package_version

sys.path.insert(0, os.path.abspath("../../"))

# nbconvert invokes the executable by name. Use the bundled docs-extra binary
# when Pandoc is not already available on the system.
if shutil.which("pandoc") is None:
    import pypandoc

    pandoc_dir = Path(pypandoc.get_pandoc_path()).parent
    os.environ["PATH"] = str(pandoc_dir) + os.pathsep + os.environ.get("PATH", "")


# -- Project information -----------------------------------------------------

project = "scConfluence"
copyright = "2024, Jules Samaran, Gabriel Peyré, Laura Cantini"
author = "Jules Samaran, Gabriel Peyré, Laura Cantini"

# The full version, including alpha/beta/rc tags
release = package_version("scconfluence")


# -- General configuration ---------------------------------------------------

# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named 'sphinx.ext.*') or your custom
# ones.
extensions = ["sphinx.ext.autodoc", "sphinx.ext.napoleon", "nbsphinx"]

# Tutorials require downloaded datasets and model training. Validate them with
# scripts/check_tutorials.py; documentation builds render their saved outputs.
nbsphinx_execute = "never"

# Add any paths that contain templates here, relative to this directory.
templates_path = ["_templates"]

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path.
exclude_patterns = []


# -- Options for HTML output -------------------------------------------------

# The theme to use for HTML and HTML Help pages.  See the documentation for
# a list of builtin themes.
#
html_theme = "furo"

html_title = "scConfluence"
# Add any paths that contain custom static files (such as style sheets) here,
# relative to this directory. They are copied after the builtin static files,
# so a file named "default.css" will overwrite the builtin "default.css".
html_static_path = []
