# Configuration file for the Sphinx documentation builder.
#
# This file only contains a selection of the most common options. For a full
# list see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# %% Path setup

# If extensions (or modules to document with autodoc) are in another directory,
# add these directories to sys.path here. If the directory is relative to the
# documentation root, use os.path.abspath to make it absolute, like shown here.
#
import importlib
import inspect
import os
import sys
import types
from matplotlib import MatplotlibDeprecationWarning
import warnings
from sphinx_gallery.sorting import ExplicitOrder

sys.path.insert(0, os.path.join(os.path.abspath(os.path.dirname(__file__)), 'ext'))


# %% Project information

project = 'xoa'
copyright = '2020-2026, Shom'
author = 'Shom'

# The full version, including alpha/beta/rc tags
import xoa

release = xoa.__version__
xoa.register_accessors(xoa=False, meta=True, decode_sigma=True)


# %% General configuration

# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named 'sphinx.ext.*') or your custom
# ones.
extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.autosummary',
    'sphinx.ext.intersphinx',
    'sphinx.ext.napoleon',
    'sphinx.ext.viewcode',
    "sphinx.ext.extlinks",
    "sphinx.ext.mathjax",
    "sphinx.ext.githubpages",
    "IPython.sphinxext.ipython_directive",
    "IPython.sphinxext.ipython_console_highlighting",
    'genoptions',
    'genmetaspecs',
    'gentide',
    'genlogos',
    'genfigs',
    'sphinxarg.ext',
    'sphinxcontrib.programoutput',
    'sphinx_autosummary_accessors',
    'sphinx_gallery.gen_gallery',
    'xoa.cfgm',
]

# Add any paths that contain templates here, relative to this directory.
import sphinx_autosummary_accessors

templates_path = ['_templates', sphinx_autosummary_accessors.templates_path]

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path.
exclude_patterns = ['_build', 'Thumbs.db', '.DS_Store']

# A list of ignored prefixes for module index sorting.
modindex_common_prefix = ['xoa.']

# %% Options for HTML output

# The theme to use for HTML and HTML Help pages.  See the documentation for
# a list of builtin themes.
#
html_theme = 'sphinx_book_theme'

# Add any paths that contain custom static files (such as style sheets) here,
# relative to this directory. They are copied after the builtin static files,
# so a file named "default.css" will overwrite the builtin "default.css".
html_static_path = ['_static']

html_theme_options = {
    "logo": {
        "image_light": "_static/xoa-logo-light.png",
        "image_dark": "_static/xoa-logo-dark.png",
    },
    "repository_url": "https://github.com/shom-fr/xoa",
    "repository_branch": "develop",
    "use_repository_button": True,
    "use_issues_button": True,
    "use_source_button": True,
    "path_to_docs": "doc/",
}


# %% Autosumarry
autosummary_generate = True
autosummary_ignore_module_all = False  # document what a module lists in __all__, even if imported


def _set_reexports_as_all(modname, prefixes):
    """List the objects that a package re-exports as its `__all__`, to have them documented"""
    mod = importlib.import_module(modname)
    mod.__all__ = [
        name
        for name, obj in vars(mod).items()
        if not name.startswith("_")
        and (inspect.isfunction(obj) or inspect.isclass(obj))
        and getattr(obj, "__module__", "").startswith(prefixes)
    ]


for _modname, _prefixes in {
    "xoa.meta": ("xoa.meta",),
    "xoa.plot": ("xoa.plot", "xoa.core.plot"),
    "xoa.tide": ("xoa.tide",),
}.items():
    _set_reexports_as_all(_modname, _prefixes)

# %% Intersphinx
intersphinx_mapping = {
    'python': ('https://docs.python.org/fr/3/', None),
    'cmocean': ('https://matplotlib.org/cmocean/', None),
    'configobj': ('https://configobj.readthedocs.io/en/latest/', None),
    'dask': ('https://docs.dask.org/en/stable/', None),
    'matplotlib': ('https://matplotlib.org/stable/', None),
    'numba': ('https://numba.readthedocs.io/en/stable/', None),
    'numpy': ("https://numpy.org/doc/stable/", None),
    'pandas': ('https://pandas.pydata.org/docs/', None),
    'scipy': ('https://docs.scipy.org/doc/scipy/', None),
    'xarray': ('https://docs.xarray.dev/en/stable/', None),
    'gsw': ('https://teos-10.github.io/GSW-Python', None),
    # 'xesmf': ("https://xesmf.readthedocs.io/en/latest/", None)
}

# %% Napoleon
napoleon_use_admonition_for_examples = False
napoleon_use_admonition_for_notes = True
napoleon_use_admonition_for_references = False
napoleon_use_rtype = False

# %% Genoptions
genoptions_table = 'genoptions/table.txt'
genoptions_declarations = 'genoptions/declarations.txt'

# %% Cfgm
cfgm_get_cfgm_func = "xoa.meta.general._get_cfgm_"
cfgm_rst_file = "meta.txt"

# %% Extlinks
extlinks = {
    "issue": ("https://github.com/shom-fr/xoa/issues/%s", "GH%s"),
    "pull": ("https://github.com/shom-fr/xoa/pulls/%s", "PR%s"),
}

# %% Nbsphinx
# nbsphinx_timeout = 120  # in seconds

# %% Sphinx gallery
TUTORIALS_ORDER = [
    "plot_options",
    "plot_parallel",
    "plot_cfgm",
    "plot_naming",
    "plot_naming_specs",
    "plot_maps_vectors",
    "plot_map_decorations",
    "plot_colormaps_effects",
    "plot_taylor_diagram",
    "plot_wave_rose",
    "plot_grid_tools",
    "plot_distances",
    "plot_neighbors",
    "plot_geosel",
    "plot_tiles",
    "plot_sigma_levels",
    "plot_layer_thicknesses",
    "plot_croco_uv_depths",
    "plot_croco_section",
    "plot_regrid_interp",
    "plot_kriging",
    "plot_kriging_sst",
    "plot_filter_space",
    "plot_filter_time",
    "plot_decimate",
    "plot_gulfstream_dynamics",
    "plot_dimensionless_numbers",
    "plot_flow_advection",
    "plot_mixed_layer",
    "plot_vertical_modes",
    "plot_croco_rossby",
    "plot_tide_station",
    "plot_tide_map",
    "plot_stataccum",
    "plot_mercator_argo",
    "plot_hycom_gdp",
]


class TutorialsSortKey:
    """Sort the tutorials of a section like in `TUTORIALS_ORDER`"""

    def __init__(self, src_dir):
        self.src_dir = src_dir

    def __call__(self, filename):
        return TUTORIALS_ORDER.index(os.path.splitext(filename)[0])


warnings.simplefilter("ignore", MatplotlibDeprecationWarning)
sphinx_gallery_conf = {
    "examples_dirs": "../tutorials",
    "gallery_dirs": "tutorials",
    "subsection_order": ExplicitOrder(
        [
            "../tutorials/config",
            "../tutorials/meta",
            "../tutorials/graphics",
            "../tutorials/grids",
            "../tutorials/vertical",
            "../tutorials/regrid",
            "../tutorials/filtering",
            "../tutorials/dynamics",
            "../tutorials/tides",
            "../tutorials/evaluation",
        ]
    ),
    "within_subsection_order": TutorialsSortKey,
    "binder": {
        'org': 'shom-fr',
        'repo': 'xoa',
        'branch': 'master',
        'binderhub_url': 'https://mybinder.org',
        'dependencies': ['./binder/environment.yml', './binder/apt.txt', './binder/setup.py'],
        'notebooks_dir': 'notebooks',
        'use_jupyter_lab': True,
    },
}

# %% IPython
ipython_warning_is_error = False

# %% User directives


def _close_figures(app, docname, source):
    """Close the figures that the ``ipython`` directives of the previous pages left open"""
    import matplotlib.pyplot as plt

    plt.close("all")


def _skip_class_aliases(app, what, name, obj, skip, options):
    """Do not document the aliases of classes, like the deprecated ``CFDataArrayAccessor``"""
    if inspect.isclass(obj) and obj.__name__ != name:
        return True


def _skip_builtin_methods(app, what, name, obj, skip, options):
    """Do not document methods inherited from builtin types, like ``int.from_bytes``"""
    if what in ("class", "exception", "method") and isinstance(
        obj, (types.BuiltinMethodType, types.MethodDescriptorType)
    ):
        return True


def setup(app):
    app.add_css_file('custom.css')
    app.connect("source-read", _close_figures)
    app.connect("autodoc-skip-member", _skip_class_aliases)
    app.connect("autodoc-skip-member", _skip_builtin_methods)

    app.add_object_type(
        'confopt',
        'confopt',
        objname='configuration option',
        indextemplate='pair: %s; configuration option',
    )
    app.add_object_type(
        'confsec',
        'confsec',
        objname='configuration section',
        indextemplate='pair: %s; configuration section',
    )
    app.add_object_type(
        'confval',
        'confval',
        objname='sphinx configuration value',
        indextemplate='pair: %s; sphinx configuration value',
    )
