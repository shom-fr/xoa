"""
Terrain following parametric vertical coordinates

This follows the CF conventions for
`Parametric Vertical Coordinates <http://cfconventions.org/Data/cf-conventions/cf-conventions-1.8/cf-conventions.html#parametric-v-coord>`_.

"""

# Copyright 2020-2026 Shom
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import re

import numpy as np
import xarray as xr

from . import coords as xcoords
from . import exceptions, meta, misc
from .core import num as cnum
from .core import sigma as core_sigma
from .core.parallel import wrap_lazy

# %% Constants

#: To convert from formula terms to CF names
FORMULA_TERMS_TO_CF_NAMES = {
    'c': 'cs',  # C
    's': 'sig',
    'sigma': 'sig',
    'eta': 'ssh',
    'depth': 'bathy',
    'depth_c': 'hc',
    'a': 'thetas',
    'b': 'thetab',
}

#: CF names that are known to have horizontal dimensions
HORIZONTAL_TERMS = ["ssh", "bathy", "hc"]


# %% Low level routines
#
# Core computation functions are now guvectorized functions imported from xoa.core.sigma
# These are universal functions that work efficiently with xarray.apply_ufunc

_atmosphere_sigma_ = core_sigma.atmosphere_sigma_coordinate
_ocean_sigma_ = core_sigma.ocean_sigma_coordinate
_ocean_s_ = core_sigma.ocean_s_coordinate
_ocean_s_g1_ = core_sigma.ocean_s_coordinate_g1
_ocean_s_g2_ = core_sigma.ocean_s_coordinate_g2


# %% Wrapper


def _check_ref_(ref, dtype=float):
    if ref not in ("datum", "surface"):
        raise exceptions.XoaSigmaError(f'Invalid ref: {ref}. Must be "datum" or "surface"')
    return np.dtype(dtype).type(ref == "datum")


def _format_z_(z, sig, ref):
    """Format the height and tag its vertical reference"""
    z = meta.get_meta_specs(sig).format_data_var(z, "z", format_coords=False, rename_dims=False)
    if ref == "surface":
        z.attrs.pop("standard_name", None)  # altitude is relative to the geoid
        z.attrs["long_name"] = "Height relative to the free surface"
        z.attrs["xoa_vertical_ref"] = "surface"
    return z


def _apply_ocean_s_(func, sig, ssh, bathy, hc, thetas, thetab, cs, cs_type, dask, ref):
    # Stretching curve
    if cs is None:
        if None in (thetas, thetab):
            raise exceptions.XoaSigmaError("thetas and thetab must be provided when cs is not")
        cs = get_cs(sig, thetas, thetab, cs_type)

    # Checks dims
    if np.ndim(hc) and set(hc.dims) != set(bathy.dims):
        raise exceptions.XoaSigmaError("Incompatible dimensions between bathy and hc")

    # Call core routine
    dtype = cnum.get_float_dtype(sig, ssh, bathy, hc, cs)
    zdim = sig.dims[0]
    depth = xr.apply_ufunc(
        wrap_lazy(func, sig, ssh, bathy, hc, cs),
        sig,
        ssh,
        bathy,
        cnum.cast_scalar(hc, dtype),
        cs,
        _check_ref_(ref, dtype),
        input_core_dims=[[zdim], [], [], [], [zdim], []],
        output_core_dims=[[zdim]],
        exclude_dims={zdim},
        dask=dask,
        dask_gufunc_kwargs={"output_sizes": {zdim: sig.shape[0]}},
    )

    return _format_z_(depth.astype(dtype, copy=False), sig, ref)


# %% High level routines


def atmosphere_sigma_coordinate(sig, ps, ptop, dask="parallelized", cache=None):
    """Convert from sigma [0, 1] to pressure in an atmospheric model

    .. note:: This function is dask-aware since it delegates the core computation to
        :func:`xarray.apply_ufunc`.

    Source:
        `Atmosphere sigma coordinate  <http://cfconventions.org/Data/cf-conventions/cf-conventions-1.8/cf-conventions.html#_atmosphere_sigma_coordinate>`_

    Formula:
        .. math::

            p = p_{top} + \\sigma * (p_{surf}-p_{top})

    Sigma standard name:
        ``atmosphere_sigma_coordinate``

    Formula terms:
        ``sigma: var1 ps: var2 ptop: var3``

    Parameters
    ----------
    sig: xarray.DataArray
        Sigma coordinates range from 0 to 1 (:math:`\\sigma` | ``sigma``)
    ps: xarray.DataArray
        Surface air pressure (:math:`p_{surf}` | ``ps``)
    ptop: xarray.DataArray
        Air pressure at top of model (:math:`p_{top}` | ``ptop``)

    Returns
    -------
    xarray.DataArray
        Air pressure in Pa (:math:`p`)
    """

    if cache is not None:
        exceptions.xoa_warn("The `cache` parameter is currently not used.")

    # Call core routine
    dtype = cnum.get_float_dtype(sig, ps, ptop)
    zdim = sig.dims[0]
    p = xr.apply_ufunc(
        wrap_lazy(_atmosphere_sigma_, sig, ps, ptop),
        sig,
        ps,
        cnum.cast_scalar(ptop, dtype),
        input_core_dims=[[zdim], [], []],
        output_core_dims=[[zdim]],
        exclude_dims={zdim},
        dask=dask,
        dask_gufunc_kwargs={"output_sizes": {zdim: sig.shape[0]}},
    )

    # Format
    return meta.get_meta_specs(sig).format_data_var(
        p.astype(dtype, copy=False),
        "plev",
        format_coords=False,
        rename_dims=False,
    )


def ocean_sigma_coordinate(sig, ssh, bathy, dask="parallelized", cache=None, ref="datum"):
    """Convert from sigma [-1, 0] to z heights (positive up) in an ocean model

    .. note:: This function is dask-aware since it delegates the core computation to
        :func:`xarray.apply_ufunc`.

    Source:
        `Ocean sigma coordinate <http://cfconventions.org/Data/cf-conventions/cf-conventions-1.8/cf-conventions.html#_ocean_sigma_coordinate>`_

    Formula:
        .. math::

            z = \\eta + \\sigma * (\\eta+h)

    Sigma standard name:
        ``ocean_sigma_coordinate``

    Formula terms:
        ``sigma: var1 eta: var2 depth: var3``

    Parameters
    ----------
    sig: xarray.DataArray
        Sigma coordinates ranging from -1 to 0 (:math:`\\sigma` | ``sigma``)
    ssh: xarray.DataArray
        Sea surface height (:math:`\\eta` | ``eta``)
    bathy: xarray.DataArray
        Positive sea floor depth (:math:`h` | ``depth``)
    ref: {"datum", "surface"}
        Reference of the heights: the fixed datum of the formula, where the sea surface
        height is zero so that the free surface is at ``ssh``, or the free surface,
        where the heights are zero (``ssh`` is subtracted).

    Returns
    -------
    xarray.DataArray
        Height in m, negative in the ocean and positive up (:math:`z`)
    """
    if cache is not None:
        exceptions.xoa_warn("The `cache` parameter is currently not used.")

    # Compute
    if not set(bathy.dims) <= set(ssh.dims):
        raise exceptions.XoaSigmaError("Incompatible dimensions between bathy and ssh")

    # Call core routine
    dtype = cnum.get_float_dtype(sig, ssh, bathy)
    zdim = sig.dims[0]
    depth = xr.apply_ufunc(
        wrap_lazy(_ocean_sigma_, sig, ssh, bathy),
        sig,
        ssh,
        bathy,
        _check_ref_(ref, dtype),
        input_core_dims=[[zdim], [], [], []],
        output_core_dims=[[zdim]],
        exclude_dims={zdim},
        dask=dask,
        dask_gufunc_kwargs={"output_sizes": {zdim: sig.shape[0]}},
    )

    return _format_z_(depth.astype(dtype, copy=False), sig, ref)


def get_cs(sig, thetas, thetab, cs_type=None):
    """Get a s-coordinate stretching curve

    Parameters
    ----------
    sig: xarray.DataArray
        Sigma coordinates range from 0 to 1 (:math:`s` | ``s``)
    thetas: xarray.DataArray
        Surface control parameter (:math:`a` | ``a``)
    thetab: xarray.DataArray
        Bottom control parameter (:math:`b` | ``b``)
    cs_type: str, None
        Stretching type:
            ``None`` (default):

             .. math::

                 C & = (1-b)*\\frac{\\sinh(a*s)}{\\sinh(a)} +  b*\\left[\\frac{\\tanh(a*(s+0.5))}{2*\\tanh(0.5*a)} - 0.5\\right]

    Returns
    -------
    xarray.DataArray
        Stretching curve (:math:`C` | ``C``)

    Example
    -------
    .. code-block:: python

        >>> sig = xr.DataArray(np.linspace(-1, 0, 10), dims="sig")
        >>> cs = get_cs(sig, thetas=7.0, thetab=2.0)

    See also
    --------
    ocean_s_coordinate
    ocean_s_coordinate_g1
    ocean_s_coordinate_g2
    """
    s, a, b = sig, thetas, thetab
    cs = np.sinh(s * a) * (1 - b) / np.sinh(a)
    cs = cs + b * (np.tanh(a * (s + 0.5)) / (2 * np.tanh(0.5 * a)) - 0.5)
    cs = cs.astype(cnum.get_float_dtype(sig, thetas, thetab))
    if hasattr(cs, "coords"):
        cs.name = None
        cs = meta.get_meta_specs(sig).format_data_var(
            cs, "cs", format_coords=False, rename_dims=False
        )
    return cs


def ocean_s_coordinate(
    sig,
    ssh,
    bathy,
    hc,
    thetas=None,
    thetab=None,
    cs=None,
    cs_type=None,
    cache=None,
    dask="parallelized",
    ref="datum",
):
    """Convert from s [-1, 0] to z heights (positive up) in an ocean model

    .. note:: This function is dask-aware since it delegates the core computation to
        :func:`xarray.apply_ufunc`.

    Source:
        `Ocean s-coordinate <http://cfconventions.org/Data/cf-conventions/cf-conventions-1.8/cf-conventions.html#_ocean_s_coordinate>`_

    Formula:
        .. math::

            z & = \\eta*(1+s) + h_c*s + (h-h_c)*C

            C & = (1-b)*\\frac{\\sinh(a*s)}{\\sinh(a)} +  b*\\left[\\frac{\\tanh(a*(s+0.5))}{2*\\tanh(0.5*a)} - 0.5\\right]

    Sigma standard name:
        ``ocean_s_coordinate``

    Formula terms:
        ``s: var1 eta: var2 depth: var3 a: var4 b: var5 depth_c: var6``

    Parameters
    ----------
    sig: xarray.DataArray
        Sigma coordinates ranging from -1 to 0 (:math:`s` | ``s``)
    ssh: xarray.DataArray
        Sea surface height (:math:`\\eta` | ``eta``)
    bathy: xarray.DataArray
        Positive sea floor depth (:math:`h` | ``depth``)
    hc: xarray.DataArray, float
        Positive critical depth (:math:`h_c` | ``depth_c``)
    thetas: xarray.DataArray, None
        Surface control parameter (:math:`a` | ``a``).
        Required if ``cs`` is not provided.
    thetab: xarray.DataArray, None
        Bottom control parameter (:math:`b` | ``b``).
        Required if ``cs`` is not provided.
    cs: xarray.DataArray, None
        Stretching curve, which defaults to the formula above
        computed by :func:`get_cs` (:math:`C` | ``C``)
    cs_type: str, None
        Stretching type (see :func:`get_cs`)
    ref: {"datum", "surface"}
        Reference of the heights: the fixed datum of the formula, where the sea surface
        height is zero so that the free surface is at ``ssh``, or the free surface,
        where the heights are zero (``ssh`` is subtracted).
    cache: dict
        Deprecated, currently unused.

    Returns
    -------
    xarray.DataArray
        Height relative to the surface in m, negative in the ocean and positive up (:math:`z`)
    """
    if cache is not None:
        exceptions.xoa_warn("The `cache` parameter is currently not used.")

    return _apply_ocean_s_(_ocean_s_, sig, ssh, bathy, hc, thetas, thetab, cs, cs_type, dask, ref)


def ocean_s_coordinate_g1(
    sig,
    ssh,
    bathy,
    hc,
    thetas=None,
    thetab=None,
    cs=None,
    cs_type=None,
    cache=None,
    dask="parallelized",
    ref="datum",
):
    """Convert from s [-1, 0] generic form 1 to z heights (positive up) in an ocean model

    .. note:: This function is dask-aware since it delegates the core computation to
        :func:`xarray.apply_ufunc`.

    Source:
        `Ocean s-coordinate, generic form 1 <http://cfconventions.org/cf-conventions/cf-conventions.html#_ocean_s_coordinate_generic_form_1>`_

    Formula:
        .. math::

            z & = S + \\eta*(1+s) + (1 + S / h)

            S & = h_c s + (h - h_c) C

            C & = (1-b)*\\frac{\\sinh(a*s)}{\\sinh(a)} +  b*\\left[\\frac{\\tanh(a*(s+0.5))}{2*\\tanh(0.5*a)} - 0.5\\right]



    Sigma standard name:
        ``ocean_s_coordinate_g1``

    Formula terms:
        ``s: var1 C: var2 eta: var3 depth: var4 depth_c: var5``

    Parameters
    ----------
    sig: xarray.DataArray
        Sigma coordinates ranging from -1 to 0 (:math:`s` | ``s``)
    ssh: xarray.DataArray
        Sea surface height (:math:`\\eta` | ``eta``)
    bathy: xarray.DataArray
        Positive sea floor depth (:math:`h` | ``depth``)
    hc: xarray.DataArray, float
        Positive critical depth (:math:`h_c` | ``depth_c``)
    thetas: xarray.DataArray, None
        Surface control parameter (:math:`a` | ``a``).
        Optional if ``cs`` is provided.
    thetab: xarray.DataArray, None
        Bottom control parameter (:math:`b` | ``b``).
        Optional if ``cs`` is provided.
    cs: xarray.DataArray, None
        Stretching curve, which defaults to the formula above
        computed by :func:`get_cs` (:math:`C` | ``C``)
    cs_type: str, None
        Stretching type (see :func:`get_cs`)
    ref: {"datum", "surface"}
        Reference of the heights: the fixed datum of the formula, where the sea surface
        height is zero so that the free surface is at ``ssh``, or the free surface,
        where the heights are zero (``ssh`` is subtracted).
    cache: dict
        Deprecated, currently unused.

    Returns
    -------
    xarray.DataArray
        Height relative to the surface in m, negative in the ocean and positive up (:math:`z`)
    """
    if cache is not None:
        exceptions.xoa_warn("The `cache` parameter is currently not used.")

    return _apply_ocean_s_(
        _ocean_s_g1_, sig, ssh, bathy, hc, thetas, thetab, cs, cs_type, dask, ref
    )


def ocean_s_coordinate_g2(
    sig,
    ssh,
    bathy,
    hc,
    thetas=None,
    thetab=None,
    cs=None,
    cs_type=None,
    cache=None,
    dask="parallelized",
    ref="datum",
):
    """Convert from s [-1, 0] generic form 2 to z heights (positive up) in an ocean model

    .. note:: This function is dask-aware since it delegates the core computation to
        :func:`xarray.apply_ufunc`.

    Source:
        `Ocean s-coordinate, generic form 2 <http://cfconventions.org/Data/cf-conventions/cf-conventions-1.8/cf-conventions.html#_ocean_s_coordinate_generic_form_2>`_

    Formula:
        .. math::

            z & = \\eta + (\\eta + h) * S

            S & = \\frac{h_c s + h C}{h_c + h}

            C & = (1-b)*\\frac{\\sinh(a*s)}{\\sinh(a)} +  b*\\left[\\frac{\\tanh(a*(s+0.5))}{2*\\tanh(0.5*a)} - 0.5\\right]

    Sigma standard name:
        ``ocean_s_coordinate_g2``

    Formula terms:
        ``s: var1 C: var2 eta: var3 depth: var4 depth_c: var5``

    Parameters
    ----------
    sig: xarray.DataArray
        Sigma coordinates ranging from -1 to 0 (:math:`s` | ``s``)
    ssh: xarray.DataArray
        Sea surface height (:math:`\\eta` | ``eta``)
    bathy: xarray.DataArray
        Positive sea floor depth (:math:`h` | ``depth``)
    hc: xarray.DataArray, float
        Positive critical depth (:math:`h_c` | ``depth_c``)
    thetas: xarray.DataArray, None
        Surface control parameter (:math:`a` | ``a``).
        Optional if ``cs`` is provided.
    thetab: xarray.DataArray, None
        Bottom control parameter (:math:`b` | ``b``).
        Optional if ``cs`` is provided.
    cs: xarray.DataArray, None
        Stretching curve, which defaults to the formula above
        computed by :func:`get_cs` (:math:`C` | ``C``)
    cs_type: str, None
        Stretching type (see :func:`get_cs`)
    ref: {"datum", "surface"}
        Reference of the heights: the fixed datum of the formula, where the sea surface
        height is zero so that the free surface is at ``ssh``, or the free surface,
        where the heights are zero (``ssh`` is subtracted).
    cache: dict
        Deprecated, currently unused.

    Returns
    -------
    xarray.DataArray
        Height relative to the surface in m, negative in the ocean and positive up (:math:`z`)
    """
    if cache is not None:
        exceptions.xoa_warn("The `cache` parameter is currently not used.")

    return _apply_ocean_s_(
        _ocean_s_g2_, sig, ssh, bathy, hc, thetas, thetab, cs, cs_type, dask, ref
    )


#: Supported sigma coordinates
SIGMA_COORDINATE_FUNCTIONS = {
    "atmosphere_sigma_coordinate": atmosphere_sigma_coordinate,
    "ocean_sigma_coordinate": ocean_sigma_coordinate,
    "ocean_s_coordinate": ocean_s_coordinate,
    "ocean_s_coordinate_g1": ocean_s_coordinate_g1,
    "ocean_s_coordinate_g2": ocean_s_coordinate_g2,
}


# %% File decoding


def _ds_search_ci_(ds, name):
    """Case insensitive search in data_vars, coords and attrs of a dataset

    Parameters
    ----------
    ds: xarray.Dataset
    name: str
        Requested name

    Returns
    -------
    str
        Real name
    """
    lname = name.lower()
    for cat in "data_vars", "coords", "attrs":
        pool = getattr(ds, cat)
        names = [nm for nm in pool.keys()]
        lnames = [nm.lower() for nm in names]
        if lname in lnames:
            return names[lnames.index(lname)]


_re_ft_split_terms = re.compile(r'\b\s+\b').split

_re_ft_split_item = re.compile(r'\s*:\s*').split


def decode_formula_terms(attr):
    """Parse the formula_terms attribute

    Parameters
    ----------
    attr: str
        Attribute value

    Returns
    -------
    dict

    Example
    -------
    .. ipython:: python

        @suppress
        from xoa.sigma import decode_formula_terms
        decode_formula_terms(
            's: sc_r C: Cs_r eta: zeta depth: h depth_c: hc')
    """
    terms = {}
    for item in _re_ft_split_terms(attr):
        item = _re_ft_split_item(item)
        if len(item) != 2:
            raise exceptions.XoaSigmaError("Malformed formula_terms attribute: " + attr)
        terms[item[0]] = item[1]
    return terms


def get_sigma_terms(ds, vloc=None, hlocs=None, rename=False):
    """Get sigma terms from a dataset as another dataset

    It operates like this:

    1. Search for the sigma variables.
    2. Parse their ``formula_terms`` attribute.
    3. Create a dict for each locations from names in datasets to
       :mod:`xoa.meta` compliant names that are also used in conversion
       functions.

    Parameters
    ----------
    ds: xarray.Dataset
    vloc: str, {"any", None}, False
        Staggered grid vertical location.
        If any or None, results for all locations are returned.
    hlocs: None, list of str
        A list of horizontal grid locations

    Returns
    -------
    dict, dict of dict, dict of dict of dict
        A dict is generated for a given sigma variable,
        whose keys are array names, like ``"sc_r"``,
        and values are :mod:`~xoa.meta` names, like ``"sig"``.
        A special key is the ``"type"`` whose corresponding value
        is the ``standard_name``, stripped from its potential staggered grid
        location indicator.
        If ``loc`` is ``"any"`` or ``None``,
        each dict is embedded in a master dict
        whose keys are staggered grid location. If no location is found,
        the key is set ``None``.

    Raises
    ------
    xoa.sigma.exceptions.XoaSigmaError
        In case of:

        - inconsistent staggered grid location in dataarrays
          as checked by :meth:`xoa.meta.SGLocator.get_location`
        - no standard_name in sigma/s variable
        - a malformed formula
        - a formula term variable that is not found in the dataset
        - an unknown formula term name
    """
    # Get sigma arrays
    meta_specs = meta.get_meta_specs(ds)
    vsingle = vloc not in ("any", None)
    hsingle = not isinstance(hlocs, list)
    if hsingle:
        hlocs = [hlocs]
    sigs = meta_specs.search(ds, 'sig', loc=vloc, single=False)
    terms = {}
    for sig in sigs:
        # Check standard_name and get loc
        if "standard_name" not in sig.attrs:
            raise exceptions.XoaSigmaError(
                "No standard_name attribute found in sigma/s variable name: " + sig.name
            )
        standard_name = meta_specs.sglocator.parse_attr("standard_name", sig.standard_name)[0]
        # The loc is also parsed from the name, like "rho" from "s_rho" with croco specs
        loc = meta_specs.sglocator.get_loc_from_da(sig)
        # skip this one
        if standard_name not in SIGMA_COORDINATE_FUNCTIONS:
            continue
        # Get formula terms
        if "formula_terms" not in sig.attrs:
            raise exceptions.XoaSigmaError(
                f"Sigma/s type variable {sig.name} has no formula_term attribute"
            )
        formula_terms = decode_formula_terms(sig.formula_terms)

        # Loop in horizontal locations
        subterms = terms[loc] = {}
        for hloc in hlocs:
            # Check terms
            subsubterms = subterms[hloc] = {sig.name: "sig", "type": standard_name}
            for fname, fvname in formula_terms.items():
                # xoa.meta name
                # TODO: handle mising cs and fallback with thetas and thetab
                if fname.lower() not in FORMULA_TERMS_TO_CF_NAMES:
                    raise exceptions.XoaSigmaError("Unknown formula term name: " + fname)
                meta_name = FORMULA_TERMS_TO_CF_NAMES[fname.lower()]

                # Real name
                if meta_name in HORIZONTAL_TERMS:
                    fvname = meta_specs.sglocator.format_attr("name", fvname, hloc)
                vname = _ds_search_ci_(ds, fvname)
                if vname is None:
                    raise exceptions.XoaSigmaError("Formula array not found: " + fvname)

                subsubterms[vname] = meta_name

    if hsingle:
        for subterms in terms.values():
            subsubterms = subterms[hloc]
            del subterms[hloc]
            subterms.update(subsubterms)
    if vsingle:
        return subterms if sigs else None
    return terms

    # # Rename terms in dict or ds
    # ds = ds.rename({sigma.name: "sig"})
    # for term_name, da_name_ in terms.items():
    #     da_name = _ds_search_ci_(ds, da_name_)
    #     if da_name is None:
    #         exceptions.xoa_warn("Formula term dataarray not found: " + da_name_)
    #     ds = ds.rename({da_name: term_name})
    # return ds


@misc.ERRORS.format_function_docstring
def decode_sigma(ds, rename=False, hlocs=None, ref="datum", errors="raise"):
    """Compute heights from sigma-like variable in a dataset using CF conventions

    This makes use of the :class:`~xoa.meta.MetaSpecs` instance that is retrieved
    with :func:`xoa.meta.get_meta_specs` with ``ds`` as an argument in order to
    find needed variables.
    If the dataset is not found to have sigma-like coordinates,
    a simple copy is returned.

    When a data variable that has the same dimensions is found,
    the computed coordinate is transposed properly and assigned
    to the variable as a coordinate array.

    Parameters
    ----------
    ds: xarray.Dataset
        Dataset that contains everything needed to compute heights
    rename: bool
        Rename and format arrays to make them compliant with
        :mod:`xoa.meta`
    hlocs: None, list of str
        Horizontal staggered grid locations to search for "bathy" and "ssh".
        By default, no location is assumed.
    ref: {{"datum", "surface"}}
        Reference of the heights: the fixed datum of the formulas, at which the
        sea surface height is zero, or the free surface, at which the heights are zero.
        See :func:`ocean_sigma_coordinate`.
    {errors}

    Return
    ------
    xarray.Dataset
    """
    # Init
    ds = ds.copy()
    ds0 = ds.copy()
    meta_specs = meta.get_meta_specs(ds)
    errors = misc.ERRORS[errors]
    _check_ref_(ref)

    # Decode formula terms
    try:
        all_terms = get_sigma_terms(ds, vloc=None, hlocs=hlocs)
        if all_terms is None:
            return ds
    except exceptions.XoaSigmaError as e:
        if errors == "raise":
            raise e
        if errors == "warn":
            exceptions.xoa_warn(f"Error while decoding sigma coords: {e}. Skipping...")
        return ds

    # Loop on locations
    sigma_type = None
    done = {}
    hsingle = not isinstance(hlocs, (list, tuple))
    if hsingle:
        hlocs = [hlocs]
    for vloc, vterms in all_terms.items():
        for hloc in hlocs:
            terms = vterms if hsingle else vterms[hloc]
            hloc = meta_specs.sglocator.parse_loc_arg(hloc)
            sigma_type = terms.pop("type")

            # Args: keys are meta names, values are dataarrays
            kwargs = {}
            for vname, meta_name in terms.items():
                if meta_name in HORIZONTAL_TERMS:
                    vname = meta_specs.sglocator.format_attr("name", vname, hloc)
                kwargs[meta_name] = ds[vname]

            # Compute depth/altitude/pressure
            func = SIGMA_COORDINATE_FUNCTIONS[sigma_type]
            # cache = {}
            # kwargs['cache'] = cache
            if sigma_type.startswith("ocean"):
                kwargs["ref"] = ref
            height = func(**kwargs)

            # Format
            # The rho vertical level is implicit at a given horizontal location, like "u"
            loc = hloc if hloc and vloc == "rho" else (hloc or "") + (vloc or "")
            height = meta_specs.sglocator.format_dataarray(height, loc)

            # Never write twice to the same height, as when the meta specs have no location
            # in their names (the croco specs must be used for CROCO)
            if height.name in done:
                e = exceptions.XoaSigmaError(
                    f"Height {height.name!r} would be written twice, at the {done[height.name]!r} "
                    f"and {loc!r} locations. Please use meta specs whose names have a location, "
                    "like croco."
                )
                if errors == "raise":
                    raise e
                if errors == "warn":
                    exceptions.xoa_warn(f"Error while decoding sigma coords: {e}. Skipping...")
                return ds0
            done[height.name] = loc

            # Transpose if appropriate and set as coordinate
            transposed = False
            as_coord = False
            for da in ds.data_vars.values():
                if set(height.dims) <= set(da.dims):
                    if not transposed:
                        height = xcoords.transpose(height, da, "compat")
                        transposed = True
                    ds[da.name] = da.assign_coords({height.name: height})
                    as_coord = True

            # Make sure it is in the dataset
            if not as_coord:
                ds.coords[height.name] = height

    if sigma_type:
        ds.encoding["xoa_sigma_type"] = sigma_type
    return ds


def decode_cf_sigma(*args, **kwargs):
    exceptions.xoa_warn(
        "decode_cf_sigma is deprecated. Please use decode_sigma instead.", "deprecation"
    )
    return decode_sigma(*args, **kwargs)
