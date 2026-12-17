"""
Attributes of derived variables

When a variable is transformed, like averaged, integrated or turned into a spectrum, its
result is a new quantity: its attributes describe the transformation and its source, like
``long_name="Power spectral density of Temperature"`` and ``units="degC2 cpd-1"``, and
the attributes that only hold for the source, like ``standard_name`` or ``valid_min``,
are dropped.

- :func:`get_derived_attrs` and :func:`assign_derived_attrs` build and set these
  attributes.
- :func:`units_power`, :func:`units_multiply` and :func:`units_divide` combine units
  as strings, following the syntax of udunits, like ``"(m s-1)2"`` or ``"m2 cpkm-1"``.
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

import xarray as xr

#: Units made of a single symbol, without exponent, like ``m`` or ``cpd``
_SIMPLE_UNITS = re.compile(r"^[A-Za-z_]+$")


def _is_atomic(units):
    """Tell if units need no parentheses before an exponent: ``m``, not ``m2`` or ``m s-1``"""
    return bool(_SIMPLE_UNITS.match(units))


def units_power(units, power):
    """Raise units to a power, like ``"m s-1"`` squared to ``"(m s-1)2"``

    Parameters
    ----------
    units: str, None
    power: int

    Return
    ------
    str, None
        None without `units`.

    Example
    -------
    .. ipython:: python

        @suppress
        from xoa.meta import units_power
        units_power("m", 2)
        units_power("m s-1", 2)
        units_power("s", -1)
    """
    if not units:
        return None
    if power == 1:
        return units
    return f"{units}{power}" if _is_atomic(units) else f"({units}){power}"


def units_multiply(units, other):
    """Multiply units, like ``"N"`` by ``"m"`` to ``"N m"``

    A trailing division by `other`, as written by :func:`units_divide`, cancels out,
    like ``"m2 cpkm-1"`` times ``"cpkm"`` that gives ``"m2"``.

    Parameters
    ----------
    units, other: str, None

    Return
    ------
    str, None
        None without `units`, since the product is then unknown, and `units` without
        `other`.

    Example
    -------
    .. ipython:: python

        @suppress
        from xoa.meta import units_multiply
        units_multiply("m s-1", "m")
        units_multiply("m2 cpkm-1", "cpkm")
    """
    if not units:
        return None
    if not other:
        return units
    for inverse in (f" {other}-1", f" / ({other})"):
        if units.endswith(inverse):
            return units[: -len(inverse)]
    return f"{units} {other}" if " " not in other else f"{units} ({other})"


def units_divide(units, other):
    """Divide units, like ``"m2"`` by ``"cpkm"`` to ``"m2 cpkm-1"``

    Parameters
    ----------
    units, other: str, None

    Return
    ------
    str, None
        None without `units`, and `units` without `other`. Single symbols get a ``-1``
        exponent, the other units a slash, like ``"m2 / (cycles per m)"``.

    Example
    -------
    .. ipython:: python

        @suppress
        from xoa.meta import units_divide
        units_divide("m2", "cpkm")
        units_divide("m2", "cycles per m")
    """
    if not units:
        return None
    if not other:
        return units
    if _is_atomic(other):
        return f"{units} {other}-1"
    return f"{units} / ({other})"


def get_derived_attrs(src, operation, units=None, keep=(), cell_methods=None):
    """Attributes of a variable derived from another one by an operation

    Parameters
    ----------
    src: xarray.DataArray, dict
        Source variable, or its attributes.
    operation: str
        Description of the operation, like ``"Power spectral density"``: the
        ``long_name`` is ``"<operation> of <long_name of src>"``, falling back to the
        name of `src`, and to `operation` alone.
    units: str, callable, bool, None
        Units of the result: a string, a function of the units of `src` (not called
        without them), True to keep them, or None for no units.
        See :func:`units_power`, :func:`units_multiply` and :func:`units_divide`.
    keep: list of str
        Other attributes of `src` to keep, like ``"standard_name"`` for a time mean.
        The other ones are dropped since they describe the source quantity.
    cell_methods: str, None
        CF cell method appended to that of `src`, like ``"time: mean"``.

    Return
    ------
    dict

    Example
    -------
    .. ipython:: python

        @suppress
        import xarray as xr
        from xoa.meta import get_derived_attrs, units_power
        temp = xr.DataArray(
            [1.0], name="temp",
            attrs={"long_name": "Temperature", "units": "degC", "standard_name": "sea_water_temperature"},
        )
        get_derived_attrs(temp, "Variance", units=lambda u: units_power(u, 2))
        get_derived_attrs(temp, "Mean", units=True, keep=["standard_name"], cell_methods="time: mean")
    """
    if isinstance(src, xr.DataArray):
        attrs, name = src.attrs, src.name
    else:
        attrs, name = src, None
    source = attrs.get("long_name") or name
    out = {key: attrs[key] for key in keep if key in attrs}
    out["long_name"] = f"{operation} of {source}" if source else operation
    src_units = attrs.get("units")
    if units is True:
        units = src_units
    elif callable(units):
        units = units(src_units) if src_units else None
    if units:
        out["units"] = units
    if cell_methods:
        out["cell_methods"] = f"{attrs.get('cell_methods', '')} {cell_methods}".strip()
    return out


def assign_derived_attrs(out, src, operation, names=None, **kwargs):
    """Set the attributes of variables derived from others by an operation

    Parameters
    ----------
    out: xarray.DataArray, xarray.Dataset
        Results. Their variables get the attributes derived from the variables of the
        same name in `src`, the other ones being left as is.
    src: xarray.DataArray, xarray.Dataset
        Sources.
    operation: str
    names: list of str, None
        Variables of a dataset that the operation transformed, which default to all
        those of `src`: the other ones, like those copied as is, keep their attributes.
    kwargs: dict
        Passed to :func:`get_derived_attrs`.

    Return
    ------
    xarray.DataArray, xarray.Dataset
        A copy of `out`, a data array taking the name of `src`. The attributes of the
        transformed variables are replaced, so that those of the source that `out` may
        have kept, like ``standard_name``, are dropped.

    Example
    -------
    ::

        spec = assign_derived_attrs(
            spec, ds, "Power spectral density", units=lambda u: units_divide(units_power(u, 2), "cpd")
        )
    """
    if isinstance(out, xr.DataArray):
        if not isinstance(src, xr.DataArray):
            raise TypeError("The source of a data array must be a data array")
        out = out.copy(deep=False)
        out.name = src.name
        out.attrs = get_derived_attrs(src, operation, **kwargs)
        return out
    out = out.copy()
    names = src.data_vars if names is None else names
    for name in out.data_vars:
        if name in src.data_vars and name in names:
            out[name].attrs = get_derived_attrs(src[name], operation, **kwargs)
    return out
