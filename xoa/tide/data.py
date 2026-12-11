"""
Tidal constituents database: frequencies, equilibrium arguments and nodal corrections

References
----------
Doodson, A.T. (1921). The harmonic development of the tide-generating potential.
Schureman, P. (1958). Manual of Harmonic Analysis and Prediction of Tides.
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

import os

import numpy as np
from configobj import ConfigObj, Section
from validate import VdtValueError

from .. import cfgm, exceptions, misc
from .. import coords as xcoords
from ..core import tide as tide_core

_THISDIR = os.path.dirname(__file__)

#: Constituent database specification file
INI_FILE = os.path.join(_THISDIR, "tide.ini")

#: Default constituent database file
CFG_FILE = os.path.join(_THISDIR, "tide.cfg")

# %% Doodson argument speeds

# Angular speeds of the 6 Doodson arguments (rad/s), from Schureman (1958) Table 1
# Original rates in degrees per mean solar hour; converted here to rad/s.
DOODSON_SPEEDS = (
    np.deg2rad(
        np.array(
            [
                14.49205211,  # τ   mean lunar time
                0.54901653,  # s   mean Moon longitude      (period ≈ 27.32 d)
                0.04106864,  # h   mean Sun longitude        (period ≈ 365.25 d)
                0.00464184,  # p   Moon's perigee longitude  (period ≈ 8.85 yr)
                0.00220641,  # N'  = −N (positive nodal arg) (period ≈ 18.61 yr)
                0.00001961,  # p₁  Sun's perihelion          (period ≈ 20940 yr)
            ]
        )
    )
    / 3600.0
)

# %% constituent database


def is_satellites(value):
    """Validate a list of tidal satellite phasors

    It is a semicolon-separated string of whitespace-delimited 5-tuples
    ``r dN dp dp1 phi0_deg``.

    Return
    ------
    list of tuples
        Empty when the value is empty.
    """
    if value is None or not str(value).strip():
        return []
    sats = []
    for token in str(value).split(";"):
        vals = token.split()
        if not vals:
            continue
        try:
            if len(vals) != 5:
                raise ValueError
            sats.append(tuple(float(v) for v in vals))
        except ValueError:
            raise VdtValueError(value)
    return sats


def get_user_cfg_file():
    """Get the default user constituents file name"""
    from ..options import get_default_user_config_file

    return os.path.join(os.path.dirname(get_default_user_config_file()), "tide.cfg")


class ConstituentDB(dict):
    """The tidal constituents, as a dict indexed by names

    Each item is a dict with the ``doodson``, ``species``, ``phase``, ``satellites``,
    ``aliases`` and ``compound_of`` keys, as specified in the :ref:`appendix.tide` appendix.

    Parameters
    ----------
    sources:
        Files, :class:`dict` or :class:`~configobj.ConfigObj` instances,
        read in this order: the sections of the last ones complete or replace
        those of the first ones.
        They are validated with the specifications of the ``tide.ini`` file.
    """

    def __init__(self, *sources):
        super().__init__()
        cfgmanager = cfgm.ConfigManager(
            INI_FILE, interpolation=False, validator={"satellites": is_satellites}
        )
        for source in sources:
            if isinstance(source, ConstituentDB):
                self.update(source)
                continue
            if isinstance(source, dict) and not isinstance(source, ConfigObj):
                source = ConfigObj(source)
            elif not isinstance(source, ConfigObj):
                source = os.fspath(source)
            cfg = cfgmanager.load(source, validate="raise")
            for name, sec in cfg.items():
                if not isinstance(sec, Section):
                    continue
                compound_of = [
                    (k, v["multiplier"])
                    for k, v in sec.get("compound_of", {}).items()
                    if isinstance(v, Section)
                ]
                self[name] = {
                    "doodson": sec["doodson"],
                    "species": sec["species"],
                    "phase": sec["phase"],
                    "satellites": sec["satellites"],
                    # a string of a dict source is not split by configobj
                    "aliases": [
                        a.strip() for v in sec["aliases"] for a in str(v).split(",") if a.strip()
                    ],
                    "compound_of": compound_of or None,
                }

    @property
    def names(self):
        """The names of the constituents"""
        return list(self)


_CONSTITUENTS_CACHE = {"current": None}


def get_default_constituents():
    """Get the default constituents, completed by the user file when it exists

    This ignores the changes of :class:`set_constituents`.

    Return
    ------
    ConstituentDB
    """
    user_file = get_user_cfg_file()
    return ConstituentDB(CFG_FILE, *([user_file] if os.path.exists(user_file) else []))


def get_constituents():
    """Get the current constituents

    They are the default ones, completed by the :file:`tide.cfg` file of the user config
    directory, unless :class:`set_constituents` has changed them.
    They are read on the first call.

    Return
    ------
    ConstituentDB
    """
    if _CONSTITUENTS_CACHE["current"] is None:
        _CONSTITUENTS_CACHE["current"] = get_default_constituents()
    return _CONSTITUENTS_CACHE["current"]


def get_constituent_names():
    """Get the names of the current constituents

    Return
    ------
    list of str
    """
    return get_constituents().names


def _doodson_key_(value):
    """Digits of a Doodson number given as ``"255.555"``, ``"255555"``, ``255555``
    or ``255555.0``, or None when it is not a Doodson number"""
    if isinstance(value, (bool, np.bool_)):
        return None
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        value = int(value)
    if isinstance(value, (int, np.integer)):
        digits = f"{int(value):06d}"
    elif isinstance(value, str):
        head, dot, tail = value.strip().partition(".")
        if dot and len(tail) != 3:
            return None
        digits = (head + tail).zfill(6)
    else:
        return None
    if len(digits) != 6 or not digits.isdigit():
        return None
    return tuple(int(c) for c in digits)


@misc.ERRORS.format_function_docstring
def get_constituent_name(label, errors="raise"):
    """Get the name of a current constituent from a name, an alias or a Doodson number

    It helps to read the constituents of atlases that name them differently,
    like ``la2`` or ``Lambda2`` for ``LAMBDA2``, or with their Doodson numbers.

    Parameters
    ----------
    label: str, int
        Name or alias, whatever its case, like ``"m2"`` or ``"LA2"``,
        or Doodson number, like ``"255.555"``, ``"255555"`` or ``255555``.
        When several constituents have the same Doodson number, like ``EPS2`` and the
        compound ``MNS2``, the first one that is not a compound is taken.
    {errors}

    Return
    ------
    str, None
        Name of the constituent, or None when it is unknown and `errors` is not ``"raise"``

    Raises
    ------
    xoa.exceptions.XoaError
        When the constituent is unknown and `errors` is ``"raise"``

    Example
    -------
    .. code-block:: python

        >>> xtide.get_constituent_name("la2")
        'LAMBDA2'
        >>> xtide.get_constituent_name(255555)
        'M2'
    """
    errors = misc.ERRORS[errors]
    db = get_constituents()
    if isinstance(label, (bytes, np.bytes_)):
        label = label.decode()
    if isinstance(label, np.str_):
        label = str(label)
    if isinstance(label, str) and label in db:
        return label
    key = _doodson_key_(label)
    if key is not None:
        found = [n for n, c in db.items() if _doodson_key_(c["doodson"]) == key]
        found.sort(key=lambda n: db[n]["compound_of"] is not None)  # stable
        if found:
            return found[0]
    elif isinstance(label, str):
        upper = label.strip().upper()
        for name, const in db.items():
            if name.upper() == upper:
                return name
        for name, const in db.items():
            if upper in (alias.upper() for alias in const["aliases"]):
                return name
    msg = f"Unknown tidal constituent: {label!r}"
    if errors == "raise":
        raise exceptions.XoaError(msg)
    if errors == "warn":
        exceptions.xoa_warn(msg)
    return None


@misc.ERRORS.format_function_docstring
def rename_constituents(obj, dim="constituent", errors="warn"):
    """Rename the constituents of a data array or dataset to the names of xoa

    The labels of the `dim` coordinate, like ``la2`` or Doodson numbers like ``255555``,
    are converted with :func:`get_constituent_name`.

    Parameters
    ----------
    obj: xarray.DataArray, xarray.Dataset
    dim: str
        Constituent dimension, whose coordinate holds the labels
    {errors}
        The unknown constituents are dropped when the errors are not raised.

    Return
    ------
    xarray.DataArray, xarray.Dataset
        With the names of xoa as `dim` coordinate, and only the known constituents
    """
    names = [get_constituent_name(label, errors=errors) for label in obj[dim].values]
    keep = [i for i, name in enumerate(names) if name is not None]
    obj = obj.isel({dim: keep})
    obj = obj.drop_vars([c for c in obj.coords if dim in obj[c].dims])
    return obj.assign_coords({dim: [names[i] for i in keep]})


class set_constituents:
    """Set the current constituents, globally or within a context

    Parameters
    ----------
    sources:
        Files, :class:`dict` or :class:`~configobj.ConfigObj` instances,
        like those of :class:`ConstituentDB`, for instance ``"tide.cfg"``
        in the working directory.
    replace: bool
        Use the sources alone, instead of completing the default constituents
        and those of the user file.
    update: bool
        Complete the current constituents, like those of a previous call,
        instead of the default ones.

    Example
    -------
    .. code-block:: python

        xtide.set_constituents("tide.cfg")  # until the next call
        with xtide.set_constituents("tide.cfg", replace=True) as db:
            ...  # only the constituents of the file
        xtide.set_constituents("other.cfg", update=True)  # completes tide.cfg

    See also
    --------
    get_constituents
    reset_constituents
    """

    def __init__(self, *sources, replace=False, update=False):
        if replace and update:
            raise exceptions.XoaError("replace and update cannot be both true")
        # The new database is built first, so that an error leaves the current one unchanged
        if replace:
            base = []
        elif update:
            base = [get_constituents()]
        else:
            base = [get_default_constituents()]
        self.db = ConstituentDB(*base, *sources)
        self.old_db = _CONSTITUENTS_CACHE["current"]
        _CONSTITUENTS_CACHE["current"] = self.db

    def __enter__(self):
        return self.db

    def __exit__(self, exc_type, exc_value, traceback):
        _CONSTITUENTS_CACHE["current"] = self.old_db


def reset_constituents():
    """Go back to the default constituents, read again at the next use"""
    _CONSTITUENTS_CACHE["current"] = None


# %% time dimension


def get_time_dim(da, t_dim=None):
    """Get the time dimension name, searched with :func:`xoa.coords.get_tdim` when None"""
    if t_dim is not None:
        return t_dim
    return xcoords.get_tdim(da, errors="raise")


# %% frequencies


def get_frequencies(names):
    """Angular frequencies in rad/s for named constituents

    Parameters
    ----------
    names: list of str

    Return
    ------
    numpy.ndarray
        Array of size ``nf``
    """
    db = get_constituents()
    return np.array(
        [np.dot(tide_core.doodson_multipliers(db[n]["doodson"]), DOODSON_SPEEDS) for n in names]
    )


def auto_constituents(record_days, rayleigh_min=1.0):
    """Select the constituents resolvable from a record of given length

    Two constituents are resolved when their frequency separation exceeds
    ``rayleigh_min / record_days`` (cycles per day): this is the Rayleigh criterion.

    Parameters
    ----------
    record_days: float
    rayleigh_min: float
        Rayleigh criterion multiplier

    Return
    ------
    list of str
        Subset of the non-compound current constituents, sorted by frequency
    """
    db = get_constituents()
    names = [n for n, c in db.items() if c["compound_of"] is None]
    freqs = get_frequencies(names) * 86400.0 / (2 * np.pi)  # cycles per day
    order = np.argsort(freqs)
    names, freqs = [names[i] for i in order], freqs[order]
    selected = [names[0]]
    for i in range(1, len(names)):
        if freqs[i] - freqs[i - 1] >= rayleigh_min / record_days:
            selected.append(names[i])
    return selected


def beat_period(name1, name2):
    """Beat period of two constituents, in days

    This is the record length needed to separate them (Rayleigh criterion).
    """
    omega = get_frequencies([name1, name2])
    return float(2 * np.pi / abs(omega[0] - omega[1]) / 86400.0)


def unresolved_pairs(names, record_days, rayleigh_min=1.0):
    """Pairs of constituents that a record of given length cannot separate

    Parameters
    ----------
    names: list of str
    record_days: float
    rayleigh_min: float
        Rayleigh criterion multiplier

    Return
    ------
    list of (str, str)
    """
    return [
        (n1, n2)
        for i, n1 in enumerate(names)
        for n2 in names[i + 1 :]
        if beat_period(n1, n2) > record_days / rayleigh_min
    ]


# %% equilibrium argument and nodal corrections


def equilibrium_argument(names, t_ref):
    """Astronomical equilibrium argument V0 of named constituents at ``t_ref``

    It is the Greenwich phase of each tidal frequency at ``t_ref``, before any
    nodal or local phase adjustment.

    Parameters
    ----------
    names: list of str
    t_ref: float or numpy.ndarray
        Seconds since 1970-01-01 00:00:00 UTC

    Return
    ------
    numpy.ndarray
        Argument in radians, in [0, 2π), of shape ``(nf,) + numpy.shape(t_ref)``

    References
    ----------
    B. Simon (2007), Analyse Harmonique des Marées, table 5.3.
    """
    db = get_constituents()
    s, h, p, _, Np, p1 = tide_core.astronomical_args(t_ref)
    # τ = 15°·t_UTC_hours + h − s (mean lunar civil time angle)
    tau = (15.0 * (t_ref % 86400) / 3600 + h - s) % 360.0
    args = np.array([tau, s, h, p, Np, p1])
    return np.array(
        [
            np.deg2rad(
                np.dot(tide_core.doodson_multipliers(db[n]["doodson"]), args) + db[n]["phase"]
            )
            % (2 * np.pi)
            for n in names
        ]
    )


def nodal_corrections(t_ref, names):
    """Nodal amplitude factor ``f`` and phase correction ``u`` of named constituents

    The corrections of a compound constituent are those of its components:
    ``f = Π f_i^|m_i|`` and ``u = Σ m_i u_i``, where the multipliers ``m_i``
    may be negative, like for ``MSf = S2 - M2``.

    Parameters
    ----------
    t_ref: float or numpy.ndarray
        Reference time(s) in seconds since 1970-01-01, typically mid-record
    names: list of str

    Return
    ------
    f: numpy.ndarray
        Amplitude factors, close to 1, of shape ``(nf,) + numpy.shape(t_ref)``
    u: numpy.ndarray
        Phase corrections in radians, of the same shape
    """
    db = get_constituents()
    _, _, p, N, _, p1 = tide_core.astronomical_args(t_ref)
    N, p, p1 = np.deg2rad(N), np.deg2rad(p), np.deg2rad(p1)
    cache = {}

    def single(name):
        if name in cache:
            return cache[name]
        c = db[name]
        if c["compound_of"]:
            f, u = np.ones_like(N), np.zeros_like(N)
            for comp_name, mult in c["compound_of"]:
                fc, uc = single(comp_name)
                f = f * fc ** abs(mult)
                u = u + mult * uc
        else:
            z = np.ones_like(N, dtype=complex)
            for r, dN, dp, dp1, phi0 in c["satellites"]:
                z = z + r * np.exp(1j * (dN * N + dp * p + dp1 * p1 + np.deg2rad(phi0)))
            f, u = np.abs(z), np.angle(z)
        cache[name] = f, u
        return f, u

    shape = (len(names),) + np.shape(N)
    f, u = np.ones(shape), np.zeros(shape)
    for i, name in enumerate(names):
        f[i], u[i] = single(name)
    return f, u


def nodal_modulation(names, t_sec, t_ref, nodal_step):
    """Nodal corrections relative to those of ``t_ref``, of shape ``(nf, nt)``

    Return ``(f_ref, u_ref, fr, du)`` where ``fr = f(t) / f(t_ref)`` and ``du = u(t) - u(t_ref)``.
    They are computed every ``nodal_step`` seconds and linearly interpolated in time,
    since they vary over 18.6 years. ``fr`` and ``du`` are None when ``nodal_step`` is None.
    """
    f_ref, u_ref = nodal_corrections(t_ref, names)
    if nodal_step is None:
        return f_ref, u_ref, None, None
    t0, t1 = float(np.min(t_sec)), float(np.max(t_sec))
    nstep = max(int(np.ceil((t1 - t0) / nodal_step)), 1)
    t_nodal = np.linspace(t0, t0 + nstep * nodal_step, nstep + 1)
    f, u = nodal_corrections(t_nodal, names)
    du = np.angle(np.exp(1j * (u - u_ref[:, None])))  # small, no wrapping
    fr = np.array([np.interp(t_sec, t_nodal, fi / fref) for fi, fref in zip(f, f_ref)])
    du = np.array([np.interp(t_sec, t_nodal, dui) for dui in du])
    return f_ref, u_ref, fr, du
