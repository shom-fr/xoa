.. _indepth.tide:

Tides
#####

Introduction
============

:mod:`xoa.tide` analyses and predicts the tide of sea level and currents, filters the tide
out of time series and computes tidal diagnostics. The numba and numpy kernels are in
:mod:`xoa.core.tide` and :mod:`xoa.core.signal`.

.. list-table::
    :header-rows: 1
    :widths: 40 60

    * - Function
      - Purpose
    * - :func:`xoa.tide.harmonic_analysis`, :func:`~xoa.tide.harmonic_analysis_uv`
      - Amplitudes and phases of sea level, and ellipses of currents
    * - :func:`xoa.tide.harmonic_predict`, :func:`~xoa.tide.harmonic_predict_uv`
      - Tide reconstructed from the coefficients
    * - :class:`xoa.tide.TidalPredictor`
      - Repeated predictions with the same coefficients, like maps at successive moments,
        or predictions from a tidal atlas like FES2022 (see :ref:`indepth.tide.fes`)
    * - :func:`xoa.tide.tidal_ellipses`, :func:`~xoa.tide.ellipse_outline`
      - Descriptors and outlines of current ellipses
    * - :func:`xoa.tide.high_waters`, :func:`~xoa.tide.skew_surge`, :func:`~xoa.tide.tidal_range`
      - High waters, skew surge and range of a series
    * - :func:`xoa.tide.tidal_filter`
      - Demerliac, Godin and mean filters

The tutorials :ref:`sphx_glr_tutorials_tides_plot_tide_station.py` and
:ref:`sphx_glr_tutorials_tides_plot_tide_map.py` show them at work, on a series and
on gridded fields.

.. _indepth.tide.constituents:

Constituents
============

The constituents are defined in a database: Doodson number, nodal satellites and,
for the shallow-water ones like M4, the constituents they are made of.
Their angular frequencies come from :func:`~xoa.tide.get_frequencies`.

.. ipython:: python

    import xoa.tide as xtide
    xtide.get_constituent_names()
    2 * 3.14159 / xtide.get_frequencies(["M2", "K1"]) / 3600  # periods in hours

The database is read from ``tide.cfg`` and checked with the specifications of ``tide.ini``,
using :mod:`xoa.cfgm`. A ``tide.cfg`` file located next to the xoa user config file
(see :func:`xoa.get_default_user_config_file`) completes or overrides the default sections,
and :class:`~xoa.tide.set_constituents` uses any other file (see :ref:`indepth.tide.custom`).
The default constituents, the file syntax and an example are in the :ref:`appendix.tide` appendix.

Two constituents can only be separated by an analysis if the record is longer than
their beat period (Rayleigh criterion). :func:`~xoa.tide.auto_constituents` selects
the constituents that a record resolves, :func:`~xoa.tide.beat_period` and
:func:`~xoa.tide.unresolved_pairs` check your own choice.

.. _indepth.tide.custom:

Adding or changing constituents
===============================

The database is a plain text file, so you can add constituents or change the default ones
without touching xoa. Write a file with one section per constituent, for instance
:file:`tide.cfg` in your working directory, with the long-period constituent MSm and the
shallow-water constituent 2MK6 that is made of twice M2 and once K2::

    [MSm]
    doodson = 063.655
    species = 0

    [2MK6]
    doodson = 675.555
    species = 6
    [[compound_of]]
    [[[M2]]]
    multiplier = 2
    [[[K2]]]
    multiplier = 1

and make it the current database with :class:`~xoa.tide.set_constituents`.
It completes the default constituents, or replaces them with ``replace=True``,
and completes the current ones, like those of a previous call, with ``update=True``.
Used as a context manager, it restores the previous database when it exits::

    import xoa.tide as xtide

    xtide.set_constituents("tide.cfg")  # until the next call
    xtide.get_constituent_names()

    with xtide.set_constituents("tide.cfg", replace=True):
        coef = xtide.harmonic_analysis(ssh, names=["MSm", "2MK6"])

    xtide.set_constituents("other.cfg", update=True)  # tide.cfg and other.cfg

The constituents are then available by name, like the default ones.
:func:`~xoa.tide.reset_constituents` goes back to the defaults,
:func:`~xoa.tide.get_constituents` and :func:`~xoa.tide.get_constituent_names` give
the current database and its names, and a dict can be given instead of a file.
For all your sessions, put a :file:`tide.cfg` file in the directory of the xoa user config
file, like :file:`~/.config/xoa/tide.cfg`, whose path is returned by
:func:`xoa.tide.data.get_user_cfg_file`: it completes the default constituents.

Atlases do not always name the constituents like xoa: ``la2`` or ``Lambda2`` for LAMBDA2,
or Doodson numbers like ``255555`` for M2.
:func:`~xoa.tide.get_constituent_name` finds the name of xoa from a name or an alias,
whatever its case, or from a Doodson number, and :func:`~xoa.tide.rename_constituents`
renames the constituent coordinate of a data array or a dataset, dropping the unknown
constituents::

    xtide.get_constituent_name("la2")  # 'LAMBDA2'
    xtide.get_constituent_name(255555)  # 'M2'
    coef = xtide.rename_constituents(ds, dim="constituent", errors="ignore")

The aliases are given by the ``aliases`` key of the constituents
(see :ref:`appendix.tide.user`).

The :ref:`appendix.tide` appendix lists the default constituents and their file, and
describes all the keys.
The Doodson number sets the frequency, which is the way to check what you wrote:
``2 * np.pi / xtide.get_frequencies(["MSm"]) / 86400`` is the period in days, about 31.81 here.
The satellites only give the nodal corrections: without them, the amplitude factor is 1 and the
phase correction is 0, which is right for a constituent without nodal modulation.
The default satellites are those of Foreman (1977), as in t_tide and utide,
without the latitude-dependent ones.
The nodal corrections of a compound constituent are those of its sources: the amplitude factor
is :math:`\prod f_i^{|m_i|}` and the phase correction :math:`\sum m_i u_i`,
where the multipliers :math:`m_i` may be negative, like for 2SM2 that is made of twice S2
minus M2.

Some points deserve attention:

- A section with the name of a default constituent replaces it entirely, and the keys that you
  do not write take their defaults, with no satellites for instance. Start from the section of the
  :ref:`default file <appendix.tide.default>` to change a single value.
- The files are validated with the :ref:`specifications <appendix.tide.specs>`, and an error
  names the faulty key. It is raised by :class:`~xoa.tide.set_constituents`, which then leaves
  the current database unchanged.
- The sources complete the default constituents, not the current ones: nested calls do not
  accumulate.
- The sources of a compound constituent must be constituents of the database.
- Close constituents are only separated by long records. Check your choice with
  :func:`~xoa.tide.beat_period` and :func:`~xoa.tide.unresolved_pairs`.
  :func:`~xoa.tide.auto_constituents` ignores the compound constituents.

.. _indepth.tide.harmonic:

Harmonic analysis
=================

The sea level is fitted with a mean and the sine and cosine of each frequency, by least
squares. The design matrix only depends on the time axis, so its pseudo-inverse is computed
once and applied to all the points with a single matrix product.
:class:`~xoa.tide.TidalHarmonic` keeps it for several analyses of the same time axis.

The time dimension may be anywhere, like in ``(time, y, x)``: it is kept in place.
It is found with :func:`xoa.coords.get_tdim` (``time``, ``valid_time``, etc.)
unless ``t_dim`` is given, and a dataset can be passed to find the sea surface height
or the velocities with :mod:`xoa.meta`.
The result is a :class:`xarray.Dataset` indexed by ``constituent``:

- ``h0``, ``amp`` and ``phase``, with the white-noise uncertainties ``amp_std``
  and ``phase_std``,
- ``t_ref``, the middle of the record that the phases refer to, in the attributes.

Missing values of a 1D series (observations) are ignored: only the valid time steps are fitted,
with an error if there are too few and a warning if more than 10% are dropped.
Gridded data are not checked: a point with a gap gives NaN coefficients.
Do not chunk along time when using dask arrays; chunks along the other dimensions are fine.
The analyses and the predictions stay lazy with dask arrays, so that huge datasets are processed
by blocks, the prediction of a long period never being fully in memory.

.. rubric:: Pitfalls

- **Phase convention**: phases are *local* by default, i.e. relative to ``t_ref``.
  Use ``greenwich=True`` to get the Greenwich phase lag that tidal atlases use.
  The convention is stored in the ``phase_convention`` attribute and used when predicting.
- **Nodal corrections** account for the 18.6 year modulation of the amplitudes and phases.
  They are on by default and matter for records of a year or more, and for predictions.
  They follow the time: they are computed every ``nodal_step`` seconds, one day by default,
  and linearly interpolated, both in the analysis of scalars and in the prediction.
  With ``nodal_step=None``, those of ``t_ref`` are used for the whole period, which is only
  valid over a few weeks.
- **Repeated predictions**: :func:`~xoa.tide.harmonic_predict` prepares the coefficients at
  each call. To predict several times with the same coefficients, like maps at successive
  instants in a graphical application, create a :class:`~xoa.tide.TidalPredictor` once and
  call its :meth:`~xoa.tide.TidalPredictor.predict` method: each call is then a matrix product.
- **Uncertainties** assume white residuals. They are too small when the residual is a
  surge: :meth:`~xoa.tide.TidalHarmonic.ensemble` accepts an ``inflate`` factor, 3 to 5 being typical.
- **Currents** are analysed as rotating ellipses: the semi-minor axis is negative for a
  clockwise rotation, the inclination is relative to east and angles are in radians.

.. _indepth.tide.fes:

Prediction from a tidal atlas: FES2022
======================================

A tidal atlas gives the amplitudes and the Greenwich phase lags of the constituents on a grid,
from which the tide is predicted anywhere at any time. The
`FES2022 <https://www.aviso.altimetry.fr/en/data/products/auxiliary-products/global-tide-fes.html>`_
atlas of the sea level is made of one file per constituent, like :file:`m2_fes2022.nc`
in its :file:`ocean_tide` directory, with the ``amplitude`` in centimeters and the ``phase``
in degrees, on a global grid of 1/30° whose longitudes go from 0 to 360°.

The coefficients of a region are read and gathered in the dataset that the predictions expect:
``amp`` in meters, ``phase`` in radians, ``h0`` and the ``constituent`` coordinate
with the names of xoa, found with :func:`~xoa.tide.get_constituent_name`::

    from pathlib import Path

    import numpy as np
    import xarray as xr

    import xoa.tide as xtide
    from xoa import geo as xgeo

    fesdir = Path("fes2022b/ocean_tide")
    region = dict(lon=slice(354.5, 356.0), lat=slice(47.5, 49.0))  # longitudes from 0 to 360

    amps, phases, names = [], [], []
    for path in sorted(fesdir.glob("*_fes2022.nc")):
        name = xtide.get_constituent_name(path.name.split("_")[0], errors="ignore")
        if name is None or name in names:  # unknown to xoa, or a link like la2 to lambda2
            continue
        with xr.open_dataset(path) as ds:
            sub = ds[["amplitude", "phase"]].sel(**region).load()
        amps.append(sub.amplitude * 0.01)  # cm to m
        phases.append(np.deg2rad(sub.phase))
        names.append(name)

    coef = xr.Dataset(
        {"amp": xr.concat(amps, "constituent"), "phase": xr.concat(phases, "constituent")},
        attrs={"phase_convention": "greenwich", "nodal": True},
    )
    coef = coef.assign_coords(constituent=names, lon=(coef.lon + 180) % 360 - 180)
    coef["h0"] = xr.zeros_like(coef.amp.isel(constituent=0))

The sea level at a point is predicted at the nearest point of the atlas that is not on land,
found with :func:`xoa.geo.get_geosel`, here every 10 minutes over a day, with its high waters::

    sel = xgeo.get_geosel(coef.amp.isel(constituent=0), nearest=(-4.55, 48.35), valid="auto")
    point = coef.isel(sel.isel)
    times = np.arange(
        np.datetime64("2026-12-11T00:00"), np.datetime64("2026-12-12T00:01"), np.timedelta64(10, "m")
    )
    h = xtide.TidalPredictor(point).predict(times)
    hw = xtide.high_waters(h, min_separation=9 * 6)  # 9 hours of 10 minutes
    h.time[hw]  # times of the high waters

The maps of the region at successive instants are predicted with a single
:class:`~xoa.tide.TidalPredictor`, each call being a matrix product::

    predictor = xtide.TidalPredictor(coef)
    hmap = predictor.predict(np.array(["2026-12-11T12:00"], dtype="M8[ns]"))  # (time, lat, lon)

.. rubric:: Pitfalls

- **Region**: read only the region you need, once, since the files are large and
  compressed. A region that crosses the Greenwich meridian needs two slices of longitudes.
- **Reference level**: the predicted sea level is the tide around the mean sea level,
  not above the chart datum. The :file:`ocean_tide` directory gives the tide relative to the
  sea floor, as seen by a tide gauge; add the :file:`load_tide` to get the geocentric tide
  of the altimetry.
- **Constituents**: all those of FES2022 are known to xoa, except the radiational S1,
  of a few millimeters, which is ignored. The predictions agree with those of pyfes without
  inference within 0.5 cm rms, and within about 1.5 cm rms with its default settings, which
  infer the minor constituents and add the equilibrium long-period tide.
- **Sa**: FES uses the argument ``h`` for Sa, while the Doodson number of xoa
  (``056.554``) also has ``-p1``. The difference is a constant phase of about 283°
  on a constituent of a few centimeters at most. To follow FES, change it with
  ``xtide.set_constituents({"Sa": {"doodson": "056.555", "species": 0}})``.

.. _indepth.tide.diags:

Diagnostics
===========

The diagnostics work on regularly sampled series, found
like in the analysis unless ``time_dim`` is given, at all points
in parallel. The high waters are the local maxima separated by at least ``min_separation`` samples.
The skew surge is the difference between the highest observed level around a predicted
high water and the predicted level, whatever the timing offset.

:func:`~xoa.tide.form_number` classifies the tide from the K1, O1, M2 and S2 amplitudes:
below 0.25 it is semi-diurnal, above 3 diurnal and mixed in between.

.. _indepth.tide.plot:

Plots
=====

The :mod:`xoa.tide.plot` module, imported apart because it needs matplotlib and cartopy,
draws the results of the analyses:

- :func:`~xoa.tide.plot.plot_cotidal`: amplitude in colors and phase in lines of a sea level constituent,
- :func:`~xoa.tide.plot.plot_tidal_ellipses` and :func:`~xoa.tide.plot.plot_tidal_constituents`:
  maps of current ellipses, coloured by rotation sense, phase, ellipticity or semi-major axis,
  at geographic scale and optionally over a background field,
- :func:`~xoa.tide.plot.plot_tidal_ellipse`: one annotated ellipse,
- :func:`~xoa.tide.plot.plot_tidal_spectrum`: amplitudes against frequencies.

On a map, the scale of the ellipses is automatic and set from the distance between the points:
use ``step`` to thin dense grids and ``scale`` to enlarge weak constituents.

.. _indepth.tide.filters:

Tidal filters
=============

Oceanographic time series often contain a tidal signal that must be removed.
:func:`~xoa.tide.tidal_filter` convolves a series with weights that are designed for
hourly data, with the following names:

- **demerliac**: Demerliac filter, 25 hours,
- **godin**: Godin filter, 70 hours,
- **mean**: simple 24 hour moving average.

.. ipython:: python

    import numpy as np, pandas as pd, xarray as xr
    time = pd.date_range("2020-01-01", periods=30 * 24, freq="h")
    hours = np.arange(len(time))
    sea_level = xr.DataArray(
        0.5 * hours / 24 + 0.3 * np.sin(2 * np.pi * hours / 12.42),
        coords={"time": time}, dims="time",
    )
    filtered = xtide.tidal_filter(sea_level, "demerliac", na_thres=0.2)

Notes:

- the data must have a time dimension, with a regular time step (``dt_tol``)
  that is an hour or less: weights are interpolated for finer steps,
- ``na_thres`` is the tolerance to missing values, see :func:`xoa.filter.convolve`,
- :func:`xoa.filter.tidal_filter` and :func:`xoa.filter.demerliac` are deprecated aliases.

See the tutorial :ref:`sphx_glr_tutorials_filtering_plot_filter_time.py`.
