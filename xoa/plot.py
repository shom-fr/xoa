"""
Plotting utilities

Filters are adapted from https://matplotlib.org/stable/gallery/misc/demo_agg_filter.html?highlight=agg%20filter
and http://vacumm.github.io/vacumm/library/misc.core_plot.html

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

import matplotlib.artist as martist
import matplotlib.collections as mcollections
import matplotlib.colors as mcolors
import matplotlib.patheffects as mpatheffects
import matplotlib.pyplot as plt
import matplotlib.text as mtext
import numpy as np
import xarray as xr

from . import coords as xcoords
from . import dyn, exceptions
from . import geo as xgeo
from . import meta as xmeta
from . import misc as xmisc
from . import spectral as xspectral
from .core import grid as cgrid
from .core import plot as cplot
from .core import stats as cstats
from .core.plot import (  # noqa
    add_compass,
    add_fancy_map_frame,
    add_land,
    add_layer,
    add_scalebar,
    create_base_map,
    create_map,
    decorate_map,
    get_layer,
    get_layer_projection,
    import_cartopy,
    setup_map_axes,
)
from .core.poly import as_polygons
from .options import resolve_option as _opt

_AX_SETUP_KEYS = cplot.AX_SETUP_KEYS

# %% Special functions


def plot_flow(
    u,
    v,
    duration=None,
    step=None,
    particles=None,
    axes=None,
    alpha=None,
    linewidth=None,
    color=None,
    autolim=None,
    **kwargs,
):
    """Plot currents as a windy-like plot with random little lagrangian tracks

    Parameters
    ----------
    u: xarray.DataArray
        Gridded zonal velocity
    v: xarray.DataArray
        Gridded meridional velocity
    duration: int, numpy.timedelta64
        Total integration time in seconds
    step: int, numpy.timedelta64
        Integration step in seconds
    particles: None, int, xarray.Dataset, tuple
        Either a number of particles or a dataset of initial positions
        with longitude and latitude coordinates.
        It defaults to the ``plot.flow_particles`` option.
    axes: matplotlib.axes.Axes
        The axes instance
    alpha: None, float, tuple
        Alpha transparency. If a tuple, apply a linear alpha ramp to the track
        from its start to its end. It defaults to the ``plot.flow_alpha`` option.
    linewidth: None, float, tuple
        Linewidth of the track. If a tuple, apply a linear linewidth ramp to the track
        from its start to its end. It defaults to the ``plot.flow_linewidth`` option.
    color: None
        Single color for the track, which defaults to the ``plot.flow_color`` option.
    autolim: None, bool
        Whether to auto-update the data limits.
        A value of None sets autolim to True if "axes" is not provided,
        else to None. See :meth:`matplotlib.axes.Axes.add_collection`.

    Return
    ------
    dict
        With the following keys:
        `axes`, `linecollection`, `step`, `duration`.
        `linecollection` refers to the :class:`matplotlib.collections.LineCollection` instance.
        The duration and step are also stored in the output.

    Example
    ------
    .. ipython:: python
        :okwarning:

        @suppress
        import numpy as np, xarray as xr
        @suppress
        from xoa.plot import plot_flow
        # Setup data
        x = np.linspace(0, 2*np.pi, 20)
        y = np.linspace(0, 2*np.pi, 20)
        X, Y = np.meshgrid(x,y)
        U = np.sin(X) * np.cos(Y)
        V = -np.cos(X) * np.sin(Y)

        # As a dataset
        ds = xr.Dataset(
            {"u": (('lat', 'lon'), U), "v": (('lat', 'lon'), V)},
            coords={"lat": ("lat", y), "lon": ("lon", x)})

        # Plot
        @savefig api.plot.plot_flow.png
        plot_flow(ds["u"], ds["v"])

    See also
    --------
    xoa.dyn.flow2d
    matplotlib.axes.Axes.add_collection
    """
    # Infer parameters
    if duration is None or step is None:
        # Default duration based on a fraction of the area crossing time
        if duration is None:
            xmin, xmax, ymin, ymax = xgeo.get_extent(u)
            dist = xgeo.haversine(xmin, ymin, xmax, ymax)
            speed = np.sqrt(np.nanmean(np.abs(u.values)) ** 2 + np.nanmean(np.abs(v.values)) ** 2)
            duration = dist / speed / 30
        elif isinstance(duration, np.timedelta64):
            duration /= np.timedelta64(1, "s")

        # Step
        if step is None:
            step = duration / 10
    if isinstance(duration, np.timedelta64):
        duration /= np.timedelta64(1, "s")
    if isinstance(step, np.timedelta64):
        step /= np.timedelta64(1, "s")

    # Compute the flow
    particles = _opt(particles, "plot.flow_particles")
    alpha = _opt(alpha, "plot.flow_alpha")
    linewidth = _opt(linewidth, "plot.flow_linewidth")
    color = _opt(color, "plot.flow_color")
    flow = dyn.flow2d(u, v, particles, duration, step)
    tx = flow.lon.values
    ty = flow.lat.values

    # Get the distance from start for each track
    ramp = not np.isscalar(alpha) or not np.isscalar(linewidth)
    if ramp:
        dists = xgeo.haversine(tx[:-1], ty[:-1], tx[1:], ty[1:])
        cdists = np.cumsum(dists, axis=0)
        cdists /= np.nanmax(cdists)
        cdists[np.isnan(cdists)] = 0

    # Plot specs
    color = mcolors.to_rgb(color)
    segments = []
    linewidths = []
    colors = []
    for j in range(tx.shape[0] - 1):
        for i in range(tx.shape[1]):
            segments.append(((tx[j, i], ty[j, i]), (tx[j + 1, i], ty[j + 1, i])))
            if not np.isscalar(alpha):
                colors.append(color + (alpha[0] + cdists[j, i] * (alpha[-1] - alpha[0]),))
            else:
                colors.append(color + (alpha,))
            if not np.isscalar(linewidth):
                linewidths.append(
                    linewidth[0] + cdists[j, i] * (linewidth[-1] - linewidth[0]),
                )
            else:
                linewidths.append(linewidth)

    # Plot
    kwargs.setdefault("colors", colors)
    kwargs.setdefault("linewidths", linewidths)
    lc = mcollections.LineCollection(segments, **kwargs)
    axes = kwargs.get("ax", axes)
    newaxes = axes is None
    if newaxes:
        axes = plt.gca()
    if autolim is None:
        autolim = newaxes
    axes.add_collection(lc, autolim=autolim)

    return {"axes": axes, "step": step, "duration": duration, "linecollection": lc}


def plot_ts(
    temp,
    sal,
    dens=True,
    ref_dens=0,
    pres=None,
    potential=None,
    absolute=None,
    axes=None,
    scatter_kwargs=None,
    contour_kwargs=None,
    clabel=True,
    clabel_kwargs=None,
    colorbar=None,
    colorbar_kwargs=None,
    **kwargs,
):
    """Plot a TS diagram

    A TS diagram is a scatter plot with salinity (practical or absolute) as X axis
    and potential temperature as Y axis.
    The density is generally added as background contours.

    Parameters
    ----------
    temp: xarray.DataArray
        Temperature. If not potential, it will be converted into potential
        if `potential=None` or `potential=False`.
        Note that if temp is not potential and **contains a z or depth coordinate**, it is
        converted to z with :func:`xoa.coords.get_z` to compute pres with `gsw.p_from_z` if necessary
    sal: xarray.DataArray
        Salinity (practical or absolute). If not absolute, it will be converted into absolute salinity
        if the potential temperature needs to be computed.
    dens: bool
        Add contours of density.
        The density is by default computed with function :func:`gsw.density.sigma0` (ref_dens=0).
    ref_dens: integer, 0
        choice of reference for density calculation (between 0 and 4)
        ref_dens=0 will consider func:`gsw.density.sigma0`, etc..
    pres: xarray.DataArray, None
        Pressure to compute potential temperature and absolute salinity.
    potential: bool, None
        Is the temperature potential? If None, infer from attributes.
    absolute: bool, None
        Is the salinity absolute? If None, infer from attributes.
    clabel: bool
        Add labels to density contours
    clabel_kwargs: dict, None
        Parameters that are passed to :func:`~matplotlib.pyplot.clabel`.
    colorbar: bool, None
        Should we add the colorbar? If None, check if scatter plot color is a data array.
    colorbar_kwargs: dict, None
        Parameters that are passed to :func:`add_colorbar`.
        The colorbar is shrunk and labelled from the scatter color array by default.
    contour_kwargs: dict, None
        Parameters that are passed to :func:`~matplotlib.pyplot.contour`.
    axes: None
        Matplotlib axes instance
    kwargs: dict
        Extra parameters are filtered by :func:`xoa.misc.dict_filter`
        and passed to the plot functions.

    See also
    --------
    :mod:`gsw.density`
    :mod:`gsw.conversions`

    Return
    ------
    dict
        With the following keys, depending on what is plotted:
        `axes`, `scatter`, `colorbar`, `contour`, `clabel`.


    Example
    -------
    .. ipython:: python

        @suppress
        import numpy as np, xarray as xr, xoa, xoa.coords, cmocean
        @suppress
        from xoa.plot import plot_ts

        # Load the Mercator data
        file_name = xoa.get_data_sample("MODELS/CMEMS-IBI/ibi-argo-7900573.nc")
        ds = xr.open_dataset(file_name)
        temp = ds.thetao
        sal = ds.so
        depth = ds.depth.broadcast_like(temp)

        # Plot
        @savefig api.plot.plot_ts.png
        plot_ts(temp, sal, potential=True, scatter_c=depth, contour_linewidths=0.2, clabel_fontsize=8, cmap="cmo.deep_r")

    """

    # Potential temperature
    metaspecs = xmeta.get_meta_specs(temp)
    # potential = POTENTIAL[potential]
    if potential is None:
        potential = metaspecs.match_data_var(temp, "ptemp")

    if not potential:
        import gsw

        if pres is None:
            lat = xcoords.get_lat(temp)
            z = xcoords.get_z(temp)
            lat, z = xr.broadcast(lat, z)
            pres = gsw.p_from_z(z, lat)

        if absolute is None:
            absolute = metaspecs.match_data_var(sal, "asal")
        if not absolute:
            lon = xcoords.get_lon(temp)
            lat = xcoords.get_lat(temp)
            sal_abs = gsw.SA_from_SP(sal, pres, lon, lat)
        else:
            sal_abs = sal.copy()

        attrs = temp.attrs
        temp = gsw.pt0_from_t(sal_abs, temp, pres)
        temp.attrs.update(attrs)
        metaspecs.format_data_var(temp, meta_name="ptemp", copy=False, replace_attrs=True)

    # Init plot
    axes = kwargs.get("ax", axes)
    if axes is None:
        axes = plt.gca()
    out = {"axes": axes}

    # Scatter plot
    scatter_kwargs = xmisc.dict_filter(
        kwargs, "scatter_", defaults={"s": 10}, **(scatter_kwargs or {})
    )
    out["scatter"] = axes.scatter(sal.values, temp.values, **scatter_kwargs)

    # Colorbar
    if colorbar is None:
        colorbar = isinstance(scatter_kwargs.get("c"), xr.DataArray)
    if colorbar:
        colorbar_kwargs = xmisc.dict_filter(
            kwargs, "colorbar_", defaults={}, **(colorbar_kwargs or {})
        )
        c = scatter_kwargs["c"]
        out["colorbar"] = add_colorbar(
            out["scatter"], axes, da=c if isinstance(c, xr.DataArray) else None, **colorbar_kwargs
        )

    # Labels
    axes.set_xlabel(get_label(sal, units=False))
    axes.set_ylabel(get_label(temp))

    # Density contours
    if dens is not False:
        import gsw

        (smin, tmin), (smax, tmax) = axes.viewLim.get_points()
        tt = np.linspace(tmin, tmax, 100)
        ss = np.linspace(smin, smax, 100)
        ss, tt = np.meshgrid(ss, tt)

        # absolute salinity and conservative temperature calculation
        lon_m = xcoords.get_lon(temp).mean()
        lat_m = xcoords.get_lat(temp).mean()
        if absolute is None:
            absolute = metaspecs.match_data_var(sal, "asal")
        if not absolute:
            ss_absolute = gsw.SA_from_SP(ss, 0, lon_m.values, lat_m.values)
        else:
            ss_absolute = ss.copy()
        tt_conservative = gsw.CT_from_pt(ss_absolute, tt)

        # Density as sigma{0-1-2-3-4} depending on ref_dens value
        if ref_dens == 0:
            func = gsw.sigma0
        elif ref_dens == 1:
            func = gsw.sigma1
        elif ref_dens == 2:
            func = gsw.sigma2
        elif ref_dens == 3:
            func = gsw.sigma3
        elif ref_dens == 4:
            func = gsw.sigma4

        dd = func(ss_absolute, tt_conservative)

        # Contours
        contour_kwargs = xmisc.dict_filter(
            kwargs, "contour_", defaults={"colors": ".3"}, **(contour_kwargs or {})
        )
        out["contour"] = axes.contour(ss, tt, dd, **contour_kwargs)

        # Contour labels
        clabel_kwargs = xmisc.dict_filter(kwargs, "clabel_", defaults={}, **(clabel_kwargs or {}))
        out["clabel"] = axes.clabel(out["contour"], **clabel_kwargs)

    return out


minimap_plot_coords = xmisc.Choices(
    {
        "auto": "infer from coords: lines for 1D series, outline for 2D grids, else points",
        "box": "rectangle of coords extent",
        "filledbox": "filled rectangle of coords extent",
        "points": "scatter plot",
        "lines": "as lines",
        "center": "a single point at the center",
        "Filled": "filled polygon",
        False: "do not plot",
    },
    parameter="plot_coords",
    description="Type of plot for coordinates",
    aliases={"auto": [True, None]},
)


_MINIMAP_LOCS = ("upper right", "upper left", "lower right", "lower left")


def _get_inset_position_(parent, loc, size, pad=0.01):
    """Get the ``[x, y, size]`` position in figure coordinates of a square inset of a parent axes

    The size is relative to the width of the axes and the pad is relative to the smallest side.
    """
    if loc not in _MINIMAP_LOCS:
        raise exceptions.XoaError(
            f"Invalid loc: {loc!r}. Choose one of: " + ", ".join(_MINIMAP_LOCS)
        )
    parent.apply_aspect()
    box = parent.get_position()
    fw, fh = parent.figure.get_size_inches()
    width = size * box.width * fw  # In inches
    pad = pad * min(box.width * fw, box.height * fh)
    x = box.x0 + pad / fw if "left" in loc else box.x1 - (width + pad) / fw
    y = box.y0 + pad / fh if "lower" in loc else box.y1 - (width + pad) / fh
    return [x, y, width / fw, width / fh]


@minimap_plot_coords.format_function_docstring
def plot_minimap(
    obj,
    ax=None,
    parent=None,
    loc=None,
    size=None,
    fig=None,
    extent=None,
    min_extent=None,
    gridlines=None,
    ocean_color=None,
    land_color=None,
    land_scale="110m",
    plot_coords="auto",
    coords_markersize=None,
    coords_linewidth=None,
    coords_color=None,
    coords_facecolor=None,
    **kwargs,
):
    """Plot a small map to show the geographic situation of coordinates

    The default values of the parameters that are ``None`` come from the
    ``plot.minimap_<name>`` options.

    Parameters
    ----------
    obj: xarray.DataArray, xarray.Dataset, tuple
        Object that contains lon and lat coordinates.
        The object must contain unique and identifiable geographic coordinates
        that can be retrieved with :func:`xoa.coords.get_lon` and :func:`xoa.coords.get_lat`.
        In case of a tuple, it should a couple of `(lon, lat)` :class:`xarray.DataArray`.
    ax: None, list, cartopy.mpl.geoaxes.GeoAxes
        A matplotlib axes instance or a list that defines the bounding box of the axes to be
        created ``[xmin, ymin, width, height]`` or ``[xmin, ymin, size]`` in figure coordinates.
        It defaults to the upper right corner of the figure, or to an inset of `parent`.
    parent: None, matplotlib.axes.Axes
        Axes in which the minimap is inset, which avoids to enlarge the figure
        and to hide its content: it is placed at `loc` when `ax` is not given.
    loc: None, str
        Corner of `parent`: ``"upper right"``, ``"upper left"``, ``"lower right"``
        or ``"lower left"``.
    size: None, float
        Width of the inset relative to the one of `parent`.
    fig: figure
        Figure instance
    extent: None, str, float
        Either ``"global"`` for a global minimap, or the margin added to the coordinates
        bounding box expressed relative to the coordinates extent: a value of 1.0 means
        a margin equal to the extent.
    min_extent: None, float, (float, float)
        Minimal extent in degrees. See :func:`xoa.geo.get_extent`
    gridlines: None, bool
        Add gridlines.
    ocean_color: None, color
        A matplotlib color for oceans.
        If `None`, it defaults to ``cartopy.feature.COLORS["ocean"]``.
    land_color: None, color
        A matplotlib color for lands.
        If `None`, it defaults to ``cartopy.feature.COLORS["land"]``.
    {plot_coords}
    coords_markersize: None, float
        Size of markers in ``"points"`` mode.
    coords_linewidth: None, float
        Line width in ``"lines"``, `"box"`` and ``"filledbox"`` modes.
    coords_color: None, color
        Matplotlib color.
    coords_facecolor: None, color
        Matplotlib face color in ``"filled"`` and ``"filledbox"`` modes.
        If a float, it is interpreted as an alpha transparency that is applied to `coord_color`
        to get the face color.
    **kwargs:
        Parameters matching ``land_<param>`` are passed to the function that plots
        lands.
        Parameters matching ``coords_<param>`` are passed to the function that plots
        coordinates.
        Parameters matching ``gridlines_<param>`` are passed to
        :meth:`cartopy.mpl.geoaxes.GeoAxes.gridlines`.

    Return
    ------
    cartopy.mpl.geoaxes.GeoAxes
        An instance of cartopy geographic axes

    Example
    -------
    .. ipython:: python
        :okwarning:

        @suppress
        import xarray as xr, numpy as np, matplotlib.pyplot as plt
        @suppress
        from xoa.plot import plot_minimap
        ds = xr.Dataset(coords={{"lon": ("station", [-7, -5, -5]), "lat": ("station", [44, 44, 46])}})
        plt.plot([0, 2], [0, 2])
        @savefig api.plot.plot_minimap.global.png
        plot_minimap(ds, extent="global")
        plt.figure()
        plt.plot([0, 2], [0, 2])
        @savefig api.plot.plot_minimap.regional.png
        plot_minimap(ds, extent=1.2, color="tab:green", gridlines=False, land_color="k")

    See also
    --------
    plot_double_minimap
    xoa.coords.get_lon
    xoa.coords.get_lat
    xoa.geo.get_extent
    """
    # Create map
    ccrs, cfeature = import_cartopy()
    pcar = ccrs.PlateCarree()
    loc = _opt(loc, "plot.minimap_loc")
    size = _opt(size, "plot.minimap_size")
    extent = _opt(extent, "plot.minimap_extent")
    min_extent = _opt(min_extent, "plot.minimap_min_extent")
    gridlines = _opt(gridlines, "plot.minimap_gridlines")
    coords_markersize = _opt(coords_markersize, "plot.minimap_coords_markersize")
    coords_linewidth = _opt(coords_linewidth, "plot.minimap_coords_linewidth")
    coords_color = _opt(coords_color, "plot.minimap_coords_color")
    coords_facecolor = _opt(coords_facecolor, "plot.minimap_coords_facecolor")
    if isinstance(obj, tuple):
        lon, lat = obj
    else:
        lon = xcoords.get_lon(obj)
        lat = xcoords.get_lat(obj)
    anchor = None
    if ax is None:
        if parent is None:
            ax = [0.9, 0.9, 0.09]
        else:
            ax = _get_inset_position_(parent, loc, size)
            fig = parent.figure if fig is None else fig
            anchor = {"upper": "N", "lower": "S"}[loc.split()[0]] + {"left": "W", "right": "E"}[
                loc.split()[1]
            ]
    if fig is None:
        fig = plt.gcf()
    if isinstance(ax, (list, tuple)):
        if ocean_color is None:
            ocean_color = cfeature.COLORS["water"]
        proj = ccrs.NearsidePerspective(
            central_longitude=float(lon.mean()),
            central_latitude=float(lat.mean()),  # satellite_height=50000
        )
        if len(ax) == 3:
            ax = ax + ax[-1:]
        ax = fig.add_axes(ax, projection=proj, facecolor=ocean_color)
        ax.spines["geo"].set_linewidth(0.2)
        if anchor:
            ax.set_anchor(anchor)
    if gridlines:
        kwgl = xmisc.dict_filter(kwargs, "gridlines_")
        ax.gridlines(**kwgl)
    if land_scale is None:
        land_scale = "50m" if extent == "global" else "110m"
    if extent == "global":
        ax.set_global()
    else:
        extent = np.array(xgeo.get_extent(obj, square=True, margin=extent, min_extent=min_extent))
        ax.set_extent(extent, pcar)

    # Add land
    kwland = xmisc.dict_filter(kwargs, "land_")
    if land_color is None:
        land_color = cfeature.COLORS["land"]
    kwland["facecolor"] = land_color
    ax.add_feature(cfeature.LAND.with_scale(land_scale), **kwland)

    # Add coordinates
    plot_coords = minimap_plot_coords[plot_coords]
    if plot_coords is not False:
        kwcoords = xmisc.dict_filter(kwargs, "coords_")
        kwcoords.update(transform=pcar)
        if plot_coords in ("box", "filledbox"):
            bbox = xgeo.get_extent((lon, lat))
            lon = [bbox[0], bbox[1], bbox[1], bbox[0], bbox[0]]
            lat = [bbox[2], bbox[2], bbox[3], bbox[3], bbox[2]]
            plot_coords = "lines" if plot_coords == "box" else "filled"
        elif plot_coords == "center":
            lon = [lon.mean()]
            lat = [lat.mean()]
            plot_coords = "points"
        if plot_coords is None:
            plot_coords = "auto"
        if plot_coords == "auto":
            if lon.dims == lat.dims and lon.ndim == 1 and lon.size > 0:
                plot_coords = "lines"
            elif lon.dims == lat.dims and lon.ndim == 2:  # Outline of the grid
                lon, lat = (
                    np.concatenate([a[0], a[1:, -1], a[-1, -2::-1], a[-2:0:-1, 0], a[:1, 0]])
                    for a in (lon.values, lat.values)
                )
                plot_coords = "lines"
            else:
                lon, lat = xr.broadcast(lon, lat)
                plot_coords = "points"
        if plot_coords == "lines":
            kwcoords.update(linewidth=coords_linewidth, color=coords_color)
            ax.plot(lon, lat, **kwcoords)
        elif plot_coords == "filled":
            if isinstance(coords_facecolor, float) and coords_facecolor <= 1:
                fc_alpha = coords_facecolor
                coords_facecolor = mcolors.to_rgba(coords_color)
                fc_alpha *= coords_facecolor[-1]
                coords_facecolor = coords_facecolor[:3] + (fc_alpha,)
            kwcoords.update(
                linewidth=coords_linewidth, color=coords_color, facecolor=coords_facecolor
            )
            ax.fill(lon, lat, **kwcoords)
        else:
            kwcoords.update(s=coords_markersize, c=coords_color)
            ax.scatter(lon, lat, **kwcoords)

    return ax


def plot_double_minimap(obj, regional_ax="below", **kwargs):
    """Plot a global minimap and a regional minimap

    It consists in two calls to :func:`plot_minimap` with the first one with a "global" extent.
    By default, the coordinates are plotted as single point on the global minimap, and the
    regional minimap is placed below the global one.

    Parameters
    ----------
    regional_ax: axes, list, str
        If a string, it should be one of ``"below"``, ``"above"``, ``"left"`` or ``"right"``
        and it is interpreted as a relative position of the regional minimap with respect
        to the global one.
    **kwargs:
        Parameters matching ``global_<param>`` are passed to the global minimap while
        parameters matching ``regional_<param>`` are passed to the regional minimap.
        All other parameters are passed to both minimaps, like ``parent``, ``loc`` and ``size``
        that place the global one as an inset of an axes.

    Returns
    -------
    cartopy.mpl.geoaxes.GeoAxes, cartopy.mpl.geoaxes.GeoAxes
        A tuple of `(global_ax, regional_ax)`

    Example
    -------
    .. ipython:: python

        @suppress
        import xarray as xr, numpy as np, matplotlib.pyplot as plt
        @suppress
        from xoa.plot import plot_double_minimap
        ds = xr.Dataset(coords={"lon": ("station", [-7, -5, -5]), "lat": ("station", [44, 44, 46])})
        plt.plot([0, 2], [0, 2])
        @savefig api.plot.plot_double_minimap.png
        plot_double_minimap(ds)

    See also
    --------
    plot_minimap
    """

    # Filter keywords
    kwglobal = xmisc.dict_filter(kwargs, "global_")
    kwregional = xmisc.dict_filter(kwargs, "regional_")

    # Global minimap
    kw = kwargs.copy()
    kwglobal.update(extent="global")
    kwglobal.setdefault("plot_coords", "center")
    kw.update(kwglobal)
    global_ax = plot_minimap(obj, **kw)

    # Regional minimap
    if isinstance(regional_ax, str):
        bb = global_ax.bbox.transformed(global_ax.figure.transFigure.inverted())
        if regional_ax == "right":
            regional_ax = [bb.xmin + bb.width * 1.1, bb.ymin, bb.width, bb.height]
        elif regional_ax == "above":
            regional_ax = [bb.xmin, bb.ymax + bb.height * 0.1, bb.width, bb.height]
        elif regional_ax == "left":
            regional_ax = [bb.xmin - bb.width * 1.1, bb.ymin, bb.width, bb.height]
        else:
            regional_ax = [bb.xmin, bb.ymin - bb.height * 1.1, bb.width, bb.height]
    kw = kwargs.copy()
    kwregional.update(ax=regional_ax)
    kw.update(kwregional)
    regional_ax = plot_minimap(obj, **kw)

    return global_ax, regional_ax


# %% Labels and maps


_PRETTY_UNITS = {
    "degc": "°C",
    "degree_c": "°C",
    "degrees_c": "°C",
    "degree_celsius": "°C",
    "degrees_celsius": "°C",
    "celsius": "°C",
    "degrees_east": "°E",
    "degree_east": "°E",
    "degrees_north": "°N",
    "degree_north": "°N",
    "1e-3": "psu",
    "psu": "psu",
}
_SUPERSCRIPTS = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def _get_pretty_units_(units):
    """Get units that are nicer to read: ``°C`` for Celsius and ``m s⁻¹`` for ``m s-1``"""
    units = str(units).strip()
    pretty = _PRETTY_UNITS.get(units.lower())
    if pretty:
        return pretty
    return re.sub(
        r"(?<=[A-Za-z])(-?\d+)(?=\s|$)", lambda m: m.group(1).translate(_SUPERSCRIPTS), units
    )


def get_label(da, units=True, pretty=True):
    """Get a label like ``"Long name [units]"`` for a data array

    Missing attributes are completed from the current meta specs with
    :meth:`xoa.meta.MetaSpecs.fill_attrs`.

    Parameters
    ----------
    da: xarray.DataArray
    units: bool
        Add the units between brackets.
    pretty: bool
        Write the units in a nicer way, like ``°C`` instead of ``degrees_celsius``
        and ``m s⁻¹`` instead of ``m s-1``, and skip the unit ``1`` of dimensionless numbers.

    Return
    ------
    str

    Example
    -------
    .. ipython:: python

        @suppress
        import xarray as xr
        @suppress
        from xoa.plot import get_label
        da = xr.DataArray([1.], dims="x", name="temp")
        get_label(da)
        get_label(da, units=False)
    """
    attrs = xmeta.get_meta_specs(da).fill_attrs(da).attrs
    label = attrs.get("long_name") or attrs.get("standard_name") or da.name or ""
    label = str(label)
    if label:
        label = label[0].upper() + label[1:]
    unit = attrs.get("units")
    if unit is not None and pretty:
        unit = "" if str(unit).strip() == "1" else _get_pretty_units_(unit)
    if units and unit:
        label = f"{label} [{unit}]" if label else f"[{unit}]"
    return label


def _get_cbar_kwargs_(da=None, cbar_kwargs=None):
    """Get the colorbar parameters with the shrink factor and the label as defaults"""
    kwargs = dict(cbar_kwargs or {})
    kwargs.setdefault("shrink", _opt(None, "plot.colorbar_shrink"))
    if da is not None:
        kwargs.setdefault("label", get_label(da))
    return kwargs


def add_colorbar(mappable, ax=None, da=None, **kwargs):
    """Add a colorbar that is shrunk and labelled by default

    Parameters
    ----------
    mappable: matplotlib.cm.ScalarMappable
        The plotted artist, as returned by the plotting functions of this module
    ax: None, matplotlib.axes.Axes, list(matplotlib.axes.Axes)
        Axes that are shrunk to make room for the colorbar, which is shared if there are
        several. It defaults to the axes of the artist.
    da: None, xarray.DataArray
        Array that is used to label the colorbar with :func:`get_label`
    kwargs:
        Extra parameters are passed to :func:`xoa.core.plot.add_colorbar`.
        They override the label and the default shrink factor.

    Return
    ------
    matplotlib.colorbar.Colorbar

    Example
    -------
    .. code-block:: python

        fig, axes = plt.subplots(1, 2, subplot_kw={"projection": ccrs.Mercator()})
        for ax in axes:
            mappable = plot_field(da, ax=ax, add_colorbar=False)
        add_colorbar(mappable, axes, da=da)  # one shared colorbar
    """
    return cplot.add_colorbar(mappable, ax, **_get_cbar_kwargs_(da, kwargs))


# For the functions that have a parameter with the same name
_add_colorbar_ = add_colorbar


def get_map_axes(ax, extent, transform, map_kw, projection=None):
    """Create a map when there is no axes, or decorate the axes

    Parameters
    ----------
    ax: None, cartopy.mpl.geoaxes.GeoAxes
        Existing map axes, or None to create a new map with :func:`create_map`
    extent: list
        Geographic extent as ``[xmin, xmax, ymin, ymax]``
    transform: cartopy.crs.CRS
        Coordinate system of the extent, used to decorate existing axes
    map_kw: None, dict
        Parameters of :func:`create_map`, or of :func:`decorate_map` for existing axes
    projection: None, str, cartopy.crs.Projection
        Default projection of a new map, which can be overridden in `map_kw`

    Return
    ------
    cartopy.mpl.geoaxes.GeoAxes

    See also
    --------
    create_map
    decorate_map
    """
    kw = dict(map_kw or {})
    if ax is None:
        if projection is not None:
            kw.setdefault("projection", projection)
        return create_map(extent, **kw)[1]
    decorate_map(ax, extent, transform, **{k: v for k, v in kw.items() if k in _AX_SETUP_KEYS})
    return ax


def _add_decorations_(ax, scalebar, compass):
    """Add a scale bar and a compass, from True or dicts of parameters"""
    for func, spec in ((add_scalebar, scalebar), (add_compass, compass)):
        if spec:
            func(ax, **(spec if isinstance(spec, dict) else {}))


def _get_auto_cmap_kwargs_(field, kwargs):
    """Choose the colormap from the sign of the data and the ``plot`` options of xoa

    A diverging colormap with symmetric limits is used when the data have both signs,
    else a sequential colormap for positive or negative data.
    """
    import cmocean  # noqa: F401 to register the cmo colormaps

    from .options import get_option

    values = np.asarray(field.values, dtype=float)
    if not np.isfinite(values).any():
        return {"cmap": get_option("plot.cmappos")}
    vmin, vmax = np.nanmin(values), np.nanmax(values)
    if vmin < 0 < vmax:
        vabs = max(-vmin, vmax)
        out = {"cmap": get_option("plot.cmapdiv")}
        if "levels" not in kwargs or np.isscalar(kwargs["levels"]):
            out.update(vmin=-vabs, vmax=vabs)
        return out
    return {"cmap": get_option("plot.cmapneg" if vmax <= 0 and vmin < 0 else "plot.cmappos")}


def plot_field(
    field,
    ax=None,
    method=None,
    transform=None,
    title=None,
    margin=0.0,
    map_kw=None,
    overlay_contours=None,
    ds=None,
    scalebar=None,
    compass=None,
    **kwargs,
):
    """Plot a field on a map

    Longitudes and latitudes are found with :func:`xoa.coords.get_lon` and
    :func:`xoa.coords.get_lat`, and the extent of the map is computed with
    :func:`xoa.geo.get_extent`.
    The colorbar is labelled with :func:`get_label`.

    Parameters
    ----------
    field: xarray.DataArray
        Field with longitude and latitude coordinates, and no other dimension
        than the horizontal ones.
    ax: None, cartopy.mpl.geoaxes.GeoAxes
        Axes to plot on. A map is created if not provided.
    method: None, {"pcolormesh", "contourf", "contour"}
        Plot method of :class:`xarray.DataArray.plot`,
        which defaults to the ``plot.field_method`` option
    transform: None, cartopy.crs.CRS
        Coordinate system of the field, which defaults to ``PlateCarree``
    title: None, str
    margin: float
        Margin added to the extent. See :func:`xoa.geo.get_extent`.
    map_kw: None, dict
        Parameters that decorate the map, as accepted by :func:`decorate_map`.
        When ``ax`` is not provided, ``figsize`` and ``projection`` are also
        accepted, as in :func:`create_map`.
    overlay_contours: None, True, list(dict)
        Line contours drawn over the field. ``True`` is a shorthand for a single
        contour of the field. Each item is a dict of parameters passed to
        :meth:`matplotlib.axes.Axes.contour`, with an extra ``field`` key, which is
        either a data array on any grid, a generic meta name like ``"bathy"``
        or ``"mask"`` that is searched in ``ds`` with :mod:`xoa.meta`,
        or the plotted field by default. Colors default to black.
    ds: None, xarray.Dataset
        Dataset where the meta names of overlay fields are searched
    scalebar, compass: None, bool, dict
        Add a scale bar or a compass with :func:`add_scalebar` or :func:`add_compass`.
        A dict gives their parameters, like ``loc``, ``style`` or ``effect``.
    kwargs:
        Extra parameters are passed to the plot method, like ``cmap``, ``vmin``,
        ``vmax`` or ``add_colorbar``. The colorbar is shrunk by default, which
        can be changed with ``cbar_kwargs``.
        With ``cmap="auto"``, the colormap is chosen from the sign of the data among the
        ``plot.cmapdiv``, ``plot.cmappos`` and ``plot.cmapneg`` :doc:`options </configure>`,
        and the limits of the diverging colormap are made symmetric.

    Return
    ------
    matplotlib.cm.ScalarMappable
        The artist returned by the plot method

    Example
    -------
    .. code-block:: python

        plot_field(ds.temp.isel(time=0), cmap="Spectral_r",
                   overlay_contours=[dict(field="bathy", levels=[100, 1000])], ds=ds)

    See also
    --------
    plot_grid
    plot_section
    """
    ccrs, _ = import_cartopy()
    if transform is None:
        transform = ccrs.PlateCarree()
    lon = xcoords.get_lon(field)
    lat = xcoords.get_lat(field)
    extent = xgeo.get_extent(field, margin=margin)
    ax = get_map_axes(ax, extent, transform, map_kw)

    if isinstance(kwargs.get("cmap"), str) and kwargs["cmap"] == "auto":
        auto = _get_auto_cmap_kwargs_(field, kwargs)
        kwargs.pop("cmap")
        for key, value in auto.items():
            kwargs.setdefault(key, value)
    if kwargs.get("add_colorbar", True):
        kwargs["cbar_kwargs"] = _get_cbar_kwargs_(field, kwargs.get("cbar_kwargs"))
    mappable = getattr(field.plot, _opt(method, "plot.field_method"))(
        x=lon.name, y=lat.name, ax=ax, transform=transform, add_labels=False, **kwargs
    )

    if overlay_contours is True:
        overlay_contours = [{}]
    for spec in overlay_contours or ():
        spec = dict(spec)
        ofield = spec.pop("field", field)
        if isinstance(ofield, str):
            if ds is None:
                raise exceptions.XoaError(
                    f"Cannot search the overlay field '{ofield}' without the ds parameter"
                )
            name = ofield
            ofield = xmeta.get_variant(ds, name)
            if ofield is None:
                raise exceptions.XoaError(f"Overlay field '{name}' not found in the dataset")
        spec.setdefault("colors", "k")
        olon = xcoords.get_lon(ofield)
        olat = xcoords.get_lat(ofield)
        ax.contour(ofield[olon.name], ofield[olat.name], ofield, transform=transform, **spec)

    if title:
        ax.set_title(title)
    _add_decorations_(ax, scalebar, compass)
    return mappable


def plot_fields(
    fields,
    ncols=None,
    projection=None,
    figsize=None,
    titles=None,
    colorbar="each",
    cbar_kwargs=None,
    map_kw=None,
    panel_labels=None,
    **kwargs,
):
    """Plot several fields on maps of a single figure

    Each field is drawn with :func:`plot_field` on its own map.

    Parameters
    ----------
    fields: dict, list
        Fields to plot. A dict maps the titles to the fields.
        An item of a list is either a field or a ``(field, kwargs)`` tuple,
        where `kwargs` override the common ones for this field only.
    ncols: None, int
        Number of columns, which defaults to the number of fields up to three.
    projection: None, str, cartopy.crs.Projection
        Projection of the maps, see :func:`xoa.core.plot.get_projection`.
        The default is the one of the background layer of `map_kw`,
        given by :func:`xoa.core.plot.get_layer_projection`, else Mercator.
    figsize: None, tuple
        Size of the figure, which defaults to a size that depends on the grid of axes.
    titles: None, list(str)
        Titles, which default to the keys of `fields`, if it is a dict.
    colorbar: {"each", "shared", None}
        One colorbar per map, or a single one shared by all the maps,
        that is labelled and scaled like the first one, or no colorbar.
    cbar_kwargs: None, dict
        Parameters of the colorbars, see :func:`add_colorbar`
    map_kw: None, dict
        Parameters that decorate the maps, see :func:`plot_field`
    panel_labels: None, bool, str, dict
        Add labels like "a)" to the maps, see :class:`PanelLabeler`.
        A string is the `style` and a dict gives the other parameters.
    kwargs:
        Extra parameters that are passed to :func:`plot_field`, like ``cmap``, ``levels``,
        ``scalebar`` or ``compass``

    Return
    ------
    matplotlib.figure.Figure
    list(cartopy.mpl.geoaxes.GeoAxes)
        Axes of the fields

    Example
    -------
    .. code-block:: python

        fig, axes = plot_fields(
            {"Reanalysis": speed, "Geostrophy": speed_g}, cmap="cmo.tempo", colorbar="shared"
        )
        plot_vectors(u, v, ax=axes[0])

    See also
    --------
    plot_field
    """
    if colorbar not in ("each", "shared", None):
        raise exceptions.XoaError("colorbar must be 'each', 'shared' or None")
    if isinstance(fields, dict):
        titles = list(fields) if titles is None else titles
        fields = list(fields.values())
    fields = [f if isinstance(f, tuple) else (f, {}) for f in fields]
    nfields = len(fields)
    ncols = min(nfields, 3) if ncols is None else min(ncols, nfields)
    nrows = -(-nfields // ncols)
    if figsize is None:
        figsize = (5.5 * ncols, 4.8 * nrows)
    if projection is None:
        projection = cplot.get_layer_projection((map_kw or {}).get("layer"))
    projection = cplot.get_projection(projection)
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=figsize,
        subplot_kw={"projection": projection},
        constrained_layout=True,
        squeeze=False,
    )
    axes = list(axes.ravel())
    for ax in axes[nfields:]:
        fig.delaxes(ax)
    axes = axes[:nfields]

    kwargs.setdefault("map_kw", map_kw)
    kwargs["add_colorbar"] = colorbar == "each"
    if colorbar == "each":
        kwargs["cbar_kwargs"] = cbar_kwargs
    mappables = []
    for i, (ax, (field, fkwargs)) in enumerate(zip(axes, fields)):
        title = None if titles is None else titles[i]
        mappables.append(plot_field(field, ax=ax, title=title, **{**kwargs, **fkwargs}))
    if colorbar == "shared":
        add_colorbar(mappables[0], axes, da=fields[0][0], **(cbar_kwargs or {}))
    if panel_labels:
        if isinstance(panel_labels, str):
            panel_labels = {"style": panel_labels}
        add_panel_labels(axes, **(panel_labels if isinstance(panel_labels, dict) else {}))
    return fig, axes


class PanelLabeler:
    """Label the panels of figures with letters or numbers, like "a)"

    The counter goes on from one call to the next, so that the panels of
    several figures or of several groups of axes can share a single sequence.

    Parameters
    ----------
    style: None, str
        Format of the labels, where ``{a}`` is a lower case letter,
        ``{A}`` an upper case letter and ``{n}`` a number starting from 1.
        It defaults to the ``plot.panel_style`` option.
    start: int
        Index of the first label, starting from 0.
    loc: None, {"upper left", "upper right", "lower left", "lower right"}
        Corner of the axes where the labels are put,
        which defaults to the ``plot.panel_loc`` option.
    pad: None, float
        Distance to the corner in axes fraction,
        which defaults to the ``plot.panel_pad`` option.
    text_kw:
        Extra parameters passed to :meth:`matplotlib.axes.Axes.text`, like ``fontsize``.
        By default, the labels are bold and have a white halo.

    Example
    -------
    .. code-block:: python

        labeler = PanelLabeler("({A})")
        labeler(axes[:2])
        labeler(axes[2:])  # Goes on with "(C)"
    """

    def __init__(self, style=None, start=0, loc=None, pad=None, **text_kw):
        style = _opt(style, "plot.panel_style")
        loc = _opt(loc, "plot.panel_loc")
        pad = _opt(pad, "plot.panel_pad")
        vloc, hloc = loc.split() if isinstance(loc, str) and len(loc.split()) == 2 else (None,) * 2
        if vloc not in ("upper", "lower") or hloc not in ("left", "right"):
            raise exceptions.XoaError(f"Invalid label location: {loc!r}")
        self.style = style
        self.index = start
        self.xy = (pad if hloc == "left" else 1 - pad, 1 - pad if vloc == "upper" else pad)
        self.text_kw = {
            "fontweight": "bold",
            "ha": hloc,
            "va": "top" if vloc == "upper" else "bottom",
            "path_effects": [mpatheffects.withStroke(linewidth=3, foreground="w")],
            **text_kw,
        }

    def get_label(self, index):
        """Get the label of a given index, starting from 0"""
        letters = ""
        i = index
        while True:
            i, r = divmod(i, 26)
            letters = chr(97 + r) + letters
            if i == 0:
                break
            i -= 1
        return self.style.format(a=letters, A=letters.upper(), n=index + 1)

    def __call__(self, axes):
        """Label one axes or a sequence of axes and return the texts"""
        if not isinstance(axes, (list, tuple, np.ndarray)):
            axes = [axes]
        texts = []
        for ax in np.ravel(axes):
            texts.append(
                ax.text(
                    *self.xy, self.get_label(self.index), transform=ax.transAxes, **self.text_kw
                )
            )
            self.index += 1
        return texts


def add_panel_labels(axes, **kwargs):
    """Label axes with letters or numbers, like "a)"

    Parameters
    ----------
    axes: matplotlib.axes.Axes, list
        One axes or a sequence of axes, labelled in this order.
    kwargs:
        Parameters of :class:`PanelLabeler`

    Return
    ------
    list(matplotlib.text.Text)
    """
    return PanelLabeler(**kwargs)(axes)


def plot_grid(
    obj,
    ax=None,
    kind="mesh",
    stride="auto",
    min_spacing=None,
    edges=None,
    centers=None,
    strips=None,
    n_cells=1,
    transform=None,
    projection=None,
    map_kw=None,
    edge_kw=None,
    center_kw=None,
    scalebar=None,
    compass=None,
    **kwargs,
):
    """Plot a horizontal grid

    A grid is made of cells whose centers are the points where the data are defined.
    Cell edges are computed from the centers with :func:`xoa.core.grid.centers2edges`,
    and both can be drawn, optionally over a field. Large grids are under-sampled to stay
    readable.

    Parameters
    ----------
    obj: xarray.DataArray, xarray.Dataset
        Object with longitude and latitude coordinates, that may be 1D or 2D.
        With the ``"mesh"`` and ``"resolution"`` kinds, the coordinates must be unambiguous,
        which means a single location on a staggered grid: pass a data array in
        case of doubt. With the ``"bathy"`` kind, the grid is the one of the bathymetry.
    ax: None, cartopy.mpl.geoaxes.GeoAxes
        Axes to plot on. A map is created if not provided.
    kind: {"mesh", "bathy", "resolution"}
        What to draw:

        - ``"mesh"``: only the edges and centers
        - ``"bathy"``: the bathymetry that is searched in ``obj`` with
          the ``"bathy"`` meta name and masked with the ``"mask"`` one if any.
          It falls back to the mesh with a warning if there is no bathymetry.
        - ``"resolution"``: the resolution computed with :func:`xoa.grid.get_resolution`
          as the geometric mean of the resolutions along x and y, in km.

    stride: str, int, tuple(int)
        Under-sampling of the edges and centers, either one value for both directions
        or a ``(y, x)`` tuple. With ``"auto"``, the stride is adapted to the size of the axes
        and to the number of cells, so that there are at least ``min_spacing`` pixels
        between consecutive cells, measured on the map. When the grid is under-sampled, the drawn centers
        are the ones of the coarse cells delimited by the drawn edges.
    min_spacing: None, float
        Minimal spacing in pixels between cells in the ``"auto"`` stride mode,
        which defaults to the ``plot.mesh_min_spacing`` option.
    edges: None, bool
        Draw the edges of the cells. It defaults to True for the ``"mesh"`` kind, and
        to False with the others. The first and last edges are always drawn.
    centers: None, bool
        Draw the centers of the cells. It defaults to True for the ``"mesh"`` kind, and
        to False with the others.
    strips: None, str, list(str)
        Draw the extent of the strips along these edges.
        See :func:`xoa.grid.get_edge_extents`.
    n_cells: int
        Number of cells of the strips
    transform: None, cartopy.crs.CRS
        Coordinate system, which defaults to ``PlateCarree``
    projection: None, str, cartopy.crs.Projection
        Projection of the map when it is created, see :func:`xoa.core.plot.get_projection`.
        It has priority over the one of `map_kw`. The default is orthographic, centered on
        the grid, which limits the deformation of the cells.
    map_kw: None, dict
        Parameters that decorate the map. See :func:`plot_field`.
    edge_kw: None, dict
        Parameters passed to :class:`matplotlib.collections.LineCollection`
        to draw the edges, like ``colors`` or ``linewidths``.
    center_kw: None, dict
        Parameters passed to :meth:`matplotlib.axes.Axes.plot` to draw the centers,
        like ``color`` or ``markersize``.
    scalebar, compass: None, bool, dict
        Add a scale bar or a compass, see :func:`plot_field`.
    kwargs:
        With the ``"bathy"`` and ``"resolution"`` kinds, extra parameters are passed
        to :func:`plot_field`.

    Return
    ------
    cartopy.mpl.geoaxes.GeoAxes

    Example
    -------
    .. code-block:: python

        plot_grid(ds.temp)  # edges and centers, under-sampled if needed
        plot_grid(ds.temp, stride=(2, 4), centers=False)
        plot_grid(ds, kind="bathy", edges=True, strips="north")

    See also
    --------
    plot_field
    xoa.grid.get_resolution
    xoa.grid.get_edge_extents
    xoa.core.grid.centers2edges
    """
    from . import grid as xgrid

    ccrs, _ = import_cartopy()
    if transform is None:
        transform = ccrs.PlateCarree()
    if kind not in ("mesh", "bathy", "resolution"):
        raise exceptions.XoaError(f"Invalid kind '{kind}'. Choose among: mesh, bathy, resolution")

    # Background field, whose coordinates define the grid for the bathymetry
    field = None
    if kind == "bathy":
        field = xmeta.get_variant(obj, "bathy") if isinstance(obj, xr.Dataset) else None
        if field is None:
            exceptions.xoa_warn("No bathymetry found: plotting the mesh instead")
            kind = "mesh"
        else:
            mask = xmeta.get_variant(obj, "mask")
            if mask is not None and set(mask.dims) == set(field.dims):
                field = field.where(mask != 0)
            import cmocean  # noqa: F401 to register the cmo colormaps

            kwargs.setdefault("cmap", "cmo.deep")
            obj = field
    if edges is None:
        edges = kind == "mesh"
    if centers is None:
        centers = kind == "mesh"

    # Axes
    lon, lat = xgrid.get_lonlat_2d(obj)
    extent = xgeo.get_extent((lon.values, lat.values), margin=0.05)
    if ax is None and "figsize" not in (map_kw or {}):
        # Figure adapted to the aspect ratio of the map, to avoid white margins
        aspect = (extent[3] - extent[2]) / (
            (extent[1] - extent[0]) * np.cos(np.radians(np.mean(extent[2:])))
        )
        width = 7.0 if field is None else 8.0  # Room for the colorbar
        map_kw = {**(map_kw or {}), "figsize": (width, np.clip(7.0 * aspect, 3.0, 8.0))}
    map_kw = dict(map_kw or {})
    map_kw["projection"] = projection or map_kw.get("projection", "ortho")
    ax = get_map_axes(ax, extent, transform, map_kw)

    # Background field
    if kind == "resolution":
        field = xr.DataArray(
            cgrid.compute_center_resolution(lon.values, lat.values) * 1e-3,
            dims=lon.dims,
            coords={lon.name: lon, lat.name: lat},
            attrs={"long_name": "Grid resolution", "units": "km"},
        )
    if field is not None:
        plot_field(field, ax=ax, transform=transform, **kwargs)

    # Edges and centers
    if edges or centers:
        cplot.plot_mesh(
            ax,
            lon.values,
            lat.values,
            stride=stride,
            min_spacing=min_spacing,
            edges=edges,
            centers=centers,
            transform=transform,
            edge_kw=edge_kw,
            center_kw=center_kw,
        )

    # Strips
    if strips:
        for xmin, xmax, ymin, ymax in xgrid.get_edge_extents(obj, strips, n_cells).values():
            ax.plot(
                [xmin, xmax, xmax, xmin, xmin],
                [ymin, ymin, ymax, ymax, ymin],
                color="tab:orange",
                linewidth=1.5,
                transform=transform,
            )
    _add_decorations_(ax, scalebar, compass)
    return ax


# %% Sections and series


def plot_section(
    da,
    x=None,
    ax=None,
    method=None,
    title=None,
    add_colorbar=True,
    cbar_kwargs=None,
    **kwargs,
):
    """Plot a vertical section

    The vertical coordinate, either z or depth, is found with :func:`xoa.coords.get_vertical` and may vary with the
    horizontal dimension, like with terrain-following coordinates.
    The vertical axis is inverted when depths are positive down,
    according to :func:`xoa.coords.get_positive_attr`.

    Parameters
    ----------
    da: xarray.DataArray
        Array with a vertical and a horizontal dimension only
    x: None, str, xarray.DataArray
        Horizontal axis as one of:

        - ``None``: longitude or latitude, according to the largest extent
        - ``"lon"``, ``"lat"``: the coordinate found with :mod:`xoa.coords`
        - ``"distance"``: the distance in km along the section
        - a data array that is broadcastable to the horizontal dimension

    ax: None, matplotlib.axes.Axes
    method: None, {"pcolormesh", "contourf", "contour"}
        Plot method of :class:`matplotlib.axes.Axes`,
        which defaults to the ``plot.section_method`` option
    title: None, str
    add_colorbar: bool
    cbar_kwargs: None, dict
        Parameters passed to :meth:`matplotlib.figure.Figure.colorbar`.
        The colorbar is shrunk by default (``shrink=0.7``).
    kwargs:
        Extra parameters are passed to the plot method.

    Return
    ------
    matplotlib.cm.ScalarMappable

    Example
    -------
    .. code-block:: python

        plot_section(ds.temp.isel(time=0, eta_rho=10), cmap="Spectral_r")
    """
    zdim = xcoords.get_zdim(da, errors="raise")
    hdims = [dim for dim in da.dims if dim != zdim]
    if len(hdims) != 1:
        raise exceptions.XoaError(
            f"A section needs a single horizontal dimension, but got: {hdims}"
        )
    hdim = hdims[0]

    # Depth
    depth = xcoords.get_vertical(da, errors="ignore")
    if depth is None:
        depth = xcoords.get_depth(da, errors="ignore")
    if depth is None:
        depth = (
            da[zdim] if zdim in da.coords else xr.DataArray(np.arange(da.sizes[zdim]), dims=zdim)
        )
    positive = depth.attrs.get("positive") or xcoords.get_positive_attr(da, zdim=zdim)

    # Horizontal axis
    lon = xcoords.get_lon(da, errors="ignore")
    lat = xcoords.get_lat(da, errors="ignore")
    if isinstance(x, xr.DataArray):
        xaxis = x
    else:
        if x is None:
            if lon is not None and lat is not None:
                xlon = float(lon.max() - lon.min()) * np.cos(np.radians(float(lat.mean())))
                x = "lon" if xlon >= float(lat.max() - lat.min()) else "lat"
            else:
                x = "lon" if lon is not None else "lat"
        if x == "distance":
            if lon is None or lat is None:
                raise exceptions.XoaError("Longitude and latitude are needed to compute distances")
            lonv, latv = xr.broadcast(lon, lat)
            lonv = lonv.transpose(hdim, ...).values.reshape(da.sizes[hdim], -1)[:, 0]
            latv = latv.transpose(hdim, ...).values.reshape(da.sizes[hdim], -1)[:, 0]
            dist = np.concatenate(
                [[0], np.cumsum(xgeo.haversine(lonv[:-1], latv[:-1], lonv[1:], latv[1:]))]
            )
            xaxis = xr.DataArray(
                dist * 1e-3, dims=hdim, attrs={"long_name": "Distance", "units": "km"}
            )
        elif x in ("lon", "lat"):
            xaxis = lon if x == "lon" else lat
            if xaxis is None:
                raise exceptions.XoaError(f"No {x} coordinate found")
        else:
            raise exceptions.XoaError("x must be None, 'lon', 'lat', 'distance' or a data array")
    xaxis, depth = xr.broadcast(xaxis, depth)
    xaxis = xaxis.transpose(zdim, hdim)
    depth = depth.transpose(zdim, hdim)
    data = da.transpose(zdim, hdim)

    # Plot
    if ax is None:
        ax = plt.gca()
    mappable = cplot.plot_depth_section(
        ax,
        xaxis.values,
        depth.values,
        data.values,
        method=_opt(method, "plot.section_method"),
        invert_yaxis=positive == "down",
        **kwargs,
    )
    ax.set_xlabel(get_label(xaxis))
    ax.set_ylabel(get_label(depth))
    if add_colorbar:
        _add_colorbar_(mappable, ax, da=da, **(cbar_kwargs or {}))
    if title:
        ax.set_title(title)
    return mappable


def plot_stick(u, v=None, ax=None, scale=None, color=None, key=True, key_pos=None, **kwargs):
    """Plot a current time series as sticks

    Each vector is drawn as a stick anchored at ``y=0``, oriented along the current
    and scaled by its speed. This shows the direction and intensity of
    the currents, like tidal ones, along a single axis.

    Parameters
    ----------
    u: xarray.DataArray, xarray.Dataset
        Eastward component with a single dimension. If it is a dataset,
        the ``"u"`` and ``"v"`` generic meta names are searched in it with :mod:`xoa.meta`.
    v: xarray.DataArray, None
        Northward component, with the same dimension
    ax: None, matplotlib.axes.Axes
    scale: None, float
        Scale passed to :meth:`matplotlib.axes.Axes.quiver`: the smaller, the longer
        the sticks.
    color: None, color
        Color of the sticks, which defaults to the ``plot.stick_color`` option
    key: bool, str
        Add a reference stick that is labelled with its speed, as in :func:`plot_vectors`
    key_pos: None, tuple(float)
        Position of the reference stick in axes coordinates,
        which defaults to the ``plot.key_pos`` option
    kwargs:
        Extra parameters are passed to :meth:`matplotlib.axes.Axes.quiver`

    Return
    ------
    matplotlib.quiver.Quiver

    Example
    -------
    .. code-block:: python

        plot_stick(ds.u, ds.v, scale=2.0)
        plot_stick(ds)  # u and v are searched

    See also
    --------
    plot_flow
    """
    if v is None:
        ds = u
        u = xmeta.get_variant(ds, "u")
        v = xmeta.get_variant(ds, "v")
        if u is None or v is None:
            raise exceptions.XoaError("Cannot find the u and v components in the dataset")
    if u.ndim != 1 or v.ndim != 1:
        raise exceptions.XoaError("u and v must have a single dimension")
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 3))

    dim = u.dims[0]
    time = xcoords.get_time(u, errors="ignore")
    if time is not None and time.dims == (dim,):
        x = time.values
        xlabel = time.name
    elif dim in u.coords:
        x = u.coords[dim].values
        xlabel = dim
    else:
        x = np.arange(u.sizes[dim])
        xlabel = None

    quiver = cplot.plot_sticks(ax, x, u.values, v.values, scale=scale, color=color, **kwargs)
    if xlabel:
        ax.set_xlabel(xlabel)
    if key:
        _add_key_(ax, quiver, np.hypot(u.values, v.values), key, u, key_pos)
    return quiver


def _add_key_(ax, quiver, speed, key, da, key_pos):
    """Add a quiver key whose value and units come from the speeds and the data"""
    units = key if isinstance(key, str) else da.attrs.get("units", "")
    value = cplot.get_quiverkey_value(speed)
    return cplot.add_quiverkey(ax, quiver, value, units, pos=key_pos)


def plot_vectors(
    u,
    v,
    ax=None,
    stride="auto",
    min_spacing=None,
    color="k",
    key=True,
    key_pos=None,
    transform=None,
    margin=0.0,
    map_kw=None,
    title=None,
    ustd=None,
    vstd=None,
    uvcorr=None,
    nsigma=2.45,
    ellipse_kwargs=None,
    **kwargs,
):
    """Plot currents on a map as arrows, under-sampled to stay readable

    Longitudes and latitudes are found with :func:`xoa.coords.get_lon` and
    :func:`xoa.coords.get_lat`. The arrows are drawn in geographic directions
    whatever the projection and the orientation of the grid.

    Parameters
    ----------
    u, v: xarray.DataArray
        Zonal and meridional velocities on the same grid, with no other dimension
        than the horizontal ones.
    ax: None, cartopy.mpl.geoaxes.GeoAxes
        Axes to plot on, that may already hold a field. A map is created if not provided.
    stride: str, int, tuple(int)
        Under-sampling of the arrows, either one value for both directions
        or a ``(y, x)`` tuple. With ``"auto"``, the stride is adapted to the size of the axes
        so that there are at least `min_spacing` pixels between consecutive arrows.
    min_spacing: None, float
        Minimal spacing in pixels between arrows in the ``"auto"`` stride mode,
        which defaults to the ``plot.vectors_min_spacing`` option.
    color: color, "speed"
        Color of the arrows, or ``"speed"`` to color them with the speed, in which case
        a colorbar is added unless ``add_colorbar=False`` is passed.
    key: bool, str, None
        Add a reference arrow that is labelled with its speed, whose round value is given by
        :func:`xoa.core.plot.get_quiverkey_value`. A string is used as the
        label units, which default to the ones of `u`.
    key_pos: None, tuple(float)
        Position of the reference arrow in axes coordinates,
        which defaults to the ``plot.key_pos`` option
    transform: None, cartopy.crs.CRS
        Coordinate system of the field, which defaults to ``PlateCarree``
    margin: float
        Margin added to the extent of a new map. See :func:`xoa.geo.get_extent`.
    map_kw: None, dict
        Parameters that decorate the map. See :func:`plot_field`.
    title: None, str
    ustd: None, xarray.DataArray
        Standard deviation of `u` on the same grid. When provided, an uncertainty ellipse
        is drawn at the tip of each arrow, see :func:`xoa.core.plot.plot_vector_ellipses`.
        It is available as the ``ellipses`` attribute of the returned quiver.
    vstd: None, xarray.DataArray
        Standard deviation of `v`, which defaults to `ustd`
    uvcorr: None, xarray.DataArray
        Correlation between `u` and `v`, which defaults to zero
    nsigma: float
        Radius of the ellipses in standard deviations. The default includes 95% of a
        gaussian distribution in 2D, while 2 only includes 86%.
    ellipse_kwargs: None, dict
        Parameters of the ellipses, like ``facecolor``, ``edgecolor`` or ``label``.
        They are drawn with the color of the arrows, with a transparent face,
        unless the arrows are colored by speed.
    kwargs:
        Extra parameters are passed to :func:`xoa.core.plot.plot_vectors`, like
        ``scale``, ``width``, ``cmap`` or ``alpha``. The scale is adapted by default
        to the spacing between arrows. With ``color="speed"``,
        ``add_colorbar`` and ``cbar_kwargs`` are also accepted.

    Return
    ------
    matplotlib.quiver.Quiver

    Example
    -------
    .. code-block:: python

        ax = plot_field(speed, cmap="cmo.speed")
        plot_vectors(u, v, ax=ax, color="w", scale=20)

    See also
    --------
    plot_field
    plot_flow
    xoa.core.plot.plot_vectors
    """
    from . import grid as xgrid

    ccrs, _ = import_cartopy()
    if transform is None:
        transform = ccrs.PlateCarree()
    lon, lat = xgrid.get_lonlat_2d(u)
    extent = xgeo.get_extent((lon.values, lat.values), margin=margin)
    ax = get_map_axes(ax, extent, transform, map_kw)
    dims = lon.dims
    uu, vv = u.transpose(*dims).values, v.transpose(*dims).values
    min_spacing = _opt(min_spacing, "plot.vectors_min_spacing")
    sy, sx = cplot.get_strides(stride, lon.values, lat.values, ax, transform, min_spacing)

    speed = np.hypot(uu, vv)
    if "scale" not in kwargs and np.isfinite(speed).any():
        # The strongest arrows are about twice as long as the spacing between arrows
        narrows = np.ceil(speed.shape[1] / sx)
        kwargs["scale"] = float(np.nanpercentile(speed, 95)) * narrows / 2
        kwargs.setdefault("scale_units", "width")
    add_cbar = kwargs.pop("add_colorbar", True)
    cbar_kwargs = kwargs.pop("cbar_kwargs", None)
    by_speed = isinstance(color, str) and color == "speed"
    if by_speed:
        kwargs.setdefault("cmap", "viridis")
        kwargs.setdefault("clim", (0, float(np.nanmax(speed))))
    else:
        kwargs["color"] = color
    quiver = cplot.plot_vectors(
        ax,
        lon.values,
        lat.values,
        uu,
        vv,
        (sy, sx),
        c=speed if by_speed else None,
        transform=transform,
        **kwargs,
    )

    if ustd is not None:
        if not by_speed:
            ellipse_kwargs = {
                "facecolor": mcolors.to_rgba(color, 0.2),
                "edgecolor": color,
                **(ellipse_kwargs or {}),
            }
        quiver.ellipses = _add_ellipses_(
            ax,
            quiver,
            lon,
            lat,
            (sy, sx),
            transform,
            dims,
            ustd,
            vstd,
            uvcorr,
            nsigma,
            ellipse_kwargs,
        )
    if by_speed and add_cbar:
        label = xr.DataArray(speed, attrs={"long_name": "Speed", "units": u.attrs.get("units")})
        add_colorbar(quiver, ax, da=label, **(cbar_kwargs or {}))
    if key:
        _add_key_(ax, quiver, speed[::sy, ::sx], key, u, key_pos)
    if title:
        ax.set_title(title)
    return quiver


def _add_ellipses_(ax, quiver, lon, lat, stride, transform, dims, ustd, vstd, uvcorr, nsigma, kw):
    """Add the uncertainty ellipses of an under-sampled quiver, rotated like its arrows"""
    sub = (slice(None, None, stride[0]), slice(None, None, stride[1]))
    std = [None if a is None else a.transpose(*dims).values[sub] for a in (ustd, vstd, uvcorr)]
    rotation = None
    if transform != getattr(ax, "projection", transform):
        x, y = lon.values[sub], lat.values[sub]
        ru, rv = ax.projection.transform_vectors(transform, x, y, np.ones_like(x), np.zeros_like(x))
        rotation = np.arctan2(rv, ru)
    return cplot.plot_vector_ellipses(
        ax, quiver, *std, nsigma=nsigma, rotation=rotation, **(kw or {})
    )


def _taylor_points_(da, ref, dim):
    """Statistics of the points of a single data array, and their labels"""
    da, ref = xr.broadcast(da, ref)
    dims = list(da.dims) if dim is None else ([dim] if isinstance(dim, str) else list(dim))
    for d in dims:
        if d not in da.dims:
            raise exceptions.XoaError(f"Invalid dimension: {d}. Valid dimensions: {da.dims}")
    pdims = [d for d in da.dims if d not in dims]
    da = da.transpose(*pdims, *dims)
    ref = ref.transpose(*pdims, *dims)
    npoints = int(np.prod([da.sizes[d] for d in pdims])) if pdims else 1
    out = cstats.taylor_stats(da.values.reshape(npoints, -1), ref.values.reshape(npoints, -1))
    if pdims:
        index = da.stack(point=pdims).get_index("point")
        labels = [
            ", ".join(map(str, item if isinstance(item, tuple) else (item,))) for item in index
        ]
    else:
        labels = [None]
    return out, labels


def plot_taylor(
    obj, ref, dim=None, normalize=False, labels=None, values=None, diagram=None, **kwargs
):
    """Plot a Taylor diagram of arrays against a reference

    The standard deviation, the correlation with the reference and the centered root mean
    square difference are computed over the dimensions ``dim``, and the other dimensions
    create the points of the diagram. The samples that are missing in the array or in the
    reference are ignored. Correlations may be negative.

    Parameters
    ----------
    obj: xarray.DataArray, xarray.Dataset
        Array to evaluate. With a dataset, each variable gives at least one point.
    ref: xarray.DataArray, xarray.Dataset, str
        Reference, which is broadcast against the array. With a dataset, it can be a variable
        name, or a dataset whose variables have the names of the variables of ``obj``.
    dim: None, str, list(str)
        Dimensions where the statistics are computed, which are all the dimensions by default,
        giving a single point per variable. Dimensions that are not listed create points.
    normalize: bool
        Divide the standard deviations by the one of the reference, which is thus at 1.
        It is required when the reference has different standard deviations for the points.
    labels: None, list(str)
        Labels of the points, that are shown in the legend. They are
        made from the variable names and the coordinates of the point dimensions by default.
    values: None, array_like, xarray.DataArray
        One value per point, with the same order, that colors the markers
        instead of the legend, with a colorbar labelled with :func:`get_label`.
    diagram: None, xoa.core.plot.TaylorDiagram
        Existing diagram
    kwargs:
        Extra parameters, like ``markers``, ``colors``, ``rmax``, ``rms_levels`` or ``cmap``,
        are passed to :func:`xoa.core.plot.plot_taylor`.

    Return
    ------
    xoa.core.plot.TaylorDiagram

    Example
    -------
    .. code-block:: python

        # One point per model, statistics over time and space
        plot_taylor(ds.sst_models, ds.sst_obs, dim=("time", "lat", "lon"), markers=["o", "s"])
        # One point per variable of a dataset
        plot_taylor(ds_models, ref=ds_obs, normalize=True)

    See also
    --------
    xoa.core.plot.TaylorDiagram
    xoa.core.stats.taylor_stats
    """
    if isinstance(obj, xr.Dataset):
        items = []
        for name, da in obj.data_vars.items():
            if isinstance(ref, str):
                rda = obj[ref]
                if name == ref:
                    continue
            elif isinstance(ref, xr.Dataset):
                if name not in ref:
                    continue
                rda = ref[name]
            else:
                rda = ref
            items.append((name, da, rda))
        if not items:
            raise exceptions.XoaError("No variable to compare with the reference")
    else:
        items = [(None, obj, ref)]
    stats = []
    pts = []
    for name, da, rda in items:
        out, plabels = _taylor_points_(da, rda, dim)
        stats.append(out)
        for label in plabels:
            pts.append(", ".join(str(x) for x in (name, label) if x is not None) or None)
    std, std_ref, corr, _ = (np.concatenate([out[i] for out in stats]) for i in range(4))

    if normalize:
        std = std / std_ref
        ref_std = 1.0
    else:
        ref_std = float(np.nanmean(std_ref))
        if not np.allclose(std_ref, ref_std, equal_nan=True):
            raise exceptions.XoaError(
                "The reference has different standard deviations: use normalize=True"
            )

    if labels is None and len(pts) > 1:
        labels = pts
    if diagram is None:
        first = items[0][1]
        units = first.attrs.get("units")
        if normalize:
            kwargs.setdefault("std_label", "Normalized standard deviation")
        elif units:
            kwargs.setdefault("std_label", f"Standard deviation [{units}]")
    if values is not None:
        if isinstance(values, xr.DataArray):
            cbar_kwargs = dict(kwargs.get("cbar_kwargs") or {})
            cbar_kwargs.setdefault("label", get_label(values))
            kwargs["cbar_kwargs"] = cbar_kwargs
        values = np.ravel(values)
    return cplot.plot_taylor(
        std, corr, ref_std=ref_std, diagram=diagram, labels=labels, values=values, **kwargs
    )


_ROSE_DIRECTIONS = ["wfdir", "wtdir", "wdir", "th1p", "dp"]
_ROSE_V = ["vgeo", "vy", "v", "vsurf", "vbt", "vbc", "vgeos", "v10m", "vy10m", "vair"]


# %% spectra


def _as_spectra_(spec):
    """Turn a data array, or a list or dict of them, into a dict of labels to arrays"""
    if isinstance(spec, xr.DataArray):
        return {spec.name: spec}
    if isinstance(spec, dict):
        return dict(spec)
    return {da.name if da.name is not None else i: da for i, da in enumerate(spec)}


def _get_psd_label_(da):
    """Label of a power spectral density, like ``Power spectral density [°C² / cpd]``

    The units of :func:`xoa.spectral.get_psd_units` are written with a slash rather
    than with a superscript minus, which many fonts lack.
    """
    label = "Power spectral density"
    units = da.attrs.get("units")
    if not units:
        return label
    match = re.match(r"^(\(.+\)|\S+)2(?: (\S+)-1| / \((.+)\))?$", units)
    if not match:
        return f"{label} [{_get_pretty_units_(units)}]"
    data_units, spectral_units = match.group(1), match.group(2) or match.group(3)
    data_units = data_units[1:-1] if data_units.startswith("(") else data_units
    pretty = _get_pretty_units_(data_units)
    if "⁻" in pretty or " " in pretty:
        pretty = f"({data_units})"
    return f"{label} [{pretty}²" + (f" / {spectral_units}]" if spectral_units else "]")


def _squeeze_spectrum_(da, dim):
    """Drop the dimensions of size 1 other than `dim`, like the spectral or band one"""
    return da.squeeze([d for d in da.dims if d != dim and da.sizes[d] == 1], drop=True)


def _inverse_(x):
    with np.errstate(divide="ignore"):
        return 1.0 / np.asarray(x, dtype="d")


def add_spectral_slopes(ax, slopes, k=None, anchor=None, color="0.4", fontsize=8, **kwargs):
    """Add reference power laws ``k**slope`` to a log-log plot of spectra

    Parameters
    ----------
    ax: matplotlib.axes.Axes
    slopes: list of float, dict
        Slopes, or a dict of labels to slopes, like ``{"SQG": -11 / 3, "QG": -5}``.
    k: tuple of float, None
        Range of the lines, which defaults to the middle third of the axis in log space.
    anchor: tuple of float, None
        Point ``(k, psd)`` that all lines go through, which defaults to the start of the
        range at the bottom fifth of the axis in log space.
    color: color
    fontsize: float
    kwargs: dict
        Extra parameters are passed to :meth:`matplotlib.axes.Axes.plot`.

    Return
    ------
    list of matplotlib.lines.Line2D
    """
    if not isinstance(slopes, dict):
        slopes = {format_power_law(slope, math=True): slope for slope in slopes}
    xlim = np.log10(ax.get_xlim())
    ylim = np.log10(ax.get_ylim())
    if k is None:
        k = 10 ** (xlim[0] + np.ptp(xlim) / 3), 10 ** (xlim[0] + 2 * np.ptp(xlim) / 3)
    if anchor is None:
        anchor = k[0], 10 ** (ylim[0] + 0.8 * np.ptp(ylim))
    kwargs.setdefault("ls", "--")
    kwargs.setdefault("lw", 1)
    kk = np.geomspace(*k, 20)
    lines = []
    for label, slope in slopes.items():
        yy = anchor[1] * (kk / anchor[0]) ** slope
        lines.extend(ax.plot(kk, yy, color=color, **kwargs))
        ax.text(kk[-1], yy[-1], f" {label}", color=color, fontsize=fontsize, va="center")
    ax.set_xlim(10**xlim)
    ax.set_ylim(10**ylim)
    return lines


def format_power_law(slope, var="k", max_denominator=6, math=False):
    """Format a power law like ``k⁻¹¹ᐟ³``, for legends and titles

    Parameters
    ----------
    slope: float
        Exponent, approximated by a fraction.
    var: str
        Variable, like ``"k"`` for wavenumbers or ``"ω"`` for frequencies.
    max_denominator: int
        Maximal denominator of the fraction.
    math: bool
        Use the mathtext of matplotlib, like ``$k^{-11/3}$``, rather than unicode
        superscripts, whose minus sign many fonts lack.

    Return
    ------
    str

    Example
    -------
    .. ipython:: python

        @suppress
        from xoa.plot import format_power_law
        format_power_law(-11 / 3)
        format_power_law(-2, var="ω")
        format_power_law(-5, math=True)
    """
    from fractions import Fraction

    frac = Fraction(slope).limit_denominator(max_denominator)
    text = str(frac.numerator) if frac.denominator == 1 else f"{frac.numerator}/{frac.denominator}"
    if math:
        return f"${var}^{{{text}}}$"
    sup = str.maketrans("-0123456789/", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹ᐟ")
    return var + text.translate(sup)


def add_spectral_bands(ax, bands, colors=None, alpha=0.12, fontsize=8):
    """Shade bands of frequencies or wavenumbers and label them at the top of the axes

    The bands outside the horizontal axis are skipped.

    Parameters
    ----------
    ax: matplotlib.axes.Axes
    bands: dict, xarray.DataArray, xarray.Dataset
        Bands as a dict of names to ``(kmin, kmax)``, None meaning the axis limit,
        like those of :func:`xoa.spectral.band_variance`, or the variances of
        :func:`xoa.spectral.band_variance` themselves, see :func:`xoa.spectral.get_bands`.
    colors: list of color, None
        Colors of the bands, which default to the color cycle.
    alpha: float
    fontsize: float

    Return
    ------
    list of matplotlib.patches.Polygon
    """
    if isinstance(bands, (xr.DataArray, xr.Dataset)):
        bands = xspectral.get_bands(bands)
    xlim = ax.get_xlim()
    log_range = np.log10(xlim[1] / xlim[0])
    colors = colors or plt.rcParams["axes.prop_cycle"].by_key()["color"]
    patches = []
    row = 0
    for i, (name, (lo, hi)) in enumerate(bands.items()):
        lo = xlim[0] if lo is None else lo
        hi = xlim[1] if hi is None else hi
        if hi <= xlim[0] or lo >= xlim[1]:
            continue  # outside the axis
        color = colors[i % len(colors)]
        patches.append(ax.axvspan(lo, hi, color=color, alpha=alpha, lw=0, zorder=0))
        # Stagger the labels of narrow bands on two rows so that they do not overlap
        narrow = np.log10(min(hi, xlim[1]) / max(lo, xlim[0])) < 0.15 * log_range
        row = 1 - row if narrow else 0
        ax.text(
            np.sqrt(max(lo, xlim[0]) * min(hi, xlim[1])),
            0.98 - 0.07 * row,
            name,
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=fontsize,
            color=color,
        )
    ax.set_xlim(xlim)
    return patches


def plot_spectrum(
    spec,
    ax=None,
    dim=None,
    slopes=None,
    slopes_kwargs=None,
    bands=None,
    inverse_axis=True,
    legend=True,
    **kwargs,
):
    """Plot one or several spectra in log-log space

    Parameters
    ----------
    spec: xarray.DataArray, list, dict
        1D spectrum, like those of :func:`xoa.spectral.frequency_spectrum` and
        :func:`xoa.spectral.wavenumber_spectrum`, or a list or dict of labels to spectra
        to compare them, like a model and observations. Average them first over the other
        dimensions, like time: only the dimensions of size 1 are dropped.
    ax: matplotlib.axes.Axes, None
    dim: str, None
        Spectral dimension, ``wavenumber`` or ``frequency`` by default.
    slopes: list of float, dict, None
        Reference power laws, see :func:`add_spectral_slopes`.
    slopes_kwargs: dict, None
        Passed to :func:`add_spectral_slopes`.
    bands: dict, xarray.DataArray, xarray.Dataset, None
        Bands to shade, see :func:`add_spectral_bands`.
    inverse_axis: bool
        Add a top axis of the wavelengths or periods.
    legend: bool
        Add a legend when there are several spectra.
    kwargs: dict
        Extra parameters are passed to :meth:`matplotlib.axes.Axes.loglog`.

    Return
    ------
    matplotlib.axes.Axes

    Example
    -------
    .. code-block:: python

        spec_model = wavenumber_spectrum(ds_model.ssh).mean("time")
        spec_alti = wavenumber_spectrum(ds_alti.adt).mean("time")
        plot_spectrum(
            {"Model": spec_model, "Altimetry": spec_alti},
            slopes=[-5, -11 / 3],
            bands={"meso": (1 / 300, 1 / 70)},
        )

    See also
    --------
    plot_spectrum_2d
    plot_band_variance
    xoa.spectral.wavenumber_spectrum
    xoa.spectral.frequency_spectrum
    """
    spectra = _as_spectra_(spec)
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4.5), constrained_layout=True)
    first = None
    for label, da in spectra.items():
        sdim = xspectral.get_spectral_dim(da, dim)
        da = _squeeze_spectrum_(da, sdim)
        if da.ndim != 1:
            raise exceptions.XoaError(
                f"The spectrum must be 1D: reduce its dimensions {[d for d in da.dims if d != sdim]}"
            )
        k = da[sdim]
        valid = (k.values > 0) & np.isfinite(da.values) & (da.values > 0)
        ax.loglog(k.values[valid], da.values[valid], label=label, **kwargs)
        first = first if first is not None else (da, k)

    if first is not None:
        da, k = first
        ax.set_xlabel(get_label(k))
        ax.set_ylabel(_get_psd_label_(da))
        if inverse_axis:
            inv_name = "wavelength" if "wavenumber" in k.name else "period"
            sec = ax.secondary_xaxis("top", functions=(_inverse_, _inverse_))
            units = da[inv_name].attrs.get("units") if inv_name in da.coords else None
            sec.set_xlabel(f"{inv_name.capitalize()}" + (f" [{units}]" if units else ""))
    ax.grid(True, which="major", alpha=0.3)
    if slopes:
        add_spectral_slopes(ax, slopes, **(slopes_kwargs or {}))
    if bands is not None:
        add_spectral_bands(ax, bands)
    if legend and len(spectra) > 1:
        ax.legend()
    return ax


def plot_spectrum_2d(
    spec, ax=None, cmap="viridis", vmin=None, vmax=None, add_colorbar=True, **kwargs
):
    """Plot a 2D wavenumber spectrum with a logarithmic color scale

    Parameters
    ----------
    spec: xarray.DataArray
        2D spectrum of :func:`xoa.spectral.wavenumber_spectrum` with ``isotropic=False``,
        averaged over its other dimensions, like time.
    ax: matplotlib.axes.Axes, None
    cmap: str, matplotlib.colors.Colormap
    vmin, vmax: float, None
        Limits of the color scale, which default to 6 decades below the maximum.
    add_colorbar: bool
    kwargs: dict
        Extra parameters are passed to :meth:`matplotlib.axes.Axes.pcolormesh`.

    Return
    ------
    matplotlib.collections.QuadMesh
    """
    if spec.ndim != 2:
        raise exceptions.XoaError("The 2D spectrum must have only two dimensions")
    ydim, xdim = spec.dims
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 5), constrained_layout=True)
    data = spec.where(spec > 0)
    vmax = float(data.max()) if vmax is None else vmax
    vmin = vmax * 1e-6 if vmin is None else vmin
    mappable = ax.pcolormesh(
        spec[xdim].values,
        spec[ydim].values,
        data.values,
        cmap=cmap,
        norm=mcolors.LogNorm(vmin, vmax),
        shading="nearest",
        **kwargs,
    )
    ax.set_xlabel(get_label(spec[xdim]))
    ax.set_ylabel(get_label(spec[ydim]))
    ax.set_aspect("equal")
    if add_colorbar:
        _add_colorbar_(mappable, ax, label=_get_psd_label_(spec))
    return mappable


def plot_band_variance(var, ax=None, ref=None, band_dim="band", log=False, legend=True, **kwargs):
    """Compare the variance of datasets in bands of scales, as grouped bars

    Parameters
    ----------
    var: xarray.DataArray, list, dict
        Variances of :func:`xoa.spectral.band_variance`, 1D along `band_dim`, or a list or
        dict of labels to them. The other dimensions of size 1 are dropped.
    ax: matplotlib.axes.Axes, None
    ref: str, None
        Label of the reference: the bars are then the ratios to it, with a line at 1.
    band_dim: str
    log: bool
        Logarithmic vertical axis.
    legend: bool
    kwargs: dict
        Extra parameters are passed to :meth:`matplotlib.axes.Axes.bar`.

    Return
    ------
    matplotlib.axes.Axes
    """
    variances = {label: _squeeze_spectrum_(da, band_dim) for label, da in _as_spectra_(var).items()}
    if ref is not None:
        if ref not in variances:
            raise exceptions.XoaError(f"Unknown reference: {ref!r}")
        variances = {label: da / variances[ref] for label, da in variances.items() if label != ref}
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
    names = None
    width = 0.8 / max(len(variances), 1)
    for i, (label, da) in enumerate(variances.items()):
        if da.dims != (band_dim,):
            raise exceptions.XoaError(f"The variances must be 1D along {band_dim}")
        names = [str(name) for name in da[band_dim].values]
        xx = np.arange(len(names)) + (i - (len(variances) - 1) / 2) * width
        ax.bar(xx, da.values, width=width, label=label, **kwargs)
    if names is not None:
        ax.set_xticks(np.arange(len(names)), names)
    if ref is not None:
        ax.axhline(1, color="k", lw=0.8)
        ax.set_ylabel(f"Variance ratio to {ref}")
    else:
        first = next(iter(variances.values()))
        units = first.attrs.get("units")
        ax.set_ylabel("Variance" + (f" [{_get_pretty_units_(units)}]" if units else ""))
    if log:
        ax.set_yscale("log")
    ax.grid(True, axis="y", alpha=0.3)
    if legend and len(variances) > 1:
        ax.legend()
    return ax


def _is_cartesian_(da):
    """Tell if an array is rather a northward component than a direction"""
    if not isinstance(da, xr.DataArray):
        return False
    specs = xmeta.get_meta_specs(da)
    if specs.match_data_var(da, _ROSE_DIRECTIONS) or str(da.attrs.get("units", "")).startswith(
        "degree"
    ):
        return False
    return bool(specs.match_data_var(da, _ROSE_V))


def _get_uv_(ds):
    """Eastward and northward components of the currents or the wind of a dataset"""
    u, v = dyn.get_u(ds), dyn.get_v(ds)
    if u is None or v is None:
        u, v = xmeta.get_variant(ds, "u10m"), xmeta.get_variant(ds, "v10m")
    if u is None or v is None:
        raise exceptions.XoaError(
            "Cannot find the wind speed or the wave height, nor the components "
            "of the currents or the wind in the dataset"
        )
    return u, v


def plot_rose(value, direction=None, cartesian=None, from_=False, **kwargs):
    """Plot a wind, wave or current rose

    The frequencies of the directions are stacked by bins of value. The
    samples that are missing in the value or in the direction are ignored: mask
    the bad quality ones before, for instance with :meth:`xarray.DataArray.where`.

    Parameters
    ----------
    value: xarray.DataArray, xarray.Dataset
        Wind speed or wave height, for instance, or the eastward component when
        ``cartesian`` is true. With a dataset, the first of the ``"wspd"``
        and ``"hs"`` generic meta names that is found is used, and the direction is searched
        with :mod:`xoa.meta` when not provided.
        When none is found, the components of the currents are searched with
        :func:`xoa.dyn.get_u` and :func:`xoa.dyn.get_v`, then those of the wind.
    direction: None, xarray.DataArray
        Direction in degrees, clockwise from the north, with the same shape as the value.
        It is the direction that the wind or the waves come from or go to: this does not
        change the plot. The ``"wfdir"``, ``"wtdir"``, ``"wdir"``, ``"th1p"`` and ``"dp"``
        generic names are searched in a dataset.
        It is the northward component when ``cartesian`` is true.
    cartesian: None, bool
        Are the arguments the eastward and northward components ``(u, v)`` instead of
        ``(value, direction)``? The rose is then made of the speed and of its direction.
        If None, ``direction`` is taken as a northward component when it is identified
        as such with :mod:`xoa.meta` and has no angle units.
    from_: bool
        With components, use the direction the flow comes from, like the wind and
        the waves, instead of the direction it goes to, like the currents.
    kwargs:
        Extra parameters, like ``nsector``, ``edges``, ``cmap`` or ``rmax``,
        are passed to :func:`xoa.core.plot.plot_rose`.

    Return
    ------
    xoa.core.plot.Rose

    Example
    -------
    .. code-block:: python

        plot_rose(ds.hs, ds.direction, nsector=12)
        plot_rose(ds)  # variables are searched
        plot_rose(ds.u, ds.v, from_=True)
        plot_rose(ds.uo, ds.vo_alias, cartesian=True)  # when the components are not identified

    See also
    --------
    xoa.core.plot.Rose
    xoa.core.stats.rose_hist
    """
    ds = value
    if isinstance(ds, xr.Dataset):
        if cartesian is None and direction is None:
            cartesian = xmeta.get_variant(ds, ["wspd", "hs"]) is None
        if cartesian:
            value, direction = _get_uv_(ds)
        else:
            value = xmeta.get_variant(ds, ["wspd", "hs"])
            if value is None:
                raise exceptions.XoaError(
                    "Cannot find the wind speed or the wave height in the dataset"
                )
    if direction is None:
        if not isinstance(ds, xr.Dataset):
            raise exceptions.XoaError("The direction is required when the value is a data array")
        direction = xmeta.get_variant(ds, _ROSE_DIRECTIONS)
        if direction is None:
            raise exceptions.XoaError("Cannot find the direction in the dataset")
    if cartesian is None:
        cartesian = _is_cartesian_(direction)
    value, direction = xr.broadcast(value, direction)
    if cartesian:
        u, v = value, direction
        value = np.hypot(u, v).assign_attrs(long_name="Speed", units=u.attrs.get("units", ""))
        direction = np.degrees(np.arctan2(u, v)) + (180.0 if from_ else 0.0)
    kwargs.setdefault("label", get_label(value))
    return cplot.plot_rose(direction.values % 360.0, value.values, **kwargs)


# %% Shapes


def plot_box(lon, lat, ax=None, **kwargs):
    """Plot a box, with the arguments of :func:`xoa.geo.get_geosel`

    Parameters
    ----------
    lon, lat: (float, float)
        Ranges of longitudes, that may cross the dateline like ``(170, -170)``, and latitudes
    ax: None, matplotlib.axes.Axes
        Axes to plot on, which defaults to the current one
    kwargs:
        Extra parameters are passed to :func:`xoa.core.plot.plot_box`.

    Return
    ------
    matplotlib.patches.Polygon

    See also
    --------
    plot_circle
    plot_polygon
    """
    ax = plt.gca() if ax is None else ax
    return cplot.plot_box(ax, lon, lat, **kwargs)


def plot_circle(circle, units="m", ax=None, **kwargs):
    """Plot a circle, with the arguments of :func:`xoa.geo.get_geosel`

    Parameters
    ----------
    circle: (float, float, float)
        Longitude, latitude and radius, in `units`
    units: {"m", "km"}
        Units of the radius
    ax: None, matplotlib.axes.Axes
        Axes to plot on, which defaults to the current one
    kwargs:
        Extra parameters are passed to :func:`xoa.core.plot.plot_circle`.

    Return
    ------
    matplotlib.patches.Polygon

    See also
    --------
    plot_box
    plot_polygon
    """
    lon, lat, radius = circle
    if xgeo.distance_units[units] == xgeo.distance_units.km:
        radius = radius * 1e3
    ax = plt.gca() if ax is None else ax
    return cplot.plot_circle(ax, lon, lat, radius, **kwargs)


def plot_polygon(polygon, ax=None, **kwargs):
    """Plot a polygon, with the arguments of :func:`xoa.geo.get_geosel`

    Parameters
    ----------
    polygon: array_like(n, 2), shapely.Polygon
        Vertices as (lon, lat) pairs in degrees
    ax: None, matplotlib.axes.Axes
        Axes to plot on, which defaults to the current one
    kwargs:
        Extra parameters are passed to :func:`xoa.core.plot.plot_polygon`.

    Return
    ------
    matplotlib.patches.Polygon

    See also
    --------
    plot_box
    plot_circle
    """
    polys = as_polygons(polygon)
    if len(polys) != 1:
        raise exceptions.XoaError("A single polygon is expected")
    ax = plt.gca() if ax is None else ax
    return cplot.plot_polygon(ax, polys[0], **kwargs)


# %% Filters


def _smooth2d_(A, sigma):
    from scipy.ndimage import gaussian_filter

    return gaussian_filter(A, sigma, truncate=3)


class _BaseFilter_:
    def prepare_image(self, src_image, dpi, pad):
        ny, nx, depth = src_image.shape
        padded_src = np.zeros([pad * 2 + ny, pad * 2 + nx, depth], dtype="d")
        padded_src[pad:-pad, pad:-pad, :] = src_image[:, :, :]
        return padded_src

    def get_pad(self, dpi):
        return 0

    def __call__(self, im, dpi):
        pad = self.get_pad(dpi)
        padded_src = self.prepare_image(im, dpi, pad)
        tgt_image = self.process_image(padded_src, dpi)
        return tgt_image, -pad, -pad


class OffsetFilter(_BaseFilter_):
    def __init__(self, offsets=None):
        if offsets is None:
            self.offsets = (0, 0)
        else:
            self.offsets = offsets

    def get_pad(self, dpi):
        return int(max(*self.offsets) / 72.0 * dpi)

    def process_image(self, padded_src, dpi):
        ox, oy = self.offsets
        a1 = np.roll(padded_src, int(ox / 72.0 * dpi), axis=1)
        a2 = np.roll(a1, -int(oy / 72.0 * dpi), axis=0)
        return a2


class GaussianFilter(_BaseFilter_):
    """Gaussian filter"""

    def __init__(self, sigma, alpha=0.5, color=None):
        self.sigma = sigma
        self.alpha = alpha
        if color is None:
            self.color = (0, 0, 0)
        else:
            self.color = color

    def get_pad(self, dpi):
        return int(self.sigma * 3 / 72.0 * dpi)

    def process_image(self, padded_src, dpi):
        # offsetx, offsety = int(self.offsets[0]), int(self.offsets[1])
        tgt_image = np.zeros_like(padded_src)
        aa = _smooth2d_(padded_src[:, :, -1] * self.alpha, self.sigma / 72.0 * dpi)
        tgt_image[:, :, -1] = aa
        tgt_image[:, :, :-1] = self.color
        return tgt_image


class DropShadowFilter(_BaseFilter_):
    """Create a drop shadow"""

    def __init__(self, width, alpha=0.3, color=None, offsets=None):
        self.gauss_filter = GaussianFilter(width / 3, alpha, color)
        self.offset_filter = OffsetFilter(offsets)

    def get_pad(self, dpi):
        return max(self.gauss_filter.get_pad(dpi), self.offset_filter.get_pad(dpi))

    def process_image(self, padded_src, dpi):
        t1 = self.gauss_filter.process_image(padded_src, dpi)
        t2 = self.offset_filter.process_image(t1, dpi)
        return t2


class GrowFilter(_BaseFilter_):
    "Enlarge the area"

    def __init__(self, pixels, color=None, alpha=1.0):
        self.pixels = pixels
        if color is None:
            self.color = (1, 1, 1)
        else:
            self.color = color
        self.alpha = alpha

    def __call__(self, im, dpi):
        pad = self.pixels
        ny, nx, depth = im.shape
        new_im = np.empty([pad * 2 + ny, pad * 2 + nx, depth], dtype="d")
        alpha = new_im[:, :, 3]
        alpha.fill(0)
        alpha[pad:-pad, pad:-pad] = im[:, :, -1]
        alpha2 = np.clip(_smooth2d_(alpha, self.pixels / 72.0 * dpi) * 5, 0, 1) * self.alpha
        new_im[:, :, -1] = alpha2
        new_im[:, :, :-1] = self.color
        offsetx, offsety = -pad, -pad

        return new_im, offsetx, offsety


class LightFilter(_BaseFilter_):
    """Apply a light filter"""

    def __init__(self, sigma, fraction=1.0, **kwargs):
        self.gauss_filter = GaussianFilter(sigma / 3, alpha=1)
        self.light_source = mcolors.LightSource(**kwargs)
        self.fraction = fraction

    def get_pad(self, dpi):
        return self.gauss_filter.get_pad(dpi)

    def process_image(self, padded_src, dpi):
        t1 = self.gauss_filter.process_image(padded_src, dpi)
        elevation = t1[:, :, 3]
        rgb = padded_src[:, :, :3]
        rgb2 = self.light_source.shade_rgb(rgb, elevation, fraction=self.fraction)
        tgt = np.empty_like(padded_src)
        tgt[:, :, :3] = rgb2
        tgt[:, :, 3] = padded_src[:, :, 3]

        return tgt


class FilteredArtistList(martist.Artist):
    """
    A simple container to draw filtered artist.
    """

    def __init__(self, artist_list, filter):
        self._artist_list = artist_list
        self._filter = filter
        super().__init__()

    def draw(self, renderer):
        renderer.start_rasterizing()
        if hasattr(renderer, 'start_filter'):
            renderer.start_filter()
        for a in self._artist_list:
            if hasattr(a, 'draw'):
                a.draw(renderer)
        renderer.stop_filter(self._filter)
        renderer.stop_rasterizing()


def add_agg_filter(objs, filter, zorder=None, ax=None, add=True):
    """Add a filtered version of objects to plot

    Parameters
    ----------

    objs: :class:`matplotlib.artist.Artist`
        Plotted objects.
    filter: :class:`BaseFilter`
    zorder: optional
        zorder (else guess from ``objs``).
    ax: optional, :class:`matplotlib.axes.Axes`
    """
    # Input
    if not isinstance(objs, (list, tuple)):
        objs = [objs]
    elif len(objs) == 0:
        return []

    # Filter
    if ax is None:
        ax = plt.gca()
    shadows = FilteredArtistList(objs, filter)
    if hasattr(add, 'add_artist'):
        add.add_artist(shadows)
    elif add:
        ax.add_artist(shadows)

    # Text
    for t in objs:
        if isinstance(t, mtext.Text):
            t.set_path_effects([mpatheffects.Normal()])

    # Adjust zorder
    if zorder is None or zorder is True:
        same = zorder is True
        if hasattr(objs, 'get_zorder'):
            zorder = objs.get_zorder()
        else:
            zorder = objs[0].get_zorder()
        if not same:
            zorder -= 0.1
    if zorder is not False:
        shadows.set_zorder(zorder)

    return shadows


def add_shadow(
    objs,
    width=None,
    xoffset=None,
    yoffset=None,
    alpha=None,
    color=None,
    zorder=None,
    ax=None,
    add=True,
):
    """Add a drop-shadow to objects

    Parameters
    ----------
    objs: :class:`matplotlib.artist.Artist`
        Plotted objects.
    width: None, float
        Width of the gaussian filter in points, which defaults to the ``plot.shadow_width`` option.
    xoffset: None, float
        Shadow offset along X in points, which defaults to the ``plot.shadow_xoffset`` option.
    yoffset: None, float
        Shadow offset along Y in points, which defaults to the ``plot.shadow_yoffset`` option.
    alpha: None, float
        Opacity of the shadow, which defaults to the ``plot.shadow_alpha`` option.
    color: None
        Color of the shadow, which defaults to the ``plot.shadow_color`` option.
    zorder: optional
        zorder (else guess from ``objs``).
    ax: optional, :class:`matplotlib.axes.Axes`

    Inspired from http://matplotlib.sourceforge.net/examples/pylab_examples/demo_agg_filter.html .
    """
    width = _opt(width, "plot.shadow_width")
    xoffset = _opt(xoffset, "plot.shadow_xoffset")
    yoffset = _opt(yoffset, "plot.shadow_yoffset")
    alpha = _opt(alpha, "plot.shadow_alpha")
    color = _opt(color, "plot.shadow_color")
    if color is not None:
        color = mcolors.ColorConverter().to_rgb(color)
    try:
        gauss = DropShadowFilter(width, offsets=(xoffset, yoffset), alpha=alpha, color=color)
        return add_agg_filter(objs, gauss, zorder=zorder, ax=ax, add=add)
    except:
        exceptions.xoa_warn('Cannot plot shadows using agg filters')


def add_glow(objs, width=None, zorder=None, color=None, ax=None, alpha=None, add=True):
    """Add a glow effect to text

    Parameters
    ----------
    objs: :class:`matplotlib.artist.Artist`
        Plotted objects.
    width: None, float
        Width of the gaussian filter in points, which defaults to the ``plot.glow_width`` option.
    color: None
        Color of the glow, which defaults to the ``plot.glow_color`` option.
    alpha: None, float
        Opacity of the glow, which defaults to the ``plot.glow_alpha`` option.
    zorder: optional
        zorder (else guess from ``objs``).
    ax: optional, :class:`matplotlib.axes.Axes`

    Inspired from http://matplotlib.sourceforge.net/examples/pylab_examples/demo_agg_filter.html .
    """
    width = _opt(width, "plot.glow_width")
    color = _opt(color, "plot.glow_color")
    alpha = _opt(alpha, "plot.glow_alpha")
    if color is not None:
        color = mcolors.ColorConverter().to_rgb(color)
    try:
        white_glows = GrowFilter(width, color=color, alpha=alpha)
        return add_agg_filter(objs, white_glows, zorder=zorder, ax=ax, add=add)
    except:
        exceptions.xoa_warn('Cannot add glow effect using agg filters')


def add_lightshading(objs, width=None, fraction=None, zorder=None, ax=None, add=True, **kwargs):
    """Add a light shading effect to objects

    Parameters
    ----------
    objs: :class:`matplotlib.artist.Artist`
        Plotted objects.
    width: None, float
        Width of the gaussian filter in points, which defaults to the
        ``plot.lightshading_width`` option.
    fraction: None, float
        Contrast of the shading, passed to :meth:`matplotlib.colors.LightSource.shade_rgb`.
        Values lower than one give black objects with recent versions of matplotlib.
        It defaults to the ``plot.lightshading_fraction`` option.
    zorder: optional
        zorder (else guess from ``objs``).
    ax: optional, :class:`matplotlib.axes.Axes`
    **kwargs
        Extra keywords are passed to :class:`matplotlib.colors.LightSource`

    Inspired from http://matplotlib.sourceforge.net/examples/pylab_examples/demo_agg_filter.html .
    """
    width = _opt(width, "plot.lightshading_width")
    fraction = _opt(fraction, "plot.lightshading_fraction")
    if zorder is None:
        zorder = True
    try:
        lf = LightFilter(width, fraction=fraction, **kwargs)
        return add_agg_filter(objs, lf, zorder=zorder, add=add, ax=ax)
    except:
        exceptions.xoa_warn('Cannot add light shading effect using agg filters')
