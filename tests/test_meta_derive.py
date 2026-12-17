"""Unit tests for xoa.meta.derive."""

import pytest
import xarray as xr

from xoa import meta as xmeta


@pytest.mark.parametrize(
    "units, power, expected",
    [
        ("m", 2, "m2"),
        ("m s-1", 2, "(m s-1)2"),
        ("m2", 2, "(m2)2"),
        ("s", -1, "s-1"),
        ("m", 1, "m"),
        (None, 2, None),
    ],
)
def test_units_power(units, power, expected):
    assert xmeta.units_power(units, power) == expected


@pytest.mark.parametrize(
    "units, other, expected",
    [
        ("m2", "cpkm", "m2 cpkm-1"),
        ("m2", "cycles per m", "m2 / (cycles per m)"),
        ("m2", None, "m2"),
        (None, "cpd", None),
    ],
)
def test_units_divide(units, other, expected):
    assert xmeta.units_divide(units, other) == expected


@pytest.mark.parametrize(
    "units, other, expected",
    [
        ("N", "m", "N m"),
        ("m", "cycles per m", "m (cycles per m)"),
        ("m2 cpkm-1", "cpkm", "m2"),
        ("m2 / (cycles per m)", "cycles per m", "m2"),
        ("m2", None, "m2"),
        (None, "m", None),
    ],
)
def test_units_multiply(units, other, expected):
    assert xmeta.units_multiply(units, other) == expected


@pytest.fixture
def temp():
    return xr.DataArray(
        [1.0, 2.0],
        dims="time",
        name="temp",
        attrs={
            "long_name": "Temperature",
            "units": "degC",
            "standard_name": "sea_water_temperature",
            "valid_min": -2.0,
            "cell_methods": "depth: mean",
        },
    )


def test_get_derived_attrs(temp):
    """Only the description of the operation and its units are kept by default"""
    attrs = xmeta.get_derived_attrs(temp, "Variance", units=lambda u: xmeta.units_power(u, 2))
    assert attrs == {"long_name": "Variance of Temperature", "units": "degC2"}


def test_get_derived_attrs_keep(temp):
    attrs = xmeta.get_derived_attrs(
        temp, "Mean", units=True, keep=["standard_name", "missing"], cell_methods="time: mean"
    )
    assert attrs == {
        "standard_name": "sea_water_temperature",
        "long_name": "Mean of Temperature",
        "units": "degC",
        "cell_methods": "depth: mean time: mean",
    }


def test_get_derived_attrs_fallbacks(temp):
    """The long name falls back to the name, then to the operation"""
    assert xmeta.get_derived_attrs(temp.drop_attrs(), "Mean")["long_name"] == "Mean of temp"
    attrs = xmeta.get_derived_attrs({}, "Mean", units=lambda u: u + "2")
    assert attrs == {"long_name": "Mean"}
    assert xmeta.get_derived_attrs({}, "Count", units="1")["units"] == "1"


def test_assign_derived_attrs_dataarray(temp):
    # The attributes kept by the operation are replaced
    out = xmeta.assign_derived_attrs(
        temp.mean(keep_attrs=True).rename(None), temp, "Mean", units=True
    )
    assert out.name == "temp"
    assert out.attrs == {"long_name": "Mean of Temperature", "units": "degC"}
    assert temp.attrs["long_name"] == "Temperature"
    with pytest.raises(TypeError):
        xmeta.assign_derived_attrs(temp, temp.to_dataset(), "Mean")


def test_assign_derived_attrs_dataset(temp):
    """Only the transformed variables of the dataset get new attributes"""
    ds = xr.Dataset(
        {"temp": temp, "sal": temp.rename("sal"), "flag": ((), 1, {"long_name": "Flag"})}
    )
    out = xmeta.assign_derived_attrs(ds.mean(keep_attrs=True), ds, "Mean", names=["temp", "sal"])
    assert out.temp.attrs == {"long_name": "Mean of Temperature"}
    assert out.flag.attrs == {"long_name": "Flag"}
    assert ds.temp.attrs["long_name"] == "Temperature"
    out = xmeta.assign_derived_attrs(ds.mean(keep_attrs=True), ds, "Mean")
    assert out.flag.attrs == {"long_name": "Mean of Flag"}
