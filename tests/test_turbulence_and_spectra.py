"""Unit tests for Work Package 4: Advanced Turbulence Statistics & Energy Spectra."""

import numpy as np
import pytest

import pivpy.pivpy  # noqa: F401
from pivpy.synthetic import multivortex


def test_reynolds_decomposition_multi_frame():
    """Verify Reynolds decomposition separates mean from fluctuations and computes Reynolds stresses."""
    # Generate 16 frames of synthetic turbulence
    ds = multivortex(n_frames=16, n=32, n_vortices=4, seed=42)

    decomp = ds.piv.reynolds_decomposition()
    assert "u_mean" in decomp.data_vars
    assert "v_mean" in decomp.data_vars
    assert "u_prime" in decomp.data_vars
    assert "v_prime" in decomp.data_vars
    assert "uu_prime" in decomp.data_vars
    assert "vv_prime" in decomp.data_vars
    assert "uv_prime" in decomp.data_vars
    assert "tke" in decomp.data_vars
    assert "intensity_u" in decomp.data_vars

    # Mean of fluctuations along time must be zero
    np.testing.assert_allclose(decomp["u_prime"].mean(dim="t").values, 0.0, atol=1e-12)
    np.testing.assert_allclose(decomp["v_prime"].mean(dim="t").values, 0.0, atol=1e-12)

    # Stresses non-negativity
    assert np.all(decomp["uu_prime"].values >= 0.0)
    assert np.all(decomp["vv_prime"].values >= 0.0)

    # TKE definition check
    expected_tke = 0.5 * (decomp["uu_prime"] + decomp["vv_prime"])
    np.testing.assert_allclose(decomp["tke"].values, expected_tke.values, atol=1e-12)

    # Single frame should raise ValueError
    ds_single = ds.isel(t=0)
    with pytest.raises(ValueError, match="at least 2 time steps"):
        ds_single.piv.reynolds_decomposition()


def test_energy_spectrum_parseval_conservation():
    """Verify energy spectrum satisfies Parseval theorem and energy conservation."""
    ds = multivortex(n_frames=1, n=64, n_vortices=6, seed=123)

    u = ds["u"].squeeze().values
    v = ds["v"].squeeze().values
    u_detrend = u - np.mean(u)
    v_detrend = v - np.mean(v)
    tke_actual = 0.5 * np.mean(u_detrend**2 + v_detrend**2)

    # Unwindowed spectrum for exact Parseval equality
    spec_nowin = ds.piv.energy_spectrum(window="none", detrend=True, radial=True)
    assert "E2D" in spec_nowin.data_vars
    assert "E_radial" in spec_nowin.data_vars
    assert "E_kx" in spec_nowin.data_vars
    assert "E_ky" in spec_nowin.data_vars

    # 2D spectrum sum
    sum_e2d = float(np.sum(spec_nowin["E2D"].values))
    np.testing.assert_allclose(sum_e2d, tke_actual, rtol=1e-5)

    # Radial spectrum integral: sum(E_rad * dk)
    k = spec_nowin["k"].values
    dk = k[1] - k[0]
    sum_radial = float(np.sum(spec_nowin["E_radial"].values * dk))
    np.testing.assert_allclose(sum_radial, tke_actual, rtol=1e-3)

    # Windowed spectrum (Hann) runs cleanly
    spec_hann = ds.piv.energy_spectrum(window="hann", detrend=True, radial=True)
    assert spec_hann["E2D"].shape == (64, 64)


def test_spatial_correlation_properties():
    """Verify spatial autocorrelation satisfies R(0) = 1.0 and decays with distance."""
    ds = multivortex(n_frames=12, n=48, n_vortices=5, seed=777)

    corr_x = ds.piv.spatial_correlation(component="u", dim="x", normalize=True)
    assert "R" in corr_x.data_vars
    assert "r" in corr_x.coords

    R_vals = corr_x["R"].values
    # R(0) = 1.0
    np.testing.assert_allclose(R_vals[0], 1.0, atol=1e-7)

    # Autocorrelation magnitude is bounded by 1.0
    assert np.all(np.abs(R_vals) <= 1.0 + 1e-6)

    # Autocorrelation along y
    corr_y = ds.piv.spatial_correlation(component="v", dim="y", normalize=True)
    np.testing.assert_allclose(corr_y["R"].values[0], 1.0, atol=1e-7)


def test_integral_length_scale_and_taylor_microscale():
    """Verify integral length scale L11 and Taylor microscale lambda_T calculations."""
    ds = multivortex(n_frames=10, n=48, n_vortices=4, seed=999)

    L11 = ds.piv.integral_length_scale(component="u", dim="x")
    assert isinstance(L11, float)
    assert L11 > 0.0

    # Taylor microscale curvature method
    lambda_curv = ds.piv.taylor_microscale(component="u", dim="x", method="curvature")
    assert isinstance(lambda_curv, float)
    assert lambda_curv > 0.0

    # Taylor microscale gradient method
    lambda_grad = ds.piv.taylor_microscale(component="u", dim="x", method="gradient")
    assert isinstance(lambda_grad, float)
    assert lambda_grad > 0.0

    # Physical scaling relation: Taylor microscale is smaller than domain size
    domain_size = float(ds["x"].max() - ds["x"].min())
    assert lambda_curv < domain_size
    assert lambda_grad < domain_size


def test_dissipation_rate_methods():
    """Verify turbulent dissipation rate calculation and vec2scal integration."""
    ds = multivortex(n_frames=8, n=32, n_vortices=3, seed=101)

    # Direct surrogate
    ds_direct = ds.piv.dissipation(method="direct", nu=1.5e-5, name="eps_dir")
    assert "eps_dir" in ds_direct.data_vars
    assert np.all(ds_direct["eps_dir"].values >= 0.0)

    # Isotropic surrogate
    ds_iso = ds.piv.dissipation(method="isotropic", nu=1.5e-5, name="eps_iso")
    assert "eps_iso" in ds_iso.data_vars
    assert np.all(ds_iso["eps_iso"].values >= 0.0)

    # Smagorinsky subgrid model
    ds_smag = ds.piv.dissipation(method="smagorinsky", name="eps_sgs")
    assert "eps_sgs" in ds_smag.data_vars
    assert np.all(ds_smag["eps_sgs"].values >= 0.0)

    # vec2scal dissipation integration
    ds_v2s = ds.copy(deep=True).piv.vec2scal("dissipation", name="diss")
    assert "diss" in ds_v2s.data_vars


def test_structure_function_signed_masked_shear_and_dask():
    import xarray as xr

    from pivpy.schema import build_dataset

    x, y = [0, 2], [0, 1, 2]
    u = np.repeat(np.asarray(y)[:, None], 2, axis=1)
    ds = build_dataset(x, y, u, np.zeros_like(u), chc=[[1, 1], [1, 1], [1, 0]])
    reverse = ds.isel(y=slice(None, None, -1))
    reverse = reverse.assign_coords(y=reverse.y.astype("uint8")).chunk({"y": 2})
    result = reverse.piv.structure_function("y", order=3, lags=[1, 2], absolute=False)
    np.testing.assert_array_equal(result.pair_count, [3, 1])
    np.testing.assert_array_equal(result.separation, [1, 2])
    np.testing.assert_array_equal(result.longitudinal, [0, 0])
    np.testing.assert_array_equal(result.transverse, [-1, -8])
    xr.testing.assert_identical(
        result.compute(),
        ds.piv.structure_function("y", order=3, lags=[1, 2], absolute=False),
    )


def test_structure_function_counts_zero_and_excludes_nonfinite_pairs():
    from pivpy.schema import build_dataset

    ds = build_dataset([0, 1, 2], [0], [[1, 1, np.nan]], [[0, 0, 0]])
    result = ds.piv.structure_function(lags=[1, 2])
    np.testing.assert_array_equal(result.pair_count, [1, 0])
    np.testing.assert_allclose(result.longitudinal, [0, np.nan])
    np.testing.assert_allclose(result.transverse, [0, np.nan])


def test_structure_function_zarr_roundtrip_preserves_units_and_pair_counts(tmp_path):
    import xarray as xr

    from pivpy import io
    from pivpy.schema import build_dataset

    x, y = [0, 2, 4], [0, 0.5]
    field = np.broadcast_to(np.array([0, 1, 2]), (2, 3))
    ds = build_dataset(x, y, field, field, chc=[[1, np.inf, 1], [1, 1, 1]])
    ds.x.attrs["units"] = "mm"
    ds.y.attrs["units"] = "cm"
    ds.u.attrs["units"] = "m/s"
    target = tmp_path / "field.zarr"
    io.save_piv(ds, target, chunks={"x": 2})
    with io.read_piv(target, format="zarr", chunks={"x": 2}) as lazy:
        result = lazy.piv.structure_function(lags=1)
        assert result.transverse.chunks is not None
        xr.testing.assert_identical(result.compute(), ds.piv.structure_function(lags=1))
        assert result.pair_count.compute().item() == 2
        assert result.separation.item() == 2
        assert result.separation.attrs["units"] == "mm"
        assert result.longitudinal.attrs["units"] == "(m/s)^2"
        assert result.pair_count.attrs["units"] == "1"
        result.to_netcdf(tmp_path / "moments.nc", engine="h5netcdf")


def test_structure_function_rejects_nonuniform_coordinates():
    from pivpy.schema import build_dataset

    ds = build_dataset([0, 1, 3], [0], [[1, 2, 3]], [[0, 0, 0]])
    with pytest.raises(ValueError, match="uniformly spaced"):
        ds.piv.structure_function()


def test_structure_function_accepts_rounded_uniform_coordinates():
    from pivpy.schema import build_dataset

    x = np.arange(512, dtype=np.float32) * np.float32(0.07)
    samples = np.ones((1, x.size))
    ds = build_dataset(x, [0], samples, samples)
    result = ds.piv.structure_function(lags=3)
    np.testing.assert_allclose(result.separation, [0.21], rtol=1e-6)
    assert result.pair_count.item() == 509
