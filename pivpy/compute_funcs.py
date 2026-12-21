from __future__ import annotations

import warnings
from collections.abc import Sequence

import numpy as np
import xarray as xr
from numpy.typing import ArrayLike

from pivpy.schema import STANDARD_NAMES

try:
    from scipy.ndimage import map_coordinates as _nd_map_coordinates

except ImportError:  # pragma: no cover
    _nd_map_coordinates = None


try:
    from scipy.interpolate import griddata as _sp_griddata

except ImportError:  # pragma: no cover
    _sp_griddata = None


try:
    from scipy.ndimage import convolve as _nd_convolve

except ImportError:  # pragma: no cover
    _nd_convolve = None


try:
    from scipy.signal import convolve2d as _signal_convolve2d

except ImportError:  # pragma: no cover
    _signal_convolve2d = None


def warn_if_overwriting_scalar(ds: xr.Dataset, name: str) -> None:
    """Warn when a scalar-producing accessor method (vorticity, strain, ...)

    is about to silently overwrite an existing variable of the same name.



    All such methods default to name="w", so calling more than one without

    an explicit name= silently discards the previous result -- this doesn't

    change that default (kept for backward compatibility), it just makes the

    footgun visible instead of silent.

    """

    if name in ds.data_vars:
        warnings.warn(
            f"piv accessor: '{name}' already exists in this dataset and will "
            f"be overwritten. Pass a different name= to keep both fields "
            f"(e.g. name='{name}2').",
            UserWarning,
            stacklevel=3,
        )


def _kernel_flat(filtsize: float) -> np.ndarray:

    n = int(np.ceil(float(filtsize)))

    if n <= 0:
        return np.ones((1, 1), dtype=float)

    k = np.ones((n, n), dtype=float)

    k /= float(np.sum(k))

    return k


def _kernel_gauss(filtsize: float, *, integrated: bool = False) -> np.ndarray:

    fs = float(filtsize)

    if fs <= 0.0 or not np.isfinite(fs):
        return np.ones((1, 1), dtype=float)

    half_width = int(np.ceil(3.5 * fs))

    coords = np.arange(-half_width, half_width + 1, dtype=float)

    if integrated:
        # Integrated Gaussian over pixel area [-0.5, 0.5], to reduce discretization

        # effects for small filtsize.

        try:
            from scipy.special import erf  # type: ignore

        except Exception as exc:  # pragma: no cover
            raise ImportError(
                "filterf(method='igauss') requires SciPy (scipy.special.erf)"
            ) from exc

        s = np.sqrt(2.0) * fs

        left = (coords - 0.5) / s

        right = (coords + 0.5) / s

        g1 = 0.5 * (erf(right) - erf(left))

        k = np.outer(g1, g1)

    else:
        X, Y = np.meshgrid(coords, coords)

        k = np.exp(-(X * X + Y * Y) / (2.0 * fs * fs))

    k = np.asarray(k, dtype=float)

    s = float(np.sum(k))

    if not np.isfinite(s) or s == 0.0:
        return np.ones((1, 1), dtype=float)

    k /= s

    return k


def filter2d_kernel(filtsize: float = 1.0, method: str = "gauss") -> np.ndarray:
    """Return the normalized 2D kernel used by :func:`filter2d`.



    Parameters

    ----------

    filtsize:

        Filter size in mesh units.

    method:

        'gauss', 'flat', or 'igauss'.

    """

    m = str(method).lower()

    fs = float(filtsize)

    if m.startswith("flat"):
        return _kernel_flat(fs)

    if m.startswith("igauss"):
        return _kernel_gauss(fs, integrated=True)

    return _kernel_gauss(fs, integrated=False)


def filter2d(
    arr2: ArrayLike,
    filtsize: float = 1.0,
    method: str = "gauss",
    *,
    mode: str = "valid",
) -> np.ndarray:
    """2D spatial filter by normalized convolution (PIVMAT-inspired).



    Parameters

    ----------

    arr2:

        2D field to filter.

    filtsize:

        Filter size in mesh units (Gaussian sigma-like scale).

    method:

        'gauss', 'flat', or 'igauss' (integrated Gaussian).

    mode:

        'valid' (default) or 'same'. Matches Matlab conv2 modes.



    Notes

    -----

    Missing values are treated as NaN and excluded from the convolution by

    using a weight-mask normalization.

    """

    a = np.asarray(arr2, dtype=float)

    if a.ndim != 2:
        raise ValueError("filter2d expects a 2D array")

    fs = float(filtsize)

    if fs == 0.0:
        return a

    m = str(method).lower()

    if m.startswith("flat"):
        k = _kernel_flat(fs)

    elif m.startswith("igauss"):
        k = _kernel_gauss(fs, integrated=True)

    else:
        k = _kernel_gauss(fs, integrated=False)

    if _signal_convolve2d is None:  # pragma: no cover
        raise ImportError("filter2d requires scipy.signal.convolve2d")

    finite = np.isfinite(a)

    a0 = np.where(finite, a, 0.0)

    w = finite.astype(float)

    mode_l = str(mode).lower()

    if mode_l not in ("valid", "same"):
        raise ValueError("mode must be 'valid' or 'same'")

    num = _signal_convolve2d(a0, k, mode=mode_l, boundary="fill", fillvalue=0.0)

    den = _signal_convolve2d(w, k, mode=mode_l, boundary="fill", fillvalue=0.0)

    out = np.full_like(num, np.nan, dtype=float)

    good = den > 0

    out[good] = num[good] / den[good]

    return out


def bwfilter2d(arr2: np.ndarray, filtsize: float, order: float) -> np.ndarray:
    """2D Butterworth filter in Fourier space (PIVMAT-inspired).



    Parameters

    ----------

    arr2:

        2D array.

    filtsize:

        Cutoff size in grid units. If 0, returns input.

    order:

        Butterworth order. Positive -> low-pass. Negative -> high-pass.



    Notes

    -----

    This follows the PIVMAT convention:

    - k is measured in index space on the FFT-shifted grid.

    - kc = n / filtsize, where n = min(nx, ny).

    - Transfer: T(k)=1/(1+(k/kc)^(order/2)).

    """

    a = np.asarray(arr2, dtype=float)

    if a.ndim != 2:
        raise ValueError("bwfilter2d expects a 2D array")

    fs = float(filtsize)

    if fs == 0.0:
        return a

    ny, nx = a.shape

    # PIVMAT behavior: if odd, discard last row/col.

    if nx % 2 == 1:
        a = a[:, :-1]

        nx -= 1

    if ny % 2 == 1:
        a = a[:-1, :]

        ny -= 1

    n = float(min(nx, ny))

    kc = n / fs

    if not np.isfinite(kc) or kc == 0.0:
        return a

    # Integer-like wavenumbers on the shifted FFT grid: [-N/2 .. N/2-1]

    kx = np.fft.fftshift(np.fft.fftfreq(nx) * nx)

    ky = np.fft.fftshift(np.fft.fftfreq(ny) * ny)

    KX, KY = np.meshgrid(kx, ky)

    k = np.sqrt(KX * KX + KY * KY)

    p = float(order) / 2.0

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        powterm = np.power(k / kc, p)

        T = 1.0 / (1.0 + powterm)

    # Fix the zero-mode explicitly for numerical stability.

    if order < 0:
        T[k == 0] = 0.0

    else:
        T[k == 0] = 1.0

    sp = np.fft.fftshift(np.fft.fft2(a))

    out = np.fft.ifft2(np.fft.ifftshift(sp * T)).real

    return out


def corrx(
    x: np.ndarray,
    y: np.ndarray | None = None,
    *,
    half: bool = False,
    nan_as_zero: bool = True,
) -> np.ndarray:
    """Vector correlation (PIVMAT-compatible).



    This ports the behavior of PIVMAT's ``corrx.m``. Zero-padding is used

    outside the signal support, and each lag is normalized by the number of

    non-zero products (so missing data encoded as zeros does not bias the

    result).



    Parameters

    ----------

    x, y:

        1D vectors. If ``y`` is None, autocorrelation is computed.

    half:

        If True, return only non-negative lags (including zero-lag).

    nan_as_zero:

        If True, NaNs are treated as missing data and replaced by 0.



    Returns

    -------

    numpy.ndarray

        Correlation vector of length ``2*N-1`` (or ``N`` if ``half=True``).

    """

    x_arr = np.asarray(x)

    if x_arr.ndim != 1:
        x_arr = x_arr.reshape(-1)

    y_arr = x_arr if y is None else np.asarray(y)

    if y_arr.ndim != 1:
        y_arr = y_arr.reshape(-1)

    if x_arr.shape[0] != y_arr.shape[0]:
        raise ValueError("Vectors lengths must agree.")

    x_arr = x_arr.astype(float, copy=False)

    y_arr = y_arr.astype(float, copy=False)

    if nan_as_zero:
        x_arr = np.nan_to_num(x_arr, nan=0.0)

        y_arr = np.nan_to_num(y_arr, nan=0.0)

    n = int(x_arr.shape[0])

    if n == 0:
        return np.array([], dtype=float)

    y_pad = np.concatenate(
        [np.zeros(n - 1, dtype=float), y_arr, np.zeros(n - 1, dtype=float)]
    )

    c = np.zeros(2 * n - 1, dtype=float)

    # MATLAB: for i=(-n+1):(n-1)

    # Python: i in [-(n-1), ..., (n-1)]

    for i in range(-(n - 1), n):
        start = n - i - 1

        stop = 2 * n - i - 1

        segment = y_pad[start:stop]

        prod = x_arr * segment

        weight = int(np.count_nonzero(prod))

        if weight == 0:
            weight = 1

        c[(n - 1) + i] = float(np.sum(prod) / weight)

    if half:
        c = c[(n - 1) :]

    return c


def _sel_coord_range(ds: xr.Dataset, coord: str, lo: float, hi: float) -> xr.Dataset:

    if coord not in ds.coords:
        raise ValueError(f"Dataset is missing coordinate '{coord}'")

    vals = np.asarray(ds[coord].values, dtype=float)

    if vals.size == 0:
        return ds

    if vals.size == 1:
        return ds

    increasing = bool(vals[1] >= vals[0])

    a = float(lo)

    b = float(hi)

    if increasing:
        return ds.sel({coord: slice(min(a, b), max(a, b))})

    return ds.sel({coord: slice(max(a, b), min(a, b))})


def probef(
    ds: xr.Dataset,
    x0,
    y0,
    *,
    variables: list[str] | None = None,
    method: str = "linear",
) -> xr.Dataset:
    """Record the time evolution of probe point(s) in a dataset (PIVMAT-inspired).



    This samples one or more variables at one or more probe points (x0, y0)

    using xarray's interpolation along the spatial coordinates.



    Parameters

    ----------

    ds:

        Input dataset with spatial coordinates ``x`` and ``y``.

    x0, y0:

        Probe coordinates in physical units. Scalars or 1D arrays of equal length.

    variables:

        Variables to sample. If None, defaults to ``['u','v']`` when present,

        otherwise tries ``['w']``.

    method:

        Interpolation method, passed to ``DataArray.interp`` (e.g. 'linear', 'nearest').



    Returns

    -------

    xarray.Dataset

        Dataset of sampled time series. If multiple probe points are given,

        the result has a ``probe`` dimension.

    """

    if "x" not in ds.coords or "y" not in ds.coords:
        raise ValueError("probef requires coordinates 'x' and 'y'")

    if variables is None:
        if "u" in ds and "v" in ds:
            variables = ["u", "v"]

        elif "w" in ds:
            variables = ["w"]

        else:
            # Fall back to first data_var if any.

            if not ds.data_vars:
                raise ValueError("probef: dataset has no data variables")

            variables = [next(iter(ds.data_vars))]

    variables = list(variables)

    for name in variables:
        if name not in ds:
            raise KeyError(f"Variable '{name}' not found in dataset")

    x_arr = np.asarray(x0, dtype=float)

    y_arr = np.asarray(y0, dtype=float)

    if x_arr.ndim == 0 and y_arr.ndim == 0:
        # Single probe point

        x_da: xr.DataArray | float = float(x_arr)

        y_da: xr.DataArray | float = float(y_arr)

        probe_coord = None

    else:
        x_arr = np.atleast_1d(x_arr).astype(float)

        y_arr = np.atleast_1d(y_arr).astype(float)

        if x_arr.shape != y_arr.shape:
            raise ValueError("x0 and y0 must have the same shape")

        probe = np.arange(int(x_arr.size), dtype=int)

        x_da = xr.DataArray(x_arr.reshape(-1), dims=("probe",), coords={"probe": probe})

        y_da = xr.DataArray(y_arr.reshape(-1), dims=("probe",), coords={"probe": probe})

        probe_coord = probe

    out_vars: dict[str, xr.DataArray] = {}

    for name in variables:
        da = ds[name]

        if "x" not in da.dims or "y" not in da.dims:
            raise ValueError(f"Variable '{name}' must have dims including 'x' and 'y'")

        sampled = da.interp(x=x_da, y=y_da, method=method)

        out_vars[name] = sampled

    out = xr.Dataset(out_vars)

    if probe_coord is not None:
        out = out.assign_coords(
            x_probe=("probe", np.asarray(x_arr.reshape(-1), dtype=float)),
            y_probe=("probe", np.asarray(y_arr.reshape(-1), dtype=float)),
        )

    out.attrs = dict(ds.attrs)

    return out


def probeaverf(
    ds: xr.Dataset,
    rect,
    *,
    variables: list[str] | None = None,
    skipna: bool = True,
) -> xr.Dataset:
    """Time series averaged over a rectangular area (PIVMAT-inspired).



    Parameters

    ----------

    ds:

        Input dataset with spatial coordinates ``x`` and ``y``.

    rect:

        Rectangle as ``[x1, y1, x2, y2]`` in physical units.

    variables:

        Variables to average. If None, defaults to ``['u','v']`` when present,

        otherwise tries ``['w']``.

    skipna:

        If True (default), NaNs are ignored in the mean.



    Returns

    -------

    xarray.Dataset

        Dataset containing the spatially averaged time series.

    """

    if rect is None or not hasattr(rect, "__len__") or len(rect) != 4:
        raise ValueError("rect must be [x1, y1, x2, y2]")

    if variables is None:
        if "u" in ds and "v" in ds:
            variables = ["u", "v"]

        elif "w" in ds:
            variables = ["w"]

        else:
            if not ds.data_vars:
                raise ValueError("probeaverf: dataset has no data variables")

            variables = [next(iter(ds.data_vars))]

    variables = list(variables)

    for name in variables:
        if name not in ds:
            raise KeyError(f"Variable '{name}' not found in dataset")

    x1, y1, x2, y2 = [float(v) for v in rect]

    sub = _sel_coord_range(ds, "x", x1, x2)

    sub = _sel_coord_range(sub, "y", y1, y2)

    out_vars: dict[str, xr.DataArray] = {}

    for name in variables:
        da = sub[name]

        if "x" not in da.dims or "y" not in da.dims:
            raise ValueError(f"Variable '{name}' must have dims including 'x' and 'y'")

        out_vars[name] = da.mean(dim=("y", "x"), skipna=bool(skipna))

    out = xr.Dataset(out_vars)

    out.attrs = dict(ds.attrs)

    return out


def spatiotempf(
    ds: xr.Dataset,
    X,
    Y,
    *,
    var: str = "w",
    n: int | None = None,
    method: str = "linear",
) -> xr.Dataset:
    """Spatio-temporal diagram along one (or more) line segments (PIVMAT-inspired).



    This samples a scalar field along line segment(s) defined by endpoints

    ``(X[i,0], Y[i,0]) -> (X[i,1], Y[i,1])`` and returns the sampled values

    as a function of time and curvilinear coordinate.



    Parameters

    ----------

    ds:

        Input dataset with coordinates ``x`` and ``y``.

    X, Y:

        Endpoints in physical units.



        - Single line: ``X=[x0,x1]``, ``Y=[y0,y1]``.

        - Multiple lines: ``X=[[x0,x1],[...]]``, ``Y=[[y0,y1],[...]]``.

    var:

        Scalar variable name to sample.

    n:

        Number of sample points along each line. If None, a heuristic based on

        grid spacing is used.

    method:

        Interpolation method for ``DataArray.interp``.



    Returns

    -------

    xarray.Dataset

        Dataset with variable ``st``.



        - dims: ``('t','s')`` for a single line, or ``('line','t','s')`` for multiple.

        - coords: ``s`` is the distance along the line (same units as x/y).

          ``x_line`` and ``y_line`` give the sampled coordinates along the line.

    """

    if "x" not in ds.coords or "y" not in ds.coords:
        raise ValueError("spatiotempf requires coordinates 'x' and 'y'")

    if var not in ds:
        raise KeyError(f"Variable '{var}' not found in dataset")

    da = ds[var]

    if "x" not in da.dims or "y" not in da.dims:
        raise ValueError(f"Variable '{var}' must have dims including 'x' and 'y'")

    if "t" not in da.dims:
        raise ValueError("spatiotempf requires a time dimension 't'")

    X_arr = np.asarray(X, dtype=float)

    Y_arr = np.asarray(Y, dtype=float)

    # Normalize to (nlines, 2)

    if X_arr.ndim == 1:
        if X_arr.size != 2 or Y_arr.ndim != 1 or Y_arr.size != 2:
            raise ValueError("For a single line, X and Y must be length-2 sequences")

        X_arr = X_arr.reshape(1, 2)

        Y_arr = Y_arr.reshape(1, 2)

    else:
        if (
            X_arr.ndim != 2
            or Y_arr.ndim != 2
            or X_arr.shape != Y_arr.shape
            or X_arr.shape[1] != 2
        ):
            raise ValueError("For multiple lines, X and Y must be shaped (nlines, 2)")

    # Heuristic for n based on average grid spacing

    if n is None:
        xvals = np.asarray(ds["x"].values, dtype=float)

        yvals = np.asarray(ds["y"].values, dtype=float)

        dx = float(np.nanmedian(np.abs(np.diff(xvals)))) if xvals.size >= 2 else 1.0

        dy = float(np.nanmedian(np.abs(np.diff(yvals)))) if yvals.size >= 2 else 1.0

        d = float(np.nanmin([dx, dy])) if np.isfinite(dx) and np.isfinite(dy) else 1.0

        if not np.isfinite(d) or d <= 0:
            d = 1.0

        lengths = np.sqrt(
            (X_arr[:, 1] - X_arr[:, 0]) ** 2 + (Y_arr[:, 1] - Y_arr[:, 0]) ** 2
        )

        maxlen = float(np.nanmax(lengths)) if lengths.size else 0.0

        n = int(max(2, min(4096, np.ceil(maxlen / d) + 1)))

    else:
        n = int(n)

        if n < 2:
            raise ValueError("n must be >= 2")

    s = np.linspace(0.0, 1.0, n, dtype=float)

    # We keep a normalized s in [0,1] as the dimension for robust concatenation.

    # Physical distance along the line is provided as coordinate ``s_phys``.

    line_lengths = np.sqrt(
        (X_arr[:, 1] - X_arr[:, 0]) ** 2 + (Y_arr[:, 1] - Y_arr[:, 0]) ** 2
    )

    line_lengths = np.asarray(line_lengths, dtype=float)

    out_list: list[xr.DataArray] = []

    for i in range(int(X_arr.shape[0])):
        x_line = X_arr[i, 0] + s * (X_arr[i, 1] - X_arr[i, 0])

        y_line = Y_arr[i, 0] + s * (Y_arr[i, 1] - Y_arr[i, 0])

        x_da = xr.DataArray(x_line, dims=("s",), coords={"s": s})

        y_da = xr.DataArray(y_line, dims=("s",), coords={"s": s})

        sampled = da.interp(x=x_da, y=y_da, method=method)

        # sampled dims: (t, s) plus any others (but var should be scalar).

        sampled = sampled.transpose("t", "s", ...)

        sampled = sampled.assign_coords(
            x_line=("s", np.asarray(x_line, dtype=float)),
            y_line=("s", np.asarray(y_line, dtype=float)),
            s_phys=("s", np.asarray(s * float(line_lengths[i]), dtype=float)),
        )

        out_list.append(sampled)

    if len(out_list) == 1:
        st = out_list[0]

        # For single-line case, promote s_phys to be the primary coordinate values

        # while keeping the dimension name 's'.

        st = st.assign_coords(s=np.asarray(st["s_phys"].values, dtype=float))

        st.name = "st"

        out = xr.Dataset({"st": st})

        out.attrs = dict(ds.attrs)

        return out

    st_all = xr.concat(out_list, dim="line")

    st_all = st_all.assign_coords(line=np.arange(st_all.sizes["line"], dtype=int))

    st_all.name = "st"

    out = xr.Dataset({"st": st_all})

    out.attrs = dict(ds.attrs)

    return out


def tempcorrf(
    ds: xr.Dataset,
    *,
    variables: list[str] | None = None,
    opt: str = "",
    normalize: bool = False,
) -> xr.Dataset:
    """Temporal correlation function of vector or scalar fields (PIVMAT-inspired).



    For a scalar field ``w(t)``, computes a time-lag correlation

    ``C(T) = < w(t) w(t+T) >`` where the average is taken over space and

    over time pairs.



    For a vector field, returns the sum of the correlations of each component.



    Parameters

    ----------

    ds:

        Input dataset with time dimension ``t``.

    variables:

        Variables to include. If None, defaults to ``['u','v']`` when both

        present, otherwise ``['w']`` if present.

    opt:

        If opt contains ``'0'``, zeros are included as valid values.

        Otherwise (default), zeros are treated as missing and ignored.

    normalize:

        If True, normalizes by the zero-lag value so that ``C(0)=1``.



    Returns

    -------

    xarray.Dataset

        Dataset with coords ``t`` (lag, integer) and variable ``f``.

    """

    if "t" not in ds.dims:
        raise ValueError("tempcorrf requires a time dimension 't'")

    if variables is None:
        if "u" in ds and "v" in ds:
            variables = ["u", "v"]

        elif "w" in ds:
            variables = ["w"]

        else:
            if not ds.data_vars:
                raise ValueError("tempcorrf: dataset has no data variables")

            variables = [next(iter(ds.data_vars))]

    variables = list(variables)

    for name in variables:
        if name not in ds:
            raise KeyError(f"Variable '{name}' not found in dataset")

    include_zeros = "0" in str(opt).lower()

    n = int(ds.sizes.get("t", 0) or 0)

    if n <= 0:
        raise ValueError("Empty time dimension")

    lags = np.arange(n, dtype=int)

    cor = np.zeros(n, dtype=float)

    # Compute correlation per lag, summing over variables.

    # IMPORTANT: use NumPy arrays to avoid xarray coordinate alignment when

    # multiplying time-shifted views (isel preserves time coordinates).

    for k in range(n):
        num_total = 0.0

        den_total = 0.0

        for name in variables:
            da = ds[name]

            a0 = np.asarray(da.isel(t=slice(0, n - k)).data, dtype=float)

            a1 = np.asarray(da.isel(t=slice(k, n)).data, dtype=float)

            finite = np.isfinite(a0) & np.isfinite(a1)

            if not include_zeros:
                finite &= (a0 != 0.0) & (a1 != 0.0)

            prod = a0 * a1

            num = float(np.nansum(np.where(finite, prod, np.nan)))

            den = float(np.sum(finite))

            num_total += num

            den_total += den

        cor[k] = (num_total / den_total) if den_total > 0 else np.nan

    if normalize:
        c0 = cor[0]

        if np.isfinite(c0) and c0 != 0.0:
            cor = cor / c0

        else:
            cor = cor * np.nan

    out = xr.Dataset(
        {
            "f": ("t", cor),
        },
        coords={"t": lags.astype(float)},
    )

    out["t"].attrs["long_name"] = "time lag"

    out.attrs = dict(ds.attrs)

    return out


def corrm(
    x: xr.DataArray | np.ndarray,
    dim: int | str = 1,
    *,
    half: bool = False,
    nan_as_zero: bool = True,
    lag_dim: str = "lag",
) -> xr.DataArray | np.ndarray:
    """Matrix correlation along one dimension (PIVMAT-compatible).



    For a 2D matrix shaped (M, N):

    - ``dim=1`` correlates each column vector -> output shape (2*M-1, N)

    - ``dim=2`` correlates each row vector    -> output shape (M, 2*N-1)



    For xarray objects, ``dim`` may be a dimension name and the function

    generalizes to N-D by correlating along that dimension.

    """

    if isinstance(x, xr.DataArray):
        if isinstance(dim, int):
            if dim not in (1, 2):
                raise ValueError("For xarray inputs, dim as int must be 1 or 2.")

            if x.ndim < dim:
                raise ValueError(f"Input has only {x.ndim} dims; cannot use dim={dim}.")

            dim_name = x.dims[dim - 1]

        else:
            dim_name = dim

            if dim_name not in x.dims:
                raise ValueError(
                    f"Dimension '{dim_name}' not found in DataArray dims {x.dims}."
                )

        n = int(x.sizes[dim_name])

        if n == 0:
            out = xr.full_like(x.isel({dim_name: slice(0, 0)}), np.nan)

            return out

        def _corrx_1d(vec: np.ndarray) -> np.ndarray:

            return corrx(vec, half=False, nan_as_zero=nan_as_zero)

        out = xr.apply_ufunc(
            _corrx_1d,
            x,
            input_core_dims=[[dim_name]],
            output_core_dims=[[lag_dim]],
            vectorize=True,
            dask="parallelized",
            output_dtypes=[float],
        )

        # Put the lag dimension where the original dim was.

        dim_index = list(x.dims).index(dim_name)

        desired_order = list(x.dims)

        desired_order[dim_index] = lag_dim

        out = out.transpose(*desired_order)

        lag = np.arange(-(n - 1), n, dtype=int)

        out = out.assign_coords({lag_dim: lag})

        if half:
            out = out.sel({lag_dim: slice(0, None)})

        return out

    # NumPy path (expects 2D for PIVMAT-like behavior)

    arr = np.asarray(x)

    if arr.ndim != 2:
        raise ValueError(
            "NumPy corrm expects a 2D array; for N-D use xarray DataArray."
        )

    m, n = arr.shape

    if dim == 2:
        c = np.zeros((m, 2 * n - 1), dtype=float)

        for i in range(m):
            c[i, :] = corrx(arr[i, :], half=False, nan_as_zero=nan_as_zero)

        if half:
            c = c[:, (n - 1) :]

        return c

    if dim == 1:
        c = np.zeros((2 * m - 1, n), dtype=float)

        for j in range(n):
            c[:, j] = corrx(arr[:, j], half=False, nan_as_zero=nan_as_zero)

        if half:
            c = c[(m - 1) :, :]

        return c

    raise ValueError("dim must be 1 or 2 (NumPy inputs) or a valid xarray dim name.")


def calibrate_pixels(
    ds: xr.Dataset,
    pixels_per_mm: float,
    pair_dt_s: float,
    *,
    pixels_per_mm_y: float | None = None,
    pixels_per_mm_w: float | None = None,
    origin_m: tuple[float, float] = (0.0, 0.0),
) -> xr.Dataset:
    """Convert pixel coordinates and displacements to metres and m/s."""
    scale_y = pixels_per_mm if pixels_per_mm_y is None else pixels_per_mm_y
    scales = {"x": pixels_per_mm, "y": scale_y}
    x_offset, y_offset = origin_m
    if not np.isfinite([x_offset, y_offset]).all():
        raise ValueError("origin_m must contain finite offsets in metres")
    displacement_scales = {"u": pixels_per_mm, "v": scale_y}
    w_attrs = ds.w.attrs if "w" in ds.data_vars else {}
    w_name = w_attrs.get("standard_name")
    w_units = str(w_attrs.get("units", "")).strip().lower()
    w_is_displacement = "displacement" in str(w_attrs.get("long_name", "")).casefold()
    if w_name is None:
        w_is_displacement |= w_units.endswith(("/pair", "/dt", "/frame"))
    if pixels_per_mm_w is not None:
        if "w" not in ds.data_vars:
            raise ValueError("pixels_per_mm_w requires a w displacement")
        if w_name not in (None, STANDARD_NAMES["w"], "w_displacement"):
            raise ValueError("w must represent an out-of-plane displacement")
        displacement_scales["w"] = pixels_per_mm_w
    elif w_name in (STANDARD_NAMES["w"], "w_displacement") or w_is_displacement:
        raise ValueError("Supply pixels_per_mm_w for the stereo component")

    calibration = [pair_dt_s, *scales.values(), *displacement_scales.values()]
    if not np.isfinite(calibration).all() or min(calibration) <= 0:
        raise ValueError("Pixel scales and pair_dt_s must be finite and positive")

    legacy_units = ds.attrs.get("units")
    if isinstance(legacy_units, np.ndarray):
        legacy_units = legacy_units.tolist()
    has_legacy_units = (
        isinstance(legacy_units, (tuple, list))
        and len(legacy_units) == 4
        and all(isinstance(unit, str) and unit.strip() for unit in legacy_units)
    )
    fallback = {}
    if has_legacy_units:
        fallback = dict(zip(("x", "y", "u", "v"), legacy_units, strict=True))
    pixel_units = {"pix", "px", "pixel", "pixels"}
    for key in scales:
        if key not in ds.coords or ds[key].dims != (key,):
            raise ValueError(f"Expected a one-dimensional {key} coordinate")
        if str(ds[key].attrs.get("units", fallback.get(key, ""))).strip().lower() not in pixel_units:
            raise ValueError(f"{key} must be in pixels")
    for key in displacement_scales:
        if key not in ds.data_vars:
            raise ValueError(f"Expected a {key} displacement variable")
        units = str(ds[key].attrs.get("units", fallback.get(key, ""))).lower()
        numerator, _, denominator = units.partition("/")
        if numerator.strip() not in pixel_units or denominator.strip() not in {
            "",
            "pair",
            "frame",
            "dt",
        }:
            raise ValueError(f"{key} must be a displacement in pixels per pair")

    out = ds.copy(deep=False)
    for key, scale in displacement_scales.items():
        calibrated = ds[key] / (1000 * scale * pair_dt_s)
        axis = {"u": "X", "v": "Y", "w": "Out-of-plane"}[key]
        out[key] = calibrated.assign_attrs(
            {
                **ds[key].attrs,
                "units": "m/s",
                "standard_name": STANDARD_NAMES[key],
                "long_name": f"{axis} velocity component",
            }
        )
    for key, offset in zip(scales, (x_offset, y_offset), strict=True):
        calibrated = ds[key] / (1000 * scales[key]) + offset
        out = out.assign_coords(
            {key: calibrated.assign_attrs({**ds[key].attrs, "units": "m"})}
        )
    if has_legacy_units:
        out.attrs["units"] = ["m", "m", "m/s", "m/s"]
    return out



def _corrf_scales(
    r: np.ndarray,
    f: np.ndarray,
    *,
    nowarning: bool = False,
) -> dict[str, float]:
    """Compute integral scales and crossover radii for a 1D correlation curve.



    This follows the PIVMAT `corrf.m` convention:

    - isinf integrates from r=0 to r=r_max using a simple Riemann sum.

    - r0/r1/r2/r5 are the first crossover radii for thresholds 0, 0.1, 0.2, 0.5

      (linearly interpolated between samples).

    - is0/is1/is2/is5 integrate from r=0 up to the first index where the

      threshold is crossed (inclusive), normalized by f(0).

    """

    r = np.asarray(r, dtype=float)

    f = np.asarray(f, dtype=float)

    if r.ndim != 1 or f.ndim != 1 or r.shape[0] != f.shape[0]:
        raise ValueError("r and f must be 1D arrays of equal length")

    if r.shape[0] == 0:
        nan = float("nan")

        return {
            "isinf": nan,
            "r0": nan,
            "is0": nan,
            "r1": nan,
            "is1": nan,
            "r2": nan,
            "is2": nan,
            "r5": nan,
            "is5": nan,
        }

    f0 = float(f[0])

    if not np.isfinite(f0) or f0 == 0.0:
        nan = float("nan")

        return {
            "isinf": nan,
            "r0": nan,
            "is0": nan,
            "r1": nan,
            "is1": nan,
            "r2": nan,
            "is2": nan,
            "r5": nan,
            "is5": nan,
        }

    if r.shape[0] >= 2:
        dr = float(r[1] - r[0])

    else:
        dr = 1.0

    def _first_crossing(target: float, *, use_normalized: bool) -> tuple[float, float]:

        if use_normalized:
            series = f / f0

            thr = target

        else:
            series = f

            thr = target

        idx = np.where(series <= thr)[0]

        if idx.size == 0:
            if not nowarning:
                warnings.warn(
                    f"Correlation function does not cross threshold {target}.",
                    UserWarning,
                    stacklevel=2,
                )

            return float("nan"), float("nan")

        k = int(idx[0])

        if k == 0:
            return float(r[0]), 0.0

        # Linear interpolation (PIVMAT-style): use samples k-1 and k.

        r0_ = float(r[k])

        r1_ = float(r[k - 1])

        f0_ = float(series[k])

        f1_ = float(series[k - 1])

        denom = f0_ - f1_

        if denom == 0.0:
            rt = r0_

        else:
            rt = r0_ + (thr - f0_) * ((r0_ - r1_) / denom)

        # Integral scale: sum up to index k (inclusive), normalized.

        is_t = float(np.sum(f[: (k + 1)] / f0) * dr)

        return float(rt), float(is_t)

    isinf = float(np.sum(f / f0) * dr)

    r0, is0 = _first_crossing(0.0, use_normalized=False)

    r1, is1 = _first_crossing(0.1, use_normalized=True)

    r2, is2 = _first_crossing(0.2, use_normalized=True)

    r5, is5 = _first_crossing(0.5, use_normalized=True)

    return {
        "isinf": isinf,
        "r0": r0,
        "is0": is0,
        "r1": r1,
        "is1": is1,
        "r2": r2,
        "is2": is2,
        "r5": r5,
        "is5": is5,
    }


def corrf(
    x: xr.DataArray,
    dim: int | str = "x",
    *,
    normalize: bool = False,
    nan_as_zero: bool = True,
    nowarning: bool = False,
    r_dim: str = "r",
) -> xr.Dataset:
    """Spatial correlation function and integral scales (PIVMAT-inspired).



    This is a Python/xarray equivalent of PIVMAT's ``corrf.m`` for a scalar field.



    The correlation along a direction is defined (conceptually) as:

    f(r) = < F(x,y) F(x+r,y) >

    where <..> denotes spatial averaging over the orthogonal

    direction and ensemble averaging over any remaining dimensions (e.g. time).



    Parameters

    ----------

    x:

        Scalar field as an ``xarray.DataArray`` (typically with dims including

        ``'x'`` and ``'y'``, and optionally ``'t'``).

    dim:

        Direction of separation: ``'x'``/``'y'`` (recommended) or MATLAB-like

        ``1``/``2``.

    normalize:

        If True, normalize the correlation so that ``f(0)=1``.

    nan_as_zero:

        If True, treat NaNs as missing data and replace by 0 before correlating.

        (Missing values encoded as 0 are handled by the PIVMAT-style weighting in

        ``corrx``/``corrm``.)

    nowarning:

        If True, suppress warnings when crossover radii are undefined.

    r_dim:

        Name of the separation-length coordinate in the returned Dataset.



    Returns

    -------

    xarray.Dataset

        Dataset with 1D variable ``f`` over coordinate ``r`` and scalar

        variables ``isinf, r0, is0, r1, is1, r2, is2, r5, is5``.

    """

    if not isinstance(x, xr.DataArray):
        raise TypeError("corrf expects an xarray.DataArray")

    # Resolve the dimension name for coordinate spacing.

    if isinstance(dim, str):
        dim_name = dim

        if dim_name in ("x", "y") and dim_name not in x.dims:
            # Allow 'x'/'y' mapping only if present; otherwise let corrm raise.

            pass

    else:
        if dim not in (1, 2):
            raise ValueError("dim must be 'x', 'y', 1 or 2")

        if x.ndim < dim:
            raise ValueError(f"Input has only {x.ndim} dims; cannot use dim={dim}.")

        dim_name = x.dims[dim - 1]

    c = corrm(x, dim=dim, half=True, nan_as_zero=nan_as_zero, lag_dim="lag")

    # Average over all dimensions except lag.

    mean_dims = [d for d in c.dims if d != "lag"]

    f_da = c.mean(dim=mean_dims, skipna=True)

    # Separation length: lag index (0..N-1) times grid spacing.

    if dim_name in x.coords and x.sizes.get(dim_name, 0) >= 2:
        coord = x[dim_name].values

        diffs = np.diff(coord.astype(float))

        dr = float(np.abs(diffs[0])) if diffs.size else 1.0

        if diffs.size and not np.allclose(diffs, diffs[0]) and not nowarning:
            warnings.warn(
                f"Non-uniform spacing detected along '{dim_name}'; using first step for dr.",
                UserWarning,
                stacklevel=2,
            )

    else:
        dr = 1.0

    lag = f_da["lag"].values.astype(float)

    r = lag * dr

    f = f_da.values.astype(float)

    if normalize and f.size and f[0] != 0.0:
        f = f / float(f[0])

    scales = _corrf_scales(r, f, nowarning=nowarning)

    out = xr.Dataset(coords={r_dim: r})

    out["f"] = (r_dim, f)

    for k, v in scales.items():
        out[k] = xr.DataArray(v)

    out.attrs["dim"] = str(dim)

    out.attrs["dr"] = float(dr)

    out.attrs["normalized"] = bool(normalize)

    out.attrs["variable"] = str(x.name) if x.name is not None else ""

    return out


def gradientf(scalar: xr.DataArray) -> xr.Dataset:
    """Gradient of a scalar field (PIVMAT-inspired).



    This is a Python/xarray equivalent of PIVMAT's ``gradientf.m``.



    Parameters

    ----------

    scalar:

        Scalar field as an ``xarray.DataArray`` with dims including ``x`` and ``y``.

        A time dimension (typically ``t``) is allowed and is preserved.



    Returns

    -------

    xarray.Dataset

        Dataset with variables ``u`` and ``v`` containing the partial derivatives

        ``d(scalar)/dx`` and ``d(scalar)/dy``.



    Notes

    -----

    - Coordinates are taken from the input DataArray.

    - Units are propagated if both the scalar and coordinate units are available.

    """

    if not isinstance(scalar, xr.DataArray):
        raise TypeError("gradientf expects an xarray.DataArray")

    if "x" not in scalar.dims or "y" not in scalar.dims:
        raise ValueError("gradientf requires dims 'x' and 'y'")

    gx = scalar.differentiate("x")

    gy = scalar.differentiate("y")

    out = xr.Dataset({"u": gx, "v": gy})

    # Best-effort metadata propagation.

    w_units = str(scalar.attrs.get("units", ""))

    x_units = str(getattr(scalar.coords.get("x", None), "attrs", {}).get("units", ""))

    y_units = str(getattr(scalar.coords.get("y", None), "attrs", {}).get("units", ""))

    name = scalar.name or "scalar"

    out["u"].attrs = dict(gx.attrs)

    out["v"].attrs = dict(gy.attrs)

    out["u"].attrs.setdefault("long_name", f"d/dx({name})")

    out["v"].attrs.setdefault("long_name", f"d/dy({name})")

    if w_units and x_units:
        out["u"].attrs["units"] = f"{w_units}/{x_units}"

    if w_units and y_units:
        out["v"].attrs["units"] = f"{w_units}/{y_units}"

    return out


def _hist_counts(values: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """Histogram counts using bin centers (MATLAB hist-like behavior)."""

    c = np.asarray(centers, dtype=float).ravel()

    if c.size == 0:
        return np.asarray([], dtype=int)

    v = np.asarray(values, dtype=float).ravel()

    v = v[np.isfinite(v)]

    if v.size == 0:
        return np.zeros(c.size, dtype=int)

    # Use midpoints between centers as bin edges, with infinite end caps.

    mids = 0.5 * (c[:-1] + c[1:])

    edges = np.concatenate(([-np.inf], mids, [np.inf]))

    h, _ = np.histogram(v, bins=edges)

    return np.asarray(h, dtype=int)


def histf(
    scalar: xr.DataArray,
    bin: np.ndarray | None = None,
    opt: str = "",
) -> xr.Dataset:
    """Histogram of a scalar field (PIVMAT-inspired).



    This is a Python/xarray equivalent of PIVMAT's ``histf.m`` for scalar

    fields. Values are stacked over all dimensions.



    Parameters

    ----------

    scalar:

        Scalar field as an ``xarray.DataArray``.

    bin:

        Optional 1D array of bin centers. If not provided, a default binning is

        estimated from the mean and standard deviation of the first frame

        (if a ``t`` dimension exists) or from the full field otherwise.

    opt:

        Option string. If it contains ``'0'``, zero values are included.



    Returns

    -------

    xarray.Dataset

        Dataset with coordinate ``bin`` and variable ``h``.

    """

    if not isinstance(scalar, xr.DataArray):
        raise TypeError("histf expects an xarray.DataArray")

    include_zeros = "0" in str(opt)

    da0 = scalar

    if "t" in scalar.dims:
        try:
            da0 = scalar.isel(t=0)

        except (IndexError, ValueError):
            da0 = scalar

    ref = np.asarray(da0.values, dtype=float).ravel()

    ref = ref[np.isfinite(ref)]

    if not include_zeros:
        ref = ref[ref != 0]

    if bin is None:
        if ref.size == 0:
            centers = np.linspace(-1.0, 1.0, 200)

        else:
            mean = float(np.mean(ref))

            std = float(np.std(ref))

            if not np.isfinite(std) or std == 0.0:
                std = 1.0

            if mean < std:
                centers = np.linspace(-20.0 * std, 20.0 * std, 200)

            else:
                centers = np.linspace(mean - 20.0 * std, mean + 20.0 * std, 200)

    else:
        centers = np.asarray(bin, dtype=float).ravel()

    vals = np.asarray(scalar.values, dtype=float).ravel()

    vals = vals[np.isfinite(vals)]

    if not include_zeros:
        vals = vals[vals != 0]

    h = _hist_counts(vals, centers)

    out = xr.Dataset({"h": ("bin", h)}, coords={"bin": centers})

    out["h"].attrs["long_name"] = "histogram"

    return out


def meannz(
    x: xr.DataArray | np.ndarray,
    dim: int | str | None = None,
    *,
    keep_attrs: bool = True,
) -> xr.DataArray | np.ndarray:
    """Mean of nonzero elements (PIVMAT-compatible).



    Matches the intent of PIVMAT's ``meannz.m``: normalize by the number of

    nonzero samples instead of the total number of samples.



    Notes

    -----

    - For xarray inputs, zeros are excluded but NaNs are skipped.

    - Where a reduction slice has no nonzero samples, the result is 0.

    """

    if isinstance(x, xr.DataArray):
        if dim is None:
            # First non-singleton dimension (Matlab-like).

            dim_name = next((d for d in x.dims if x.sizes[d] != 1), x.dims[0])

        elif isinstance(dim, int):
            dim_name = x.dims[int(dim)]

        else:
            dim_name = dim

        nz = x.where(x != 0)

        summed = nz.sum(dim=dim_name, skipna=True)

        count = (x != 0).sum(dim=dim_name)

        out = summed / count.where(count != 0)

        out = out.fillna(0.0)

        if keep_attrs:
            out.attrs = dict(x.attrs)

        return out

    arr = np.asarray(x)

    if dim is None:
        dim = next((i for i, s in enumerate(arr.shape) if s != 1), 0)

    if not isinstance(dim, int):
        raise TypeError("For NumPy inputs, dim must be an int or None.")

    arr_f = arr.astype(float, copy=False)

    mask = arr_f != 0

    summed = np.sum(np.where(mask, arr_f, 0.0), axis=dim)

    count = np.sum(mask, axis=dim)

    out = np.divide(
        summed, count, out=np.zeros_like(summed, dtype=float), where=(count != 0)
    )

    out = np.nan_to_num(out, nan=0.0)

    return out


def interpolat_zeros_2d(
    m: xr.DataArray | np.ndarray,
    *,
    fill: bool = False,
    max_iter: int | None = None,
    nan_as_zero: bool = True,
) -> xr.DataArray | np.ndarray:
    """Interpolate zeros in a 2D field using 4-neighbor averaging.



    This mirrors the behavior of PIVMAT's legacy ``interpolat.m``:

    - Replaces zero entries by the mean of their nonzero 4-neighbors.

    - If ``fill=True``, repeats until no zeros remain (or ``max_iter``).



    Parameters

    ----------

    m:

        2D array (or xarray DataArray with at least two dims).

    fill:

        Iterate until no zeros remain.

    max_iter:

        Optional hard stop for iterations (recommended when fill=True).

    nan_as_zero:

        If True, NaNs are treated as 0 (missing/invalid).

    """

    def _interp_pass(a2: np.ndarray) -> np.ndarray:

        if _nd_convolve is None:
            raise ImportError("scipy is required for interpolat_zeros_2d")

        a2 = a2.astype(float, copy=True)

        if nan_as_zero:
            a2 = np.nan_to_num(a2, nan=0.0)

        zero_mask = a2 == 0

        if not np.any(zero_mask):
            return a2

        kernel = np.array(
            [
                [0.0, 1.0, 0.0],
                [1.0, 0.0, 1.0],
                [0.0, 1.0, 0.0],
            ],
            dtype=float,
        )

        nonzero = (~zero_mask).astype(float)

        neigh_sum = _nd_convolve(a2, kernel, mode="nearest")

        neigh_cnt = _nd_convolve(nonzero, kernel, mode="nearest")

        # Only update zeros where at least one nonzero neighbor exists.

        update = zero_mask & (neigh_cnt > 0)

        a2[update] = neigh_sum[update] / neigh_cnt[update]

        return a2

    if isinstance(m, xr.DataArray):
        if m.ndim < 2:
            raise ValueError("interpolat_zeros_2d requires at least 2D input")

        y_dim, x_dim = m.dims[0], m.dims[1]

        def _core(arr2: np.ndarray) -> np.ndarray:

            out = arr2

            it = 0

            while True:
                new = _interp_pass(out)

                it += 1

                if not fill:
                    return new

                if not np.any(new == 0):
                    return new

                if max_iter is not None and it >= int(max_iter):
                    return new

                if np.array_equal(new, out):
                    return new

                out = new

        out = xr.apply_ufunc(
            _core,
            m,
            input_core_dims=[[y_dim, x_dim]],
            output_core_dims=[[y_dim, x_dim]],
            vectorize=True,
            dask="parallelized",
            output_dtypes=[float],
        )

        out = out.assign_coords({y_dim: m[y_dim], x_dim: m[x_dim]})

        out.attrs = dict(m.attrs)

        return out

    arr = np.asarray(m)

    if arr.ndim != 2:
        raise ValueError("interpolat_zeros_2d expects a 2D NumPy array")

    out = arr.astype(float, copy=True)

    it = 0

    while True:
        new = _interp_pass(out)

        it += 1

        if not fill:
            return new

        if not np.any(new == 0):
            return new

        if max_iter is not None and it >= int(max_iter):
            return new

        if np.array_equal(new, out):
            return new

        out = new


def inpaint_missing_2d(
    a2: ArrayLike,
    *,
    method: int = 0,
    missing: str = "0nan",
) -> np.ndarray:
    """Inpaint missing values in a 2D array (PIVMAT ``interpf``-style).



    Missing values are defined as NaNs and/or zeros.



    Parameters

    ----------

    a2:

        2D array.

    method:

        Integer method selector (PIVMAT-inspired):



        - ``0``: Laplacian (harmonic) inpainting via sparse linear solve.

        - ``1``: Nearest-neighbor fill (fast, robust).

        - ``2``: Linear interpolation via ``scipy.interpolate.griddata``.

    missing:

        Missing-value definition:

        - ``"0nan"`` (default): treat both ``0`` and ``NaN`` as missing.

        - ``"nan"``: treat only NaNs as missing.

        - ``"0"``: treat only zeros as missing.



    Returns

    -------

    numpy.ndarray

        Filled array (float).

    """

    a = np.asarray(a2, dtype=float)

    if a.ndim != 2:
        raise ValueError("inpaint_missing_2d expects a 2D array")

    missing_l = str(missing).lower()

    if missing_l not in {"0nan", "nan", "0"}:
        raise ValueError("missing must be one of: '0nan', 'nan', '0'")

    mask_nan = ~np.isfinite(a)

    mask_zero = a == 0.0

    if missing_l == "0nan":
        miss = mask_nan | mask_zero

    elif missing_l == "nan":
        miss = mask_nan

    else:
        miss = mask_zero

    if not np.any(miss):
        return a

    # If everything is missing, return zeros to match common PIV conventions.

    if np.all(miss):
        return np.zeros_like(a, dtype=float)

    m = int(method)

    if m == 1:
        # Nearest-neighbor fill via distance transform.

        try:
            from scipy.ndimage import distance_transform_edt  # type: ignore

        except Exception as exc:  # pragma: no cover
            raise ImportError(
                "method=1 requires SciPy (scipy.ndimage.distance_transform_edt)"
            ) from exc

        valid = ~miss

        # distance_transform_edt expects False for features; compute indices of nearest valid.

        _, (iy, ix) = distance_transform_edt(~valid, return_indices=True)

        out = a.copy()

        out[miss] = out[iy[miss], ix[miss]]

        out[~np.isfinite(out)] = 0.0

        return out

    if m == 2:
        try:
            from scipy.interpolate import griddata  # type: ignore

        except Exception as exc:  # pragma: no cover
            raise ImportError(
                "method=2 requires SciPy (scipy.interpolate.griddata)"
            ) from exc

        ny, nx = a.shape

        yy, xx = np.mgrid[0:ny, 0:nx]

        pts = np.column_stack([yy[~miss].ravel(), xx[~miss].ravel()])

        vals = a[~miss].ravel()

        xi = (yy[miss], xx[miss])

        out = a.copy()

        filled = griddata(pts, vals, xi, method="linear")

        # griddata returns NaN outside convex hull; fall back to nearest for those.

        if np.any(~np.isfinite(filled)):
            filled2 = griddata(pts, vals, xi, method="nearest")

            filled = np.where(np.isfinite(filled), filled, filled2)

        out[miss] = filled

        out[~np.isfinite(out)] = 0.0

        return out

    if m != 0:
        raise ValueError("Unsupported method. Supported: 0, 1, 2")

    # Method 0: solve Laplace equation on missing nodes with Dirichlet boundary on known nodes.

    try:
        from scipy.sparse import lil_matrix  # type: ignore
        from scipy.sparse.linalg import spsolve  # type: ignore

    except Exception as exc:  # pragma: no cover
        raise ImportError(
            "method=0 requires SciPy sparse (scipy.sparse, scipy.sparse.linalg)"
        ) from exc

    ny, nx = a.shape

    idx = -np.ones((ny, nx), dtype=int)

    unknown_positions = np.argwhere(miss)

    n_unknown = int(unknown_positions.shape[0])

    for k, (iy, ix) in enumerate(unknown_positions):
        idx[iy, ix] = k

    A = lil_matrix((n_unknown, n_unknown), dtype=float)

    b = np.zeros(n_unknown, dtype=float)

    # 4-neighbor Laplacian stencil; adjust at borders.

    for k, (iy, ix) in enumerate(unknown_positions):
        coeff_center = 0.0

        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            y2 = iy + dy

            x2 = ix + dx

            if y2 < 0 or y2 >= ny or x2 < 0 or x2 >= nx:
                continue

            coeff_center += 1.0

            if miss[y2, x2]:
                A[k, idx[y2, x2]] = -1.0

            else:
                b[k] += float(a[y2, x2])

        A[k, k] = float(coeff_center)

    sol = spsolve(A.tocsr(), b)

    out = a.copy()

    out[miss] = sol

    out[~np.isfinite(out)] = 0.0

    return out


def interpf(
    data: xr.Dataset,
    *,
    method: int = 0,
    variables: list[str] | None = None,
    missing: str = "0nan",
) -> xr.Dataset:
    """Interpolate missing data in a Dataset (PIVMAT ``interpf`` port).



    Missing data are values equal to 0 and/or NaN (configurable via ``missing``).

    The interpolation is applied frame-by-frame along ``t`` if present.



    Parameters

    ----------

    data:

        Input Dataset.

    method:

        See :func:`inpaint_missing_2d`.

    variables:

        Variables to process. Default: ['u','v'] if present, else ['w'] if present,

        else all data variables.

    missing:

        See :func:`inpaint_missing_2d`.



    Returns

    -------

    xarray.Dataset

        New Dataset with missing values filled.

    """

    ds = data

    if variables is None:
        if "u" in ds.data_vars and "v" in ds.data_vars:
            variables = ["u", "v"]

        elif "w" in ds.data_vars:
            variables = ["w"]

        else:
            variables = list(ds.data_vars)

    out = ds.copy(deep=True)

    for name in variables:
        if name not in out.data_vars:
            raise KeyError(f"Variable {name} not found in dataset")

        da = out[name]

        if da.ndim < 2:
            continue

        # Determine the 2D core dims (y,x) and keep remaining dims vectorized.

        y_dim, x_dim = da.dims[0], da.dims[1]

        def _core(arr2: np.ndarray) -> np.ndarray:

            return inpaint_missing_2d(arr2, method=method, missing=missing)

        filled = xr.apply_ufunc(
            _core,
            da,
            input_core_dims=[[y_dim, x_dim]],
            output_core_dims=[[y_dim, x_dim]],
            vectorize=True,
            dask="parallelized",
            output_dtypes=[float],
        )

        # apply_ufunc may reorder non-core dims; restore original dim order.

        try:
            filled = filled.transpose(*da.dims)

        except ValueError:
            pass

        filled = filled.assign_coords({y_dim: da[y_dim], x_dim: da[x_dim]})

        filled.attrs = dict(ds[name].attrs)

        out[name] = filled

    out.attrs = dict(ds.attrs)

    return out


def jpdfscal(
    s1: xr.DataArray,
    s2: xr.DataArray,
    *,
    nbin: int = 101,
) -> xr.Dataset:
    """Joint histogram ("joint PDF" in PIVMAT terminology) of two scalar fields.



    This ports the behavior of PIVMAT's ``jpdfscal``. The output is a 2D count

    matrix over symmetric bin centers spanning ``[-max(abs(s)), +max(abs(s))]``

    for each scalar.



    Parameters

    ----------

    s1, s2:

        Scalar fields as DataArrays. They must be broadcastable to the same

        shape; non-finite pairs are ignored.

    nbin:

        Number of bin centers per axis (default: 101).



    Returns

    -------

    xarray.Dataset

        Dataset with coordinates ``bin1`` and ``bin2`` and a 2D variable ``hi``

        containing counts.

    """

    if not isinstance(s1, xr.DataArray) or not isinstance(s2, xr.DataArray):
        raise TypeError("jpdfscal expects two xarray.DataArray inputs")

    n = int(nbin)

    if n < 3 or n % 2 == 0:
        # PIVMAT uses odd default (101). Odd makes the center bin land at 0.

        raise ValueError("nbin must be an odd integer >= 3")

    a1, a2 = xr.align(s1, s2, join="exact")

    v1 = np.asarray(a1.values, dtype=float).ravel()

    v2 = np.asarray(a2.values, dtype=float).ravel()

    finite = np.isfinite(v1) & np.isfinite(v2)

    v1 = v1[finite]

    v2 = v2[finite]

    if v1.size == 0:
        max1 = 0.0

    else:
        max1 = float(np.max(np.abs(v1)))

    if v2.size == 0:
        max2 = 0.0

    else:
        max2 = float(np.max(np.abs(v2)))

    bin1 = (
        np.linspace(-max1, max1, n, dtype=float)
        if max1 > 0
        else np.linspace(-1.0, 1.0, n, dtype=float)
    )

    bin2 = (
        np.linspace(-max2, max2, n, dtype=float)
        if max2 > 0
        else np.linspace(-1.0, 1.0, n, dtype=float)
    )

    rg = (n - 1) / 2.0

    def _to_index(v: np.ndarray, vmax: float) -> np.ndarray:

        if vmax <= 0.0 or not np.isfinite(vmax):
            return np.full_like(v, int(rg), dtype=int)

        idx = np.rint(rg * (1.0 + (v / vmax))).astype(int)

        return np.clip(idx, 0, n - 1)

    i1 = _to_index(v1, max1)

    i2 = _to_index(v2, max2)

    hi = np.zeros((n, n), dtype=float)

    # Vectorized 2D bincount

    flat = i1 * n + i2

    bc = np.bincount(flat, minlength=n * n)

    hi[:, :] = bc.reshape((n, n))

    ds = xr.Dataset(
        data_vars={"hi": (("bin1", "bin2"), hi)},
        coords={"bin1": ("bin1", bin1), "bin2": ("bin2", bin2)},
    )

    ds["hi"].attrs["long_name"] = "joint histogram"

    # Carry basic metadata if present.

    ds.attrs["namew1"] = str(a1.attrs.get("long_name", a1.name or "s1"))

    ds.attrs["namew2"] = str(a2.attrs.get("long_name", a2.name or "s2"))

    ds.attrs["unitw1"] = str(a1.attrs.get("units", ""))

    ds.attrs["unitw2"] = str(a2.attrs.get("units", ""))

    return ds


# -----------------------------------------------------------------------------

# PIVMAT-inspired spectral / structure-function methods

# -----------------------------------------------------------------------------


def _as_frames(obj: xr.Dataset | xr.DataArray) -> list[xr.Dataset | xr.DataArray]:
    """Normalize input into a list of 2D fields (frame-wise)."""

    if isinstance(obj, xr.Dataset) and "t" in obj.dims:
        return [obj.isel(t=i) for i in range(int(obj.sizes["t"]))]

    if isinstance(obj, xr.DataArray) and "t" in obj.dims:
        return [obj.isel(t=i) for i in range(int(obj.sizes["t"]))]

    return [obj]


def _hann(n: int) -> np.ndarray:

    # MATLAB hann(n) matches numpy.hanning(n)

    return np.hanning(int(n))


def _kx_ky_from_coords(
    x: np.ndarray, y: np.ndarray, nx: int, ny: int
) -> tuple[np.ndarray, np.ndarray]:

    dx = float(np.abs(x[1] - x[0])) if x.size >= 2 else 1.0

    dy = float(np.abs(y[1] - y[0])) if y.size >= 2 else 1.0

    nkx = nx // 2

    nky = ny // 2

    kx = np.linspace(0.0, np.pi * (1.0 - 1.0 / nkx), nkx) / dx

    ky = np.linspace(0.0, np.pi * (1.0 - 1.0 / nky), nky) / dy

    return kx, ky


def _bin_centers_to_edges(bin_centers: np.ndarray) -> np.ndarray:

    b = np.asarray(bin_centers, dtype=float)

    if b.size < 2:
        raise ValueError("bin must have at least 2 entries")

    w = float(np.abs(b[1] - b[0]))

    edges = np.concatenate([b - w / 2.0, [b[-1] + w / 2.0]])

    return edges


def _azimuthal_average_square(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Azimuthal average for a square 2D matrix around its center.



    Returns a (k_index, avg) where k_index is in mesh-index units.

    """

    a = np.asarray(mat, dtype=float)

    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError("Azimuthal average requires a square 2D array")

    n = a.shape[0]

    # radius in index space relative to center

    c = (n - 1) / 2.0

    yy, xx = np.indices((n, n), dtype=float)

    rr = np.sqrt((xx - c) ** 2 + (yy - c) ** 2)

    r_int = np.rint(rr).astype(int)

    r_max = int(n // 2)

    out = np.zeros(r_max + 1, dtype=float)

    cnt = np.zeros(r_max + 1, dtype=float)

    valid = np.isfinite(a)

    for r in range(r_max + 1):
        mask = (r_int == r) & valid

        if np.any(mask):
            out[r] = float(np.mean(a[mask]))

            cnt[r] = float(np.sum(mask))

    k = np.arange(r_max + 1, dtype=float)

    return k, out


def specf(f: xr.Dataset | xr.DataArray, *opts: str) -> xr.Dataset:
    """1D power spectrum of vector/scalar fields (PIVMAT-inspired).



    This follows PIVMAT's conventions:

    - Requires even x/y sizes (drops last row/col if odd)

    - Optional Hann apodization via the option ``'hann'``

    - Normalization such that \n\n

    $$\\int E(k)\\,dk \approx \\langle s^2 \\rangle$$



    Returns an :class:`xarray.Dataset` with coordinates ``kx`` and ``ky``.

    For vector fields, returns ``exvx, exvy, eyvx, eyvy``.

    For scalar fields, returns ``ex, ey``.

    If the field is square, also returns isotropic components ``k`` and ``e``.

    """

    use_hann = any(str(o).lower().startswith("hann") for o in opts)

    frames = _as_frames(f)

    first = frames[0]

    if isinstance(first, xr.Dataset):
        is_vector = "u" in first.data_vars and "v" in first.data_vars

    else:
        # DataArray treated as scalar

        is_vector = False

    # Extract coords and sizes

    if isinstance(first, xr.Dataset):
        x = np.asarray(first["x"].values, dtype=float)

        y = np.asarray(first["y"].values, dtype=float)

        ny = int(first.sizes["y"])

        nx = int(first.sizes["x"])

    else:
        # DataArray

        if "x" not in first.dims or "y" not in first.dims:
            raise ValueError("specf expects DataArray with dims ('y','x')")

        x = np.asarray(first["x"].values, dtype=float)

        y = np.asarray(first["y"].values, dtype=float)

        ny = int(first.sizes["y"])

        nx = int(first.sizes["x"])

    # Enforce even sizes (PIVMAT behavior)

    nx2 = nx - (nx % 2)

    ny2 = ny - (ny % 2)

    if nx2 != nx or ny2 != ny:
        frames2: list[xr.Dataset | xr.DataArray] = []

        for fr in frames:
            frames2.append(fr.isel(x=slice(0, nx2), y=slice(0, ny2)))

        frames = frames2

        nx, ny = nx2, ny2

        x = x[:nx]

        y = y[:ny]

    nkx = nx // 2

    nky = ny // 2

    kx, ky = _kx_ky_from_coords(x, y, nx, ny)

    # Hann windows

    if use_hann:
        hann_x = _hann(nx)[None, :]  # along x

        hann_y = _hann(ny)[:, None]  # along y

    def _fft_power_x(a2: np.ndarray) -> np.ndarray:

        # mean(|fft(a, axis=x)|^2, over y)

        aa = a2

        if use_hann:
            aa = aa * hann_x

        fx = np.fft.fft(aa, axis=1)

        return np.mean(np.abs(fx) ** 2, axis=0)

    def _fft_power_y(a2: np.ndarray) -> np.ndarray:

        aa = a2

        if use_hann:
            aa = aa * hann_y

        fy = np.fft.fft(aa, axis=0)

        return np.mean(np.abs(fy) ** 2, axis=1)

    if is_vector:
        exvx_i = []

        exvy_i = []

        eyvx_i = []

        eyvy_i = []

        for fr in frames:
            assert isinstance(fr, xr.Dataset)

            u2 = np.asarray(fr["u"].values, dtype=float)

            v2 = np.asarray(fr["v"].values, dtype=float)

            exvx_i.append(_fft_power_x(u2))

            exvy_i.append(_fft_power_x(v2))

            eyvx_i.append(_fft_power_y(u2))

            eyvy_i.append(_fft_power_y(v2))

        exvx = np.mean(np.stack(exvx_i, axis=0), axis=0)

        exvy = np.mean(np.stack(exvy_i, axis=0), axis=0)

        eyvx = np.mean(np.stack(eyvx_i, axis=0), axis=0)

        eyvy = np.mean(np.stack(eyvy_i, axis=0), axis=0)

        # PIVMAT normalization

        dkx = float(kx[1]) if kx.size >= 2 else 1.0

        dky = float(ky[1]) if ky.size >= 2 else 1.0

        exvx = 2.0 * exvx[:nkx] / (nx * ny) / dkx

        exvy = 2.0 * exvy[:nkx] / (nx * ny) / dkx

        eyvx = 2.0 * eyvx[:nky] / (nx * ny) / dky

        eyvy = 2.0 * eyvy[:nky] / (nx * ny) / dky

        exvx[0] /= 2.0

        exvy[0] /= 2.0

        eyvx[0] /= 2.0

        eyvy[0] /= 2.0

        ds = xr.Dataset(
            data_vars={
                "exvx": ("kx", exvx),
                "exvy": ("kx", exvy),
                "eyvx": ("ky", eyvx),
                "eyvy": ("ky", eyvy),
            },
            coords={"kx": ("kx", kx), "ky": ("ky", ky)},
        )

        ds.attrs["appod"] = "Hann" if use_hann else "None"

    else:
        # scalar

        ex_i = []

        ey_i = []

        for fr in frames:
            if isinstance(fr, xr.Dataset):
                if "w" not in fr.data_vars:
                    raise ValueError("specf scalar path expects variable 'w'")

                a2 = np.asarray(fr["w"].values, dtype=float)

            else:
                a2 = np.asarray(fr.values, dtype=float)

            ex_i.append(_fft_power_x(a2))

            ey_i.append(_fft_power_y(a2))

        ex = np.mean(np.stack(ex_i, axis=0), axis=0)

        ey = np.mean(np.stack(ey_i, axis=0), axis=0)

        dkx = float(kx[1]) if kx.size >= 2 else 1.0

        dky = float(ky[1]) if ky.size >= 2 else 1.0

        ex = 2.0 * ex[:nkx] / (nx * ny) / dkx

        ey = 2.0 * ey[:nky] / (nx * ny) / dky

        ex[0] /= 2.0

        ey[0] /= 2.0

        ds = xr.Dataset(
            data_vars={"ex": ("kx", ex), "ey": ("ky", ey)},
            coords={"kx": ("kx", kx), "ky": ("ky", ky)},
        )

        ds.attrs["appod"] = "Hann" if use_hann else "None"

    # isotropic spectrum for square domain

    # NOTE: xarray will broadcast (kx + ky) into 2D if we add DataArrays

    # with different dimension names. Keep this explicitly 1D.

    if nx == ny:
        k = 0.5 * (
            np.asarray(ds["kx"].values, dtype=float)
            + np.asarray(ds["ky"].values, dtype=float)
        )

        ds = ds.assign_coords({"k": ("k", k)})

        if is_vector:
            el = 0.5 * (
                np.asarray(ds["exvx"].values, dtype=float)
                + np.asarray(ds["eyvy"].values, dtype=float)
            )

            et = 0.5 * (
                np.asarray(ds["exvy"].values, dtype=float)
                + np.asarray(ds["eyvx"].values, dtype=float)
            )

            e = el + et

            ds["el"] = ("k", el)

            ds["et"] = ("k", et)

            ds["e"] = ("k", e)

        else:
            e = 0.5 * (
                np.asarray(ds["ex"].values, dtype=float)
                + np.asarray(ds["ey"].values, dtype=float)
            )

            ds["e"] = ("k", e)

    return ds


def spec2f(f: xr.Dataset | xr.DataArray, *opts: str) -> xr.Dataset:
    """2D power spectrum (PIVMAT-inspired)."""

    use_hann = any(str(o).lower().startswith("hann") for o in opts)

    frames = _as_frames(f)

    first = frames[0]

    if isinstance(first, xr.Dataset):
        is_vector = "u" in first.data_vars and "v" in first.data_vars

        is_scalar = ("w" in first.data_vars) and not is_vector

        x = np.asarray(first["x"].values, dtype=float)

        y = np.asarray(first["y"].values, dtype=float)

        ny = int(first.sizes["y"])

        nx = int(first.sizes["x"])

    else:
        is_vector = False

        is_scalar = True

        x = np.asarray(first["x"].values, dtype=float)

        y = np.asarray(first["y"].values, dtype=float)

        ny = int(first.sizes["y"])

        nx = int(first.sizes["x"])

    nx2 = nx - (nx % 2)

    ny2 = ny - (ny % 2)

    if nx2 != nx or ny2 != ny:
        frames = [fr.isel(x=slice(0, nx2), y=slice(0, ny2)) for fr in frames]

        nx, ny = nx2, ny2

        x = x[:nx]

        y = y[:ny]

    nx // 2

    ny // 2

    kx, ky = _kx_ky_from_coords(x, y, nx, ny)

    dkx = float(kx[1]) if kx.size >= 2 else 1.0

    dky = float(ky[1]) if ky.size >= 2 else 1.0

    if use_hann:
        hann_x = _hann(nx)[None, :]

        hann_y = _hann(ny)[:, None]

    def _spec2(a2: np.ndarray) -> np.ndarray:

        aa = a2

        if use_hann:
            aa = (aa * hann_x) * hann_y

        # Full shifted spectrum is (ny, nx). PIVMAT-style outputs are typically

        # reported on the positive (one-sided) wavenumber grid only.

        ft = np.fft.fftshift(np.abs(np.fft.fft2(aa)) ** 2)

        return ft[ny // 2 : ny, nx // 2 : nx]

    if is_vector:
        ex_i = []

        ey_i = []

        for fr in frames:
            assert isinstance(fr, xr.Dataset)

            ex_i.append(_spec2(np.asarray(fr["u"].values, dtype=float)))

            ey_i.append(_spec2(np.asarray(fr["v"].values, dtype=float)))

        ex = np.mean(np.stack(ex_i, axis=0), axis=0)

        ey = np.mean(np.stack(ey_i, axis=0), axis=0)

        ex = ex / (nx * ny) ** 2 / dkx

        ey = ey / (nx * ny) ** 2 / dky

        e = ex + ey

        ds = xr.Dataset(
            data_vars={
                "ex": (("ky", "kx"), ex),
                "ey": (("ky", "kx"), ey),
                "e": (("ky", "kx"), e),
            },
            coords={"kx": ("kx", kx), "ky": ("ky", ky)},
        )

        ds.attrs["appod"] = "Hann" if use_hann else "None"

    else:
        if not is_scalar:
            raise ValueError("spec2f expects a scalar DataArray or a Dataset with 'w'")

        e_i = []

        for fr in frames:
            if isinstance(fr, xr.Dataset):
                a2 = np.asarray(fr["w"].values, dtype=float)

            else:
                a2 = np.asarray(fr.values, dtype=float)

            e_i.append(_spec2(a2))

        e = np.mean(np.stack(e_i, axis=0), axis=0)

        e = e / (nx * ny) ** 2 / dkx

        ds = xr.Dataset(
            data_vars={"e": (("ky", "kx"), e)},
            coords={"kx": ("kx", kx), "ky": ("ky", ky)},
        )

        ds.attrs["appod"] = "Hann" if use_hann else "None"

    # Azimuthal average for square domains

    if nx == ny:
        kk, ep = _azimuthal_average_square(np.asarray(ds["e"].values))

        ds["k"] = ("k", kk * float(np.abs(kx[1] - kx[0])))

        ds["ep"] = ("k", ep)

    return ds


def tempspecf(
    v: xr.Dataset | xr.DataArray, freq: float = 1.0, *opts: str
) -> xr.Dataset:
    """Temporal power spectrum averaged over space (PIVMAT-inspired)."""

    if isinstance(v, xr.Dataset):
        if "t" not in v.dims:
            raise ValueError("tempspecf expects a time series Dataset with dim 't'")

        is_vector = "u" in v and "v" in v

    else:
        if "t" not in v.dims:
            raise ValueError("tempspecf expects a DataArray with dim 't'")

        is_vector = False

    if int(v.sizes["t"]) < 4:
        raise ValueError("Sample size too small")

    use_hann = any(str(o).lower().startswith("hann") for o in opts)

    include_zero = any(str(o).lower().startswith("zero") for o in opts)

    doublex = any(str(o).lower().startswith("doublex") for o in opts)

    doubley = any(str(o).lower().startswith("doubley") for o in opts)

    nt = int(v.sizes["t"])

    # match PIVMAT: length floor(nt/2) (exclude DC)

    nfreq = nt // 2

    f_hz = np.arange(1, nfreq + 1, dtype=float) * float(freq) / float(nt)

    w = 2.0 * np.pi * f_hz

    df = float(freq) / float(nt)

    win = np.ones(nt, dtype=float)

    if use_hann:
        win = _hann(nt)

    def _one_series_psd(x: np.ndarray) -> np.ndarray | None:

        x = np.asarray(x, dtype=float)

        if not include_zero and (np.any(x == 0.0) or np.any(~np.isfinite(x))):
            return None

        if np.any(~np.isfinite(x)):
            x = np.nan_to_num(x, nan=0.0)

        x = x - float(np.mean(x))

        x = x * win

        X = np.fft.rfft(x)

        # one-sided density (exclude DC at k=0)

        # Parseval: mean(x^2) ~= sum(S(f))*df

        S = (2.0 * (np.abs(X[1 : nfreq + 1]) ** 2)) / (nt * nt) / df

        # Nyquist term (if present) should not be doubled

        if nt % 2 == 0:
            S[-1] /= 2.0

        return S

    if isinstance(v, xr.Dataset) and is_vector:
        u = np.asarray(v["u"].values, dtype=float)

        vv = np.asarray(v["v"].values, dtype=float)

        # shapes: (y,x,t)

        # iterate all points

        acc = np.zeros(nfreq, dtype=float)

        nnz = 0

        for iy in range(u.shape[0]):
            for ix in range(u.shape[1]):
                su = _one_series_psd(u[iy, ix, :])

                sv = _one_series_psd(vv[iy, ix, :])

                if su is None or sv is None:
                    continue

                if doublex:
                    acc += 2.0 * su + sv

                elif doubley:
                    acc += su + 2.0 * sv

                else:
                    acc += su + sv

                nnz += 1

        etot = acc / float(nnz if nnz else 1)

    else:
        # scalar

        if isinstance(v, xr.Dataset):
            a = np.asarray(v["w"].values, dtype=float)

        else:
            a = np.asarray(v.values, dtype=float)

        acc = np.zeros(nfreq, dtype=float)

        nnz = 0

        for iy in range(a.shape[0]):
            for ix in range(a.shape[1]):
                s = _one_series_psd(a[iy, ix, :])

                if s is None:
                    continue

                acc += s

                nnz += 1

        etot = acc / float(nnz if nnz else 1)

    # Return density vs w (rad/s) to match the signature.

    # Convert from per-Hz to per-(rad/s): E(w) = E(f) / (2*pi)

    etot_w = etot / (2.0 * np.pi)

    return xr.Dataset(data_vars={"e": ("w", etot_w)}, coords={"w": ("w", w)})


def ssf(s: xr.Dataset, dim: int | str = 1, *opts: str) -> xr.Dataset:
    """Structure functions of a scalar field (PIVMAT-inspired)."""

    if "w" not in s:
        raise ValueError("ssf expects a scalar Dataset with variable 'w'")

    # options

    include_zero = any(str(o) == "0" for o in opts)

    maxorder = 4

    if any(str(o).lower().startswith("maxorder") for o in opts):
        # accept ('maxorder', N) style

        try:
            idx = [
                i for i, o in enumerate(opts) if str(o).lower().startswith("maxorder")
            ][-1]

            maxorder = max(4, int(opts[idx + 1]))

        except (IndexError, TypeError, ValueError):
            raise ValueError("ssf: expected integer after 'maxorder'")

    if maxorder > 30:
        raise ValueError("Maximum order too large")

    if isinstance(dim, str):
        dim_l = dim.lower()

        if dim_l == "x":
            dim_i = 1

        elif dim_l == "y":
            dim_i = 2

        else:
            raise ValueError("dim must be 1,2,'x','y'")

    else:
        dim_i = int(dim)

    w0 = s["w"].isel(t=0) if "t" in s.dims else s["w"]

    rms = float(np.nanstd(w0.values))

    bin_centers = None

    if any(str(o).lower().startswith("bin") for o in opts):
        idx = [i for i, o in enumerate(opts) if str(o).lower().startswith("bin")][-1]

        try:
            bin_centers = np.asarray(opts[idx + 1], dtype=float)

        except (IndexError, TypeError, ValueError):
            raise ValueError("ssf: expected a numeric bin vector after 'bin'")

    if bin_centers is None:
        maxbin = 10.0 * rms

        bin_centers = np.linspace(-maxbin, maxbin, 1000)

    binwidth = float(np.abs(bin_centers[1] - bin_centers[0]))

    edges = _bin_centers_to_edges(bin_centers)

    r_list = None

    if any(str(o).lower() == "r" for o in opts):
        idx = [i for i, o in enumerate(opts) if str(o).lower() == "r"][-1]

        r_list = np.asarray(opts[idx + 1], dtype=int)

    if r_list is None:
        default_r = np.asarray(
            [
                1,
                2,
                3,
                4,
                5,
                6,
                7,
                8,
                9,
                10,
                11,
                12,
                13,
                14,
                15,
                16,
                18,
                20,
                22,
                24,
                26,
                28,
                30,
                32,
                36,
                40,
                44,
                48,
                52,
                56,
                60,
                64,
                72,
                80,
                96,
                112,
                128,
                142,
                160,
                176,
                192,
                224,
                256,
            ],
            dtype=int,
        )

        maxdr = min(int(s.sizes["x"]), int(s.sizes["y"]))

        r_list = default_r[default_r < maxdr]

    frames = _as_frames(s)

    hsi = np.zeros((r_list.size, bin_centers.size), dtype=float)

    for fr in frames:
        assert isinstance(fr, xr.Dataset)

        a = np.asarray(fr["w"].values, dtype=float)

        nx = a.shape[1]

        ny = a.shape[0]

        for ir, rr in enumerate(r_list):
            if dim_i == 1:
                if rr >= nx:
                    continue

                dsx = a[:, rr:] - a[:, : nx - rr]

                if not include_zero:
                    valid = (a[:, rr:] != 0) & (a[:, : nx - rr] != 0) & np.isfinite(dsx)

                    dsx = np.where(valid, dsx, 0.0)

                vals = dsx.ravel()

            else:
                if rr >= ny:
                    continue

                dsy = a[rr:, :] - a[: ny - rr, :]

                if not include_zero:
                    valid = (a[rr:, :] != 0) & (a[: ny - rr, :] != 0) & np.isfinite(dsy)

                    dsy = np.where(valid, dsy, 0.0)

                vals = dsy.ravel()

            vals = vals[(vals != 0.0) & np.isfinite(vals)]

            if vals.size:
                hist, _ = np.histogram(vals, bins=edges)

                hsi[ir, :] += hist

    pdfsi = np.zeros_like(hsi)

    sf = np.zeros((r_list.size, maxorder), dtype=float)

    sfabs = np.zeros((r_list.size, maxorder), dtype=float)

    skew = np.zeros(r_list.size, dtype=float)

    flat = np.zeros(r_list.size, dtype=float)

    n_used = np.zeros(r_list.size, dtype=float)

    for ir in range(r_list.size):
        nsi = float(np.sum(hsi[ir, :]))

        n_used[ir] = nsi

        if nsi > 0:
            pdfsi[ir, :] = hsi[ir, :] / (nsi * binwidth)

        for order in range(1, maxorder + 1):
            sf[ir, order - 1] = float(
                np.sum(pdfsi[ir, :] * (bin_centers**order)) * binwidth
            )

            sfabs[ir, order - 1] = float(
                np.sum(pdfsi[ir, :] * (np.abs(bin_centers) ** order)) * binwidth
            )

        if sf[ir, 1] != 0:
            skew[ir] = sf[ir, 2] / (sf[ir, 1] ** 1.5)

            flat[ir] = sf[ir, 3] / (sf[ir, 1] ** 2)

    scaler = (
        float(np.abs(s["x"].values[1] - s["x"].values[0])) if s["x"].size >= 2 else 1.0
    )

    return xr.Dataset(
        data_vars={
            "hsi": (("r", "bin"), hsi),
            "pdfsi": (("r", "bin"), pdfsi),
            "sf": (("r", "order"), sf),
            "sfabs": (("r", "order"), sfabs),
            "skew": ("r", skew),
            "flat": ("r", flat),
            "n": ("r", n_used),
        },
        coords={
            "r": ("r", r_list.astype(float)),
            "bin": ("bin", bin_centers),
            "order": ("order", np.arange(1, maxorder + 1, dtype=int)),
        },
        attrs={"scaler": scaler, "binwidth": binwidth},
    )


def structure_function(
    ds: xr.Dataset,
    dim: str = "x",
    *,
    order: int = 2,
    lags: Sequence[int] | int | None = None,
    absolute: bool = True,
) -> xr.Dataset:
    """Calculate direct moments of in-plane velocity increments on a uniform grid."""
    if dim not in ("x", "y") or dim not in ds.coords or ds[dim].dims != (dim,):
        raise ValueError("dim must be a one-dimensional spatial coordinate, x or y")
    if (
        isinstance(order, bool)
        or not isinstance(order, (int, np.integer))
        or not 1 <= order <= 30
    ):
        raise ValueError("order must be an integer from 1 through 30")

    coordinate = np.asarray(ds[dim], dtype=float)
    steps = np.diff(coordinate)
    if not steps.size or not np.isfinite(coordinate).all():
        raise ValueError(f"{dim} must be uniformly spaced with at least two points")
    spacing = (coordinate[-1] - coordinate[0]) / steps.size
    evenly_spaced = np.linspace(coordinate[0], coordinate[-1], coordinate.size)
    # Compare positions to an ideal grid to avoid amplifying rounding in
    # coordinates exported with limited precision.
    if (
        spacing == 0
        or not np.all(np.sign(steps) == np.sign(spacing))
        or not np.allclose(coordinate, evenly_spaced, rtol=0, atol=1e-4 * abs(spacing))
    ):
        raise ValueError(f"{dim} must be uniformly spaced with at least two points")
    if spacing < 0:
        ds = ds.isel({dim: slice(None, None, -1)})

    if lags is None:
        lags = np.arange(1, min(32, ds.sizes[dim] - 1) + 1)
    lags = np.atleast_1d(lags)
    if (
        lags.ndim != 1
        or not lags.size
        or not np.issubdtype(lags.dtype, np.integer)
        or (lags < 1).any()
        or (lags >= ds.sizes[dim]).any()
    ):
        raise ValueError(f"lags must be positive integers smaller than the {dim} axis")

    u, v = ds["u"].astype(float), ds["v"].astype(float)
    longitudinal, transverse = (u, v) if dim == "x" else (v, -u)
    valid = np.isfinite(u) & np.isfinite(v)
    if "chc" in ds:
        valid = valid & np.isfinite(ds["chc"]) & (ds["chc"] > 0)

    fields = xr.Dataset({"longitudinal": longitudinal, "transverse": transverse})
    moments = []
    for lag in lags:
        lag = int(lag)
        valid_pairs = valid & valid.shift({dim: -lag}, fill_value=False)
        increments = (fields.shift({dim: -lag}) - fields).where(valid_pairs)
        if absolute:
            increments = abs(increments)
        count = valid_pairs.sum()
        moment = (increments**order).sum(skipna=True) / count.where(count > 0)
        moments.append(moment.assign(pair_count=count))

    result = xr.concat(moments, dim=xr.IndexVariable("lag", lags))
    result = result.assign_coords(separation=("lag", lags * abs(spacing)))
    result.separation.attrs.update(units=ds[dim].attrs.get("units", ""))
    result.pair_count.attrs = {"units": "1", "long_name": "Valid velocity pair count"}
    result.attrs.update(direction=dim, order=int(order), absolute=int(absolute))
    components = ("u", "v") if dim == "x" else ("v", "u")
    for name, component in zip(("longitudinal", "transverse"), components, strict=True):
        if units := ds[component].attrs.get("units"):
            result[name].attrs["units"] = f"({units})^{order}"
    return result


def vsf(v: xr.Dataset, *opts: str) -> xr.Dataset:
    """Structure functions of a vector field (PIVMAT-inspired)."""

    if "u" not in v or "v" not in v:
        raise ValueError("vsf expects a vector Dataset with variables 'u' and 'v'")

    include_zero = any(str(o) == "0" for o in opts)

    maxorder = 4

    if any(str(o).lower().startswith("maxorder") for o in opts):
        idx = [i for i, o in enumerate(opts) if str(o).lower().startswith("maxorder")][
            -1
        ]

        try:
            maxorder = max(4, int(opts[idx + 1]))

        except (IndexError, TypeError, ValueError):
            raise ValueError("vsf: expected integer after 'maxorder'")

    if maxorder > 30:
        raise ValueError("Maximum order too large")

    # default bins based on rms of u component

    u0 = v["u"].isel(t=0) if "t" in v.dims else v["u"]

    rms = float(np.nanstd(u0.values))

    bin_centers = None

    if any(str(o).lower().startswith("bin") for o in opts):
        idx = [i for i, o in enumerate(opts) if str(o).lower().startswith("bin")][-1]

        try:
            bin_centers = np.asarray(opts[idx + 1], dtype=float)

        except (IndexError, TypeError, ValueError):
            raise ValueError("vsf: expected a numeric bin vector after 'bin'")

    if bin_centers is None:
        maxbin = 10.0 * rms

        bin_centers = np.linspace(-maxbin, maxbin, 1000)

    binwidth = float(np.abs(bin_centers[1] - bin_centers[0]))

    edges = _bin_centers_to_edges(bin_centers)

    r_list = None

    if any(str(o).lower() == "r" for o in opts):
        idx = [i for i, o in enumerate(opts) if str(o).lower() == "r"][-1]

        r_list = np.asarray(opts[idx + 1], dtype=int)

    if r_list is None:
        default_r = np.asarray(
            [
                1,
                2,
                3,
                4,
                5,
                6,
                7,
                8,
                9,
                10,
                11,
                12,
                13,
                14,
                15,
                16,
                18,
                20,
                22,
                24,
                26,
                28,
                30,
                32,
                36,
                40,
                44,
                48,
                52,
                56,
                60,
                64,
                72,
                80,
                96,
                112,
                128,
                142,
                160,
                176,
                192,
                224,
                256,
            ],
            dtype=int,
        )

        maxdr = min(int(v.sizes["x"]), int(v.sizes["y"]))

        r_list = default_r[default_r < maxdr]

    frames = _as_frames(v)

    hlvi = np.zeros((r_list.size, bin_centers.size), dtype=float)

    htvi = np.zeros((r_list.size, bin_centers.size), dtype=float)

    for fr in frames:
        assert isinstance(fr, xr.Dataset)

        u = np.asarray(fr["u"].values, dtype=float)

        w = np.asarray(fr["v"].values, dtype=float)

        ny, nx = u.shape

        for ir, rr in enumerate(r_list):
            # along x: longitudinal uses u, transverse uses v

            if rr < nx:
                dvlx = u[:, rr:] - u[:, : nx - rr]

                dvty = w[:, rr:] - w[:, : nx - rr]

                if not include_zero:
                    vmask = (u[:, rr:] != 0) & (u[:, : nx - rr] != 0)

                    tmask = (w[:, rr:] != 0) & (w[:, : nx - rr] != 0)

                    dvlx = np.where(vmask, dvlx, 0.0)

                    dvty = np.where(tmask, dvty, 0.0)

                vals_lx = dvlx.ravel()

                vals_ty = dvty.ravel()

                vals_lx = vals_lx[(vals_lx != 0.0) & np.isfinite(vals_lx)]

                vals_ty = vals_ty[(vals_ty != 0.0) & np.isfinite(vals_ty)]

                if vals_lx.size:
                    h, _ = np.histogram(vals_lx, bins=edges)

                    hlvi[ir, :] += h

                if vals_ty.size:
                    h, _ = np.histogram(vals_ty, bins=edges)

                    htvi[ir, :] += h

            # along y: longitudinal uses v, transverse uses -u

            if rr < ny:
                dvly = w[rr:, :] - w[: ny - rr, :]

                dvtx = -u[rr:, :] + u[: ny - rr, :]

                if not include_zero:
                    lmask = (w[rr:, :] != 0) & (w[: ny - rr, :] != 0)

                    tmask = (u[rr:, :] != 0) & (u[: ny - rr, :] != 0)

                    dvly = np.where(lmask, dvly, 0.0)

                    dvtx = np.where(tmask, dvtx, 0.0)

                vals_ly = dvly.ravel()

                vals_tx = dvtx.ravel()

                vals_ly = vals_ly[(vals_ly != 0.0) & np.isfinite(vals_ly)]

                vals_tx = vals_tx[(vals_tx != 0.0) & np.isfinite(vals_tx)]

                if vals_ly.size:
                    h, _ = np.histogram(vals_ly, bins=edges)

                    hlvi[ir, :] += h

                if vals_tx.size:
                    h, _ = np.histogram(vals_tx, bins=edges)

                    htvi[ir, :] += h

    pdflvi = np.zeros_like(hlvi)

    pdftvi = np.zeros_like(htvi)

    lsf = np.zeros((r_list.size, maxorder), dtype=float)

    tsf = np.zeros((r_list.size, maxorder), dtype=float)

    lsfabs = np.zeros((r_list.size, maxorder), dtype=float)

    tsfabs = np.zeros((r_list.size, maxorder), dtype=float)

    skew_long = np.zeros(r_list.size, dtype=float)

    skew_trans = np.zeros(r_list.size, dtype=float)

    flat_long = np.zeros(r_list.size, dtype=float)

    flat_trans = np.zeros(r_list.size, dtype=float)

    n_l = np.zeros(r_list.size, dtype=float)

    n_t = np.zeros(r_list.size, dtype=float)

    # centered structure functions (PIVMAT default)

    for ir in range(r_list.size):
        nl = float(np.sum(hlvi[ir, :]))

        nt = float(np.sum(htvi[ir, :]))

        n_l[ir] = nl

        n_t[ir] = nt

        if nl > 0:
            pdflvi[ir, :] = hlvi[ir, :] / (nl * binwidth)

        if nt > 0:
            pdftvi[ir, :] = htvi[ir, :] / (nt * binwidth)

        meanl = float(np.sum(pdflvi[ir, :] * bin_centers) * binwidth)

        meant = float(np.sum(pdftvi[ir, :] * bin_centers) * binwidth)

        for order in range(1, maxorder + 1):
            lsf[ir, order - 1] = float(
                np.sum(pdflvi[ir, :] * ((bin_centers - meanl) ** order)) * binwidth
            )

            tsf[ir, order - 1] = float(
                np.sum(pdftvi[ir, :] * ((bin_centers - meant) ** order)) * binwidth
            )

            lsfabs[ir, order - 1] = float(
                np.sum(pdflvi[ir, :] * (np.abs(bin_centers - meanl) ** order))
                * binwidth
            )

            tsfabs[ir, order - 1] = float(
                np.sum(pdftvi[ir, :] * (np.abs(bin_centers - meant) ** order))
                * binwidth
            )

        if lsf[ir, 1] != 0:
            skew_long[ir] = lsf[ir, 2] / (lsf[ir, 1] ** 1.5)

            flat_long[ir] = lsf[ir, 3] / (lsf[ir, 1] ** 2)

        if tsf[ir, 1] != 0:
            skew_trans[ir] = tsf[ir, 2] / (tsf[ir, 1] ** 1.5)

            flat_trans[ir] = tsf[ir, 3] / (tsf[ir, 1] ** 2)

    scaler = (
        float(np.abs(v["x"].values[1] - v["x"].values[0])) if v["x"].size >= 2 else 1.0
    )

    return xr.Dataset(
        data_vars={
            "hlvi": (("r", "bin"), hlvi),
            "htvi": (("r", "bin"), htvi),
            "pdflvi": (("r", "bin"), pdflvi),
            "pdftvi": (("r", "bin"), pdftvi),
            "lsf": (("r", "order"), lsf),
            "tsf": (("r", "order"), tsf),
            "lsfabs": (("r", "order"), lsfabs),
            "tsfabs": (("r", "order"), tsfabs),
            "skew_long": ("r", skew_long),
            "skew_trans": ("r", skew_trans),
            "flat_long": ("r", flat_long),
            "flat_trans": ("r", flat_trans),
            "n_long": ("r", n_l),
            "n_trans": ("r", n_t),
        },
        coords={
            "r": ("r", r_list.astype(float)),
            "bin": ("bin", bin_centers),
            "order": ("order", np.arange(1, maxorder + 1, dtype=int)),
        },
        attrs={"scaler": scaler, "binwidth": binwidth},
    )


def operf(
    op: str,
    f1: xr.Dataset | list[xr.Dataset],
    f2: xr.Dataset | list[xr.Dataset] | float | np.ndarray | None = None,
):
    """Perform algebraic/elementwise operations on vector/scalar fields.



    This is a pragmatic, PIVMAT-inspired helper similar to MATLAB's ``operf``.



    Parameters

    ----------

    op:

        Operation string (e.g. ``'+'``, ``'-'``, ``'.*'``, ``'./'``, comparisons like ``'>='``,

        or unary ops like ``'abs'``).

    f1:

        A vector Dataset (contains ``u`` and ``v``) or scalar Dataset (contains ``w``),

        or a list of such datasets.

    f2:

        Optional second operand: a Dataset (or list), or a scalar/array.

    """

    def _is_vector(ds: xr.Dataset) -> bool:

        return "u" in ds.data_vars and "v" in ds.data_vars

    def _is_scalar(ds: xr.Dataset) -> bool:

        return "w" in ds.data_vars and not _is_vector(ds)

    def _with_history(ds: xr.Dataset, entry: str) -> xr.Dataset:

        hist = list(ds.attrs.get("history", []))

        hist.append(entry)

        ds.attrs["history"] = hist

        return ds

    def _apply_unary(ds: xr.Dataset) -> xr.Dataset:

        op_s = str(op)

        op_l = op_s.lower()

        if op_s in ("+", "-"):
            out = ds.copy(deep=True)

            if _is_vector(out):
                sgn = 1.0 if op_s == "+" else -1.0

                out["u"] = (out["u"] * sgn).astype(float)

                out["v"] = (out["v"] * sgn).astype(float)

            elif _is_scalar(out):
                sgn = 1.0 if op_s == "+" else -1.0

                out["w"] = (out["w"] * sgn).astype(float)

            else:
                raise ValueError("operf: expected a vector (u,v) or scalar (w) Dataset")

            return _with_history(out, f"operf('{op_s}', ans)")

        unary_map: dict[str, object] = {
            "log": np.log,
            "exp": np.exp,
            "abs": np.abs,
            "real": np.real,
            "imag": np.imag,
            "conj": np.conj,
            "angle": np.angle,
            "sin": np.sin,
            "cos": np.cos,
            "tan": np.tan,
            "asin": np.arcsin,
            "acos": np.arccos,
            "atan": np.arctan,
        }

        if op_l == "logabs":
            func = lambda a: np.log(np.abs(a))

        elif op_l in unary_map:
            func = unary_map[op_l]

        else:
            if not _is_vector(ds):
                raise ValueError("operf: invalid unary operation for scalar field")

            if not hasattr(ds, "piv"):
                raise ValueError("operf: xarray accessor 'piv' not available")

            out = ds.piv.vec2scal(op)  # type: ignore[attr-defined]

            if not isinstance(out, xr.Dataset):
                raise ValueError("operf: vec2scal returned unexpected type")

            return _with_history(out, f"operf('{op}', ans)")

        out = ds.copy(deep=True)

        if _is_vector(out):
            out["u"] = xr.apply_ufunc(func, out["u"])  # type: ignore[arg-type]

            out["v"] = xr.apply_ufunc(func, out["v"])  # type: ignore[arg-type]

        elif _is_scalar(out):
            out["w"] = xr.apply_ufunc(func, out["w"])  # type: ignore[arg-type]

        else:
            raise ValueError("operf: expected a vector (u,v) or scalar (w) Dataset")

        return _with_history(out, f"operf('{op}', ans)")

    def _apply_binary(
        ds: xr.Dataset, rhs: xr.Dataset | float | np.ndarray
    ) -> xr.Dataset:

        op_s = str(op)

        op_l = op_s.lower()

        # Normalize operator aliases

        if op_s in (".*",):
            op_s = "*"

        if op_s in ("./",):
            op_s = "/"

        if op_s == "=":
            op_s = "=="

        # Field-field

        if isinstance(rhs, xr.Dataset):
            if _is_vector(ds) != _is_vector(rhs) or _is_scalar(ds) != _is_scalar(rhs):
                raise ValueError("operf: f1 and f2 must be of the same type")

            if op_s not in ("+", "-", "*", "/"):
                raise ValueError("operf: invalid binary operation for fields")

            a, b = xr.align(ds, rhs, join="exact")

            out = a.copy(deep=True)

            if _is_vector(out):
                if op_s == "+":
                    out["u"] = out["u"] + b["u"]

                    out["v"] = out["v"] + b["v"]

                elif op_s == "-":
                    out["u"] = out["u"] - b["u"]

                    out["v"] = out["v"] - b["v"]

                elif op_s == "*":
                    out["u"] = out["u"] * b["u"]

                    out["v"] = out["v"] * b["v"]

                else:
                    out["u"] = out["u"] / b["u"]

                    out["v"] = out["v"] / b["v"]

            else:
                if op_s == "+":
                    out["w"] = out["w"] + b["w"]

                elif op_s == "-":
                    out["w"] = out["w"] - b["w"]

                elif op_s == "*":
                    out["w"] = out["w"] * b["w"]

                else:
                    out["w"] = out["w"] / b["w"]

            return _with_history(out, f"operf('{op}', ans1, ans2)")

        out = ds.copy(deep=True)

        rhs_arr = np.asarray(rhs)

        binarize = op_l.startswith("b")

        cmp_op = op_l[1:] if binarize else op_l

        if cmp_op == "=":
            cmp_op = "=="

        def _cmp(a: xr.DataArray, thr: float) -> xr.DataArray:

            if cmp_op == ">":
                return a > thr

            if cmp_op == "<":
                return a < thr

            if cmp_op == ">=":
                return a >= thr

            if cmp_op == "<=":
                return a <= thr

            if cmp_op == "==":
                return a == thr

            raise ValueError("operf: invalid operation")

        # Field-number (vector)

        if _is_vector(out):
            if op_s in ("+", "-"):
                if rhs_arr.size == 1:
                    ru, rv = float(rhs_arr), float(rhs_arr)

                elif rhs_arr.size >= 2:
                    ru, rv = float(rhs_arr.flat[0]), float(rhs_arr.flat[1])

                else:
                    raise ValueError("operf: invalid numeric operand")

                if op_s == "+":
                    out["u"] = out["u"] + ru

                    out["v"] = out["v"] + rv

                else:
                    out["u"] = out["u"] - ru

                    out["v"] = out["v"] - rv

                return _with_history(out, f"operf('{op}', ans, {rhs_arr})")

            if op_s in ("*", "/"):
                r = float(rhs_arr.flat[0])

                out["u"] = (out["u"] * r) if op_s == "*" else (out["u"] / r)

                out["v"] = (out["v"] * r) if op_s == "*" else (out["v"] / r)

                return _with_history(out, f"operf('{op}', ans, {r})")

            if op_s in (".^", "^"):
                r = float(rhs_arr.flat[0])

                out["u"] = out["u"] ** r

                out["v"] = out["v"] ** r

                return _with_history(out, f"operf('{op}', ans, {r})")

            thr = float(rhs_arr.flat[0])

            m_u = _cmp(out["u"], thr)

            m_v = _cmp(out["v"], thr)

            if binarize:
                out["u"] = m_u.astype(float)

                out["v"] = m_v.astype(float)

            else:
                out["u"] = m_u.astype(float) * out["u"]

                out["v"] = m_v.astype(float) * out["v"]

            return _with_history(out, f"operf('{op}', ans, {thr})")

        # Field-number (scalar)

        if not _is_scalar(out):
            raise ValueError("operf: expected a vector (u,v) or scalar (w) Dataset")

        if op_s in ("+", "-", "*", "/", ".^", "^"):
            r = float(rhs_arr.flat[0])

            if op_s == "+":
                out["w"] = out["w"] + r

            elif op_s == "-":
                out["w"] = out["w"] - r

            elif op_s == "*":
                out["w"] = out["w"] * r

            elif op_s == "/":
                out["w"] = out["w"] / r

            else:
                out["w"] = out["w"] ** r

            return _with_history(out, f"operf('{op}', ans, {r})")

        thr = float(rhs_arr.flat[0])

        m = _cmp(out["w"], thr)

        if binarize:
            out["w"] = m.astype(float)

        else:
            out["w"] = m.astype(float) * out["w"]

        return _with_history(out, f"operf('{op}', ans, {thr})")

    f1_list = f1 if isinstance(f1, list) else [f1]

    if f2 is None:
        out_list = [_apply_unary(ds) for ds in f1_list]

        return out_list if isinstance(f1, list) else out_list[0]

    if isinstance(f2, list):
        out_list: list[xr.Dataset] = []

        for i, ds in enumerate(f1_list):
            rhs = f2[min(i, len(f2) - 1)]

            out_list.append(_apply_binary(ds, rhs))

        return out_list if isinstance(f1, list) else out_list[0]

    out_list = [_apply_binary(ds, f2) for ds in f1_list]

    return out_list if isinstance(f1, list) else out_list[0]


def _as_field_list(f: xr.Dataset | list[xr.Dataset]) -> list[xr.Dataset]:

    return f if isinstance(f, list) else [f]


def _with_history(ds: xr.Dataset, entry: str) -> xr.Dataset:

    out = ds.copy(deep=True)

    hist = list(out.attrs.get("history", []))

    hist.append(entry)

    out.attrs["history"] = hist

    return out


def _is_vector(ds: xr.Dataset) -> bool:

    return "u" in ds.data_vars and "v" in ds.data_vars


def _is_scalar(ds: xr.Dataset) -> bool:

    return "w" in ds.data_vars and not _is_vector(ds)


def setoriginf(
    f: xr.Dataset | list[xr.Dataset], P0: ArrayLike
) -> xr.Dataset | list[xr.Dataset]:
    """Set the origin (0,0) of a vector/scalar field (PIVMAT-compatible).



    Port of PIVMAT's ``setoriginf.m``.



    Parameters

    ----------

    f:

        Vector/scalar dataset (or list of datasets).

    P0:

        New origin as ``[x0, y0]`` in the same units as the coords.

    """

    p = np.asarray(P0, dtype=float).ravel()

    if p.size < 2:
        raise ValueError("P0 must be a 2-element sequence [x0, y0]")

    x0, y0 = float(p[0]), float(p[1])

    out_list: list[xr.Dataset] = []

    for ds in _as_field_list(f):
        out = ds.assign_coords(x=ds["x"] - x0, y=ds["y"] - y0)

        out_list.append(_with_history(out, f"setoriginf(ans, [{x0}, {y0}])"))

    return out_list if isinstance(f, list) else out_list[0]


def shiftf(
    f: xr.Dataset | list[xr.Dataset], opt: str = "bottomleft"
) -> xr.Dataset | list[xr.Dataset]:
    """Shift the axis of a vector/scalar field (PIVMAT-compatible).



    Port of PIVMAT's ``shiftf.m``.



    Parameters

    ----------

    opt:

        One of: 'bottomleft'/'bl' (default), 'bottomright'/'br',

        'topleft'/'tl', 'topright'/'tr', 'center'/'c'/'middle'.

    """

    opt_l = str(opt).lower()

    out_list: list[xr.Dataset] = []

    for ds in _as_field_list(f):
        x = np.asarray(ds["x"].values, dtype=float)

        y = np.asarray(ds["y"].values, dtype=float)

        if x.size == 0 or y.size == 0:
            out_list.append(ds)

            continue

        if opt_l in {"center", "c", "middle"}:
            sx = 0.5 * (float(x[0]) + float(x[-1]))

            sy = 0.5 * (float(y[0]) + float(y[-1]))

        elif opt_l in {"bottomleft", "bl"}:
            sx = float(x[0])

            sy = float(y[0])

        elif opt_l in {"bottomright", "br"}:
            sx = float(x[-1])

            sy = float(y[0])

        elif opt_l in {"topleft", "tl"}:
            sx = float(x[0])

            sy = float(y[-1])

        elif opt_l in {"topright", "tr"}:
            sx = float(x[-1])

            sy = float(y[-1])

        else:
            raise ValueError(
                "opt must be one of: center/c/middle, bottomleft/bl, bottomright/br, topleft/tl, topright/tr"
            )

        out = ds.assign_coords(x=ds["x"] - sx, y=ds["y"] - sy)

        out_list.append(_with_history(out, f"shiftf(ans, '{opt}')"))

    return out_list if isinstance(f, list) else out_list[0]


def smoothf(
    f: xr.Dataset | list[xr.Dataset], n: int = 3, opt: str = ""
) -> xr.Dataset | list[xr.Dataset]:
    r"""Temporal running-average smoothing (PIVMAT-compatible).



    Port of PIVMAT's ``smoothf.m``.



    Notes

    -----

    For a time series of length $L$ and window length $n$, the output length is

    $L-2\lfloor n/2 \rfloor$ (PIVMAT behavior).

    """

    n = int(n)

    if n <= 0:
        raise ValueError("n must be positive")

    out_list: list[xr.Dataset] = []

    for ds in _as_field_list(f):
        if "t" not in ds.dims:
            raise ValueError("smoothf requires a time dimension 't'")

        nt = int(ds.sizes["t"])

        cn = n // 2

        if nt < n:
            raise ValueError("smoothf requires len(t) >= n")

        frames: list[xr.Dataset] = []

        t_out = np.asarray(ds["t"].values, dtype=float)[cn : nt - cn]

        # Smoothing should not treat 0 as missing by default.

        opt_eff = str(opt)

        if "0" not in opt_eff:
            opt_eff = opt_eff + "0"

        for i in range(nt - n + 1):
            sub = ds.isel(t=slice(i, i + n))

            avg = sub.piv.averf(opt_eff)  # type: ignore[attr-defined]

            # Ensure each window-average has a unique time coordinate so concat stacks,

            # rather than aligning on identical t=0 values.

            avg = avg.assign_coords(t=np.asarray([t_out[i]], dtype=float))

            frames.append(avg)

        out = xr.concat(frames, dim="t")

        out.attrs = dict(ds.attrs)

        out_list.append(_with_history(out, f"smoothf(ans, {n}, '{opt}')"))

    return out_list if isinstance(f, list) else out_list[0]


def timederivativef(
    f: xr.Dataset | list[xr.Dataset], order: int = 2
) -> xr.Dataset | list[xr.Dataset]:
    r"""Time derivative by finite differences (PIVMAT-compatible).



    Port of PIVMAT's ``timederivativef.m``.



    The time unit is not applied here (matches PIVMAT). Divide by $\Delta t$

    externally if needed.

    """

    order = int(order)

    if order not in (1, 2):
        raise ValueError("order must be 1 or 2")

    def _diff_arr(a: np.ndarray) -> np.ndarray:

        if a.ndim != 3:
            raise ValueError("Expected arrays with dims (y,x,t)")

        if order == 1:
            return np.diff(a, axis=2)

        # order 2

        out = np.empty_like(a)

        if a.shape[2] == 1:
            out[...] = 0.0

            return out

        out[:, :, 1:-1] = (a[:, :, 2:] - a[:, :, :-2]) / 2.0

        out[:, :, 0] = a[:, :, 1] - a[:, :, 0]

        out[:, :, -1] = a[:, :, -1] - a[:, :, -2]

        return out

    out_list: list[xr.Dataset] = []

    for ds in _as_field_list(f):
        if "t" not in ds.dims:
            raise ValueError("timederivativef requires a time dimension 't'")

        if order == 1:
            out = ds.isel(t=slice(0, -1)).copy(deep=True)

            t_out = np.asarray(ds["t"].values, dtype=float)[:-1]

            out = out.assign_coords(t=("t", t_out))

        else:
            out = ds.copy(deep=True)

        if _is_vector(out):
            out["u"] = xr.DataArray(
                _diff_arr(np.asarray(ds["u"].values, dtype=float)),
                dims=("y", "x", "t"),
                attrs=ds["u"].attrs,
            )

            out["v"] = xr.DataArray(
                _diff_arr(np.asarray(ds["v"].values, dtype=float)),
                dims=("y", "x", "t"),
                attrs=ds["v"].attrs,
            )

        elif _is_scalar(out):
            out["w"] = xr.DataArray(
                _diff_arr(np.asarray(ds["w"].values, dtype=float)),
                dims=("y", "x", "t"),
                attrs=ds["w"].attrs,
            )

        else:
            raise ValueError(
                "timederivativef: expected a vector (u,v) or scalar (w) Dataset"
            )

        out_list.append(_with_history(out, f"timederivativef(ans,{order})"))

    return out_list if isinstance(f, list) else out_list[0]


def zerotonanfield(f: xr.Dataset | list[xr.Dataset]) -> xr.Dataset | list[xr.Dataset]:
    """Convert 0 elements to NaNs in fields (PIVMAT-compatible)."""

    out_list: list[xr.Dataset] = []

    for ds in _as_field_list(f):
        out = ds.copy(deep=True)

        if _is_vector(out):
            out["u"] = out["u"].where(out["u"] != 0)

            out["v"] = out["v"].where(out["v"] != 0)

        elif _is_scalar(out):
            out["w"] = out["w"].where(out["w"] != 0)

        else:
            raise ValueError(
                "zerotonanfield: expected a vector (u,v) or scalar (w) Dataset"
            )

        out_list.append(_with_history(out, "zerotonanfield(ans)"))

    return out_list if isinstance(f, list) else out_list[0]


def zeropadf(f: xr.Dataset | list[xr.Dataset]) -> xr.Dataset | list[xr.Dataset]:
    """Zero-pad a rectangular field to a square (PIVMAT-compatible)."""

    def _pad(ds: xr.Dataset) -> xr.Dataset:

        ny = int(ds.sizes.get("y", 0))

        nx = int(ds.sizes.get("x", 0))

        if nx == ny:
            return ds

        x = np.asarray(ds["x"].values, dtype=float)

        y = np.asarray(ds["y"].values, dtype=float)

        dx = float(x[1] - x[0]) if x.size >= 2 else 1.0

        dy = float(y[1] - y[0]) if y.size >= 2 else 1.0

        out = ds.copy(deep=True)

        if nx > ny:
            nx - ny

            y_new = y[0] + dy * np.arange(nx, dtype=float)

            out = out.reindex(y=y_new, fill_value=0.0)

        else:
            ny - nx

            x_new = x[0] + dx * np.arange(ny, dtype=float)

            out = out.reindex(x=x_new, fill_value=0.0)

        return out

    out_list: list[xr.Dataset] = []

    for ds in _as_field_list(f):
        out_list.append(_with_history(_pad(ds), "zeropadf(ans)"))

    return out_list if isinstance(f, list) else out_list[0]


def truncf(
    f: xr.Dataset | list[xr.Dataset],
    cut: float | str = 0.0,
    *opts: str,
) -> xr.Dataset | list[xr.Dataset]:
    """Truncate a field to the largest centered square (PIVMAT-compatible).



    Supports:

    - ``truncf(f)``: centered square

    - ``truncf(f, cut, 'phys')``: cut specified in physical units

    - ``truncf(f, 'nonzero')``: smallest rectangle excluding zeros

    """

    # PIVMAT allows calling truncf(f,'nonzero') with the option in place of `cut`.

    if isinstance(cut, str):
        opts = (cut,) + opts

        cut = 0.0

    opts_l = {str(o).lower() for o in opts}

    def _to_mesh_cut(ds: xr.Dataset, c: float) -> int:

        if "phys" not in opts_l:
            return round(float(c))

        x = np.asarray(ds["x"].values, dtype=float)

        dx = abs(float(x[1] - x[0])) if x.size >= 2 else 1.0

        if dx == 0:
            dx = 1.0

        return round(float(c) / dx)

    def _nonzero_crop(ds: xr.Dataset) -> xr.Dataset:

        if _is_vector(ds):
            a = np.asarray(ds["u"].values, dtype=float)

            b = np.asarray(ds["v"].values, dtype=float)

            # any nonzero over time

            m = (a != 0) | (b != 0)

        elif _is_scalar(ds):
            w = np.asarray(ds["w"].values, dtype=float)

            m = w != 0

        else:
            raise ValueError("truncf: expected a vector (u,v) or scalar (w) Dataset")

        if m.ndim == 3:
            m2 = np.any(m, axis=2)

        else:
            m2 = m

        rows = np.where(np.any(m2, axis=1))[0]

        cols = np.where(np.any(m2, axis=0))[0]

        if rows.size == 0 or cols.size == 0:
            return ds.isel(y=slice(0, 0), x=slice(0, 0))

        return ds.isel(
            y=slice(int(rows[0]), int(rows[-1]) + 1),
            x=slice(int(cols[0]), int(cols[-1]) + 1),
        )

    out_list: list[xr.Dataset] = []

    for ds in _as_field_list(f):
        if "nonzero" in opts_l and float(cut) == 0.0:
            out = _nonzero_crop(ds)

            out_list.append(_with_history(out, "truncf(ans, 'nonzero')"))

            continue

        ny = int(ds.sizes.get("y", 0))

        nx = int(ds.sizes.get("x", 0))

        if ny == 0 or nx == 0:
            out_list.append(ds)

            continue

        cut_m = _to_mesh_cut(ds, cut)

        side = min(nx, ny)

        x0 = (nx - side) // 2

        y0 = (ny - side) // 2

        x1 = x0 + side

        y1 = y0 + side

        x0 += cut_m

        y0 += cut_m

        x1 -= cut_m

        y1 -= cut_m

        x0 = max(0, x0)

        y0 = max(0, y0)

        x1 = min(nx, x1)

        y1 = min(ny, y1)

        x1 = max(x1, x0)

        y1 = max(y1, y0)

        out = ds.isel(x=slice(x0, x1), y=slice(y0, y1))

        out_list.append(_with_history(out, f"truncf(ans, {cut}, {opts})"))

    return out_list if isinstance(f, list) else out_list[0]


def spatiotempcorrf(f: xr.Dataset, *opts: str) -> xr.Dataset:
    """Spatio-temporal correlation function for a scalar time series (PIVMAT-compatible).



    Port of PIVMAT's ``spatiotempcorrf.m``.



    Input must be a scalar dataset with variable ``w`` and dims ``(y,x,t)``.



    Options

    -------

    - 'full': use all possible X and T (noisy for large lags)

    - 'verbose': print progress

    """

    opt_l = {str(o).lower() for o in opts}

    verbose = any(o.startswith("verb") for o in opt_l)

    full = any(o.startswith("full") for o in opt_l)

    if not _is_scalar(f):
        raise ValueError("spatiotempcorrf requires a scalar dataset with variable 'w'")

    if "t" not in f.dims:
        raise ValueError("spatiotempcorrf requires a time dimension 't'")

    w = np.asarray(f["w"].values, dtype=float)

    _ny, nx, nt = w.shape

    x = np.asarray(f["x"].values, dtype=float)

    dx = float(x[1] - x[0]) if x.size >= 2 else 1.0

    if full:
        T = np.arange(nt, dtype=int)

        X = np.arange(nx, dtype=int)

    else:
        T = np.arange(nt // 2 + 1, dtype=int)

        X = np.arange(nx // 2 + 1, dtype=int)

    corpos = np.zeros((X.size, T.size), dtype=float)

    corneg = np.zeros((X.size, T.size), dtype=float)

    for it, lagT in enumerate(T):
        if verbose:
            print(f"{(it + 1) / max(1, T.size) * 100:.1f}%", end=", ")

        for ix, lagX in enumerate(X):
            acc_p = 0.0

            acc_n = 0.0

            for j in range(nt - lagT):
                a = w[:, : nx - lagX, j]

                b = w[:, lagX:, j + lagT]

                acc_p += float(np.mean(a * b))

                a2 = w[:, lagX:, j]

                b2 = w[:, : nx - lagX, j + lagT]

                acc_n += float(np.mean(a2 * b2))

            corpos[ix, it] = acc_p

            corneg[ix, it] = acc_n

    if verbose:
        print("\n")

    cor = np.vstack([corneg[:0:-1, :], corpos])

    # Normalize by C(0,0)

    cor = cor / float(cor[X.size - 1, 0])

    Xlags = dx * np.concatenate([-X[:0:-1], X]).astype(float)

    return xr.Dataset(
        data_vars={"cor": (("X", "T"), cor)},
        coords={"X": ("X", Xlags), "T": ("T", T.astype(float))},
        attrs={
            "unitX": f["x"].attrs.get("units", ""),
            "unitcor": f"({f['w'].attrs.get('units', '')})^2",
        },
    )


def statf(s: xr.Dataset | list[xr.Dataset], maxorder: int = 6):
    """Statistics of a vector/scalar field (PIVMAT-compatible).



    Port of PIVMAT's ``statf.m``.



    - Zeros are treated as invalid and excluded.

    - For vector datasets, returns one dict per component (u, v).

    """

    maxorder = int(maxorder)

    if maxorder <= 0:
        raise ValueError("maxorder must be positive")

    fields = _as_field_list(s)

    if len(fields) == 0:
        raise ValueError("Empty input")

    ds0 = fields[0]

    if _is_vector(ds0):
        su = statf([d[["u"]].rename({"u": "w"}) for d in fields], maxorder)

        sv = statf([d[["v"]].rename({"v": "w"}) for d in fields], maxorder)

        return su, sv

    if not _is_scalar(ds0):
        raise ValueError("statf expects a vector (u,v) or scalar (w) Dataset")

    # Stack all samples across space and time.

    vecs: list[np.ndarray] = []

    zeros = 0

    for ds in fields:
        w = np.asarray(ds["w"].values, dtype=float)

        vec = w.ravel()

        zeros += int(np.sum(vec == 0))

        vecs.append(vec)

    f_vect = np.concatenate(vecs)

    nz = f_vect != 0

    f_vect = f_vect[nz]

    if f_vect.size == 0:
        f_vect = np.asarray([0.0], dtype=float)

    mean = float(np.mean(f_vect))

    std = float(np.std(f_vect, ddof=0))

    rms = float(np.sqrt(np.mean(f_vect**2)))

    stat: dict[str, object] = {
        "mean": mean,
        "std": std,
        "rms": rms,
        "min": float(np.min(f_vect)),
        "max": float(np.max(f_vect)),
        "nfields": len(fields),
        "n": int(f_vect.size),
        "zeros": int(zeros),
        "mom": np.zeros(maxorder, dtype=float),
        "momabs": np.zeros(maxorder, dtype=float),
        "cmom": np.zeros(maxorder, dtype=float),
        "cmomabs": np.zeros(maxorder, dtype=float),
    }

    for order in range(1, maxorder + 1):
        stat["cmom"][order - 1] = float(np.mean((f_vect - mean) ** order))

        stat["cmomabs"][order - 1] = float(np.mean(np.abs(f_vect - mean) ** order))

        stat["mom"][order - 1] = float(np.mean(f_vect**order))

        stat["momabs"][order - 1] = float(np.mean(np.abs(f_vect) ** order))

    if maxorder >= 3 and float(stat["mom"][1]) != 0.0:
        stat["skewness"] = float(stat["mom"][2] / (stat["mom"][1] ** 1.5))

        stat["flatness"] = float(stat["mom"][3] / (stat["mom"][1] ** 2))

        stat["skewnessc"] = float(stat["cmom"][2] / (stat["cmom"][1] ** 1.5))

        stat["flatnessc"] = float(stat["cmom"][3] / (stat["cmom"][1] ** 2))

    stat["history"] = ["statf(ans)"]

    return stat


def stresstensor(v: xr.Dataset | list[xr.Dataset]):
    """Reynolds stress tensor (PIVMAT-compatible).



    Port of PIVMAT's ``stresstensor.m`` for 2-component vector datasets.



    Returns

    -------

    tuple

        ``(t, b)`` where ``t`` is the stress tensor and ``b`` the deviatoric tensor.

    """

    fields = _as_field_list(v)

    if len(fields) == 0:
        raise ValueError("Empty input")

    ds0 = fields[0]

    if not _is_vector(ds0):
        raise ValueError(
            "stresstensor requires a vector dataset with variables 'u' and 'v'"
        )

    u = np.concatenate([np.asarray(d["u"].values, dtype=float).ravel() for d in fields])

    w = np.concatenate([np.asarray(d["v"].values, dtype=float).ravel() for d in fields])

    valid = (u != 0) & (w != 0) & np.isfinite(u) & np.isfinite(w)

    if not np.any(valid):
        t = np.zeros((2, 2), dtype=float)

        b = np.zeros((2, 2), dtype=float)

        return t, b

    u = u[valid]

    w = w[valid]

    t = np.zeros((2, 2), dtype=float)

    t[0, 0] = float(np.mean(u * u))

    t[1, 1] = float(np.mean(w * w))

    t[0, 1] = t[1, 0] = float(np.mean(u * w))

    tr = float(np.trace(t))

    if tr == 0.0:
        b = np.zeros_like(t)

    else:
        b = t / tr - np.eye(2) / 2.0

    return t, b


def subsbr(
    f: xr.Dataset | list[xr.Dataset], r0: ArrayLike | None = None
) -> xr.Dataset | list[xr.Dataset]:
    """Subtract the mean solid-body rotation (PIVMAT-compatible)."""

    out_list: list[xr.Dataset] = []

    for ds in _as_field_list(f):
        if not _is_vector(ds):
            raise ValueError(
                "subsbr requires a vector dataset with variables 'u' and 'v'"
            )

        x = np.asarray(ds["x"].values, dtype=float)

        y = np.asarray(ds["y"].values, dtype=float)

        if r0 is None:
            r0x = 0.5 * (float(x[0]) + float(x[-1]))

            r0y = 0.5 * (float(y[0]) + float(y[-1]))

        else:
            rr = np.asarray(r0, dtype=float).ravel()

            r0x, r0y = float(rr[0]), float(rr[1])

        # Mean vorticity over space/time

        u = np.asarray(ds["u"].values, dtype=float)

        v = np.asarray(ds["v"].values, dtype=float)

        dx = float(x[1] - x[0]) if x.size >= 2 else 1.0

        dy = float(y[1] - y[0]) if y.size >= 2 else 1.0

        x_units = str(ds["x"].attrs.get("units", "")).lower()

        scale = 1000.0 if "mm" in x_units else 1.0

        dx_m = dx / scale

        dy_m = dy / scale

        dvdx = np.gradient(v, dx_m, axis=1, edge_order=1)

        dudy = np.gradient(u, dy_m, axis=0, edge_order=1)

        rot = dvdx - dudy

        meanrot = float(np.nanmean(rot))

        ycol = ((y[:, None] - r0y) / scale).astype(float)  # (ny,1)

        xrow = ((x[None, :] - r0x) / scale).astype(float)  # (1,nx)

        sbr_u = np.broadcast_to(-ycol * meanrot / 2.0, (y.size, x.size))

        sbr_v = np.broadcast_to(+xrow * meanrot / 2.0, (y.size, x.size))

        out = ds.copy(deep=True)

        out["u"] = out["u"] - xr.DataArray(sbr_u[:, :, None], dims=("y", "x", "t"))

        out["v"] = out["v"] - xr.DataArray(sbr_v[:, :, None], dims=("y", "x", "t"))

        out_list.append(_with_history(out, f"subsbr(ans, [{r0x}, {r0y}])"))

    return out_list if isinstance(f, list) else out_list[0]


def _rotate_about(ds: xr.Dataset, theta_rad: float, x0: float, y0: float) -> xr.Dataset:

    if _nd_map_coordinates is None:
        raise ImportError("subsbr2 requires SciPy (scipy.ndimage.map_coordinates)")

    x = np.asarray(ds["x"].values, dtype=float)

    y = np.asarray(ds["y"].values, dtype=float)

    nx = x.size

    ny = y.size

    if nx < 2 or ny < 2:
        return ds

    dx = float(x[1] - x[0])

    dy = float(y[1] - y[0])

    # Target grid points

    xx, yy = np.meshgrid(x, y)

    # Antecedent (inverse rotation)

    ct = float(np.cos(theta_rad))

    st = float(np.sin(theta_rad))

    xa = x0 + (xx - x0) * ct - (yy - y0) * st

    ya = y0 + (xx - x0) * st + (yy - y0) * ct

    # Convert physical -> fractional indices

    ix = (xa - x[0]) / dx

    iy = (ya - y[0]) / dy

    coords = np.vstack([iy.ravel(), ix.ravel()])

    out = ds.copy(deep=True)

    for name in ("u", "v"):
        arr = np.asarray(ds[name].values, dtype=float)

        out_arr = np.zeros_like(arr)

        for ti in range(arr.shape[2]):
            samp = _nd_map_coordinates(
                arr[:, :, ti], coords, order=1, mode="constant", cval=0.0
            ).reshape(ny, nx)

            out_arr[:, :, ti] = samp

        out[name] = xr.DataArray(out_arr, dims=("y", "x", "t"), attrs=ds[name].attrs)

    # Rotate vector components

    u = out["u"].values

    v = out["v"].values

    out["u"].values[...] = u * ct - v * st

    out["v"].values[...] = u * st + v * ct

    return out


def subsbr2(
    f: xr.Dataset | list[xr.Dataset],
    dt: float = 1.0,
    r0: ArrayLike | None = None,
) -> xr.Dataset | list[xr.Dataset]:
    """Subtract mean rotation and compensate integrated camera rotation (PIVMAT-compatible)."""

    dt = float(dt)

    out_list: list[xr.Dataset] = []

    theta = 0.0

    for ds in _as_field_list(f):
        out = subsbr(ds, r0=r0)

        assert isinstance(out, xr.Dataset)

        # Recompute mean vorticity after subtraction (to match PIVMAT's integrated omega estimate).

        x = np.asarray(out["x"].values, dtype=float)

        y = np.asarray(out["y"].values, dtype=float)

        u = np.asarray(out["u"].values, dtype=float)

        v = np.asarray(out["v"].values, dtype=float)

        dx = float(x[1] - x[0]) if x.size >= 2 else 1.0

        dy = float(y[1] - y[0]) if y.size >= 2 else 1.0

        x_units = str(out["x"].attrs.get("units", "")).lower()

        scale = 1000.0 if "mm" in x_units else 1.0

        dx_m = dx / scale

        dy_m = dy / scale

        dvdx = (np.roll(v, -1, axis=1) - np.roll(v, 1, axis=1)) / (2.0 * dx_m)

        dudy = (np.roll(u, -1, axis=0) - np.roll(u, 1, axis=0)) / (2.0 * dy_m)

        meanrot = float(np.nanmean(dvdx - dudy))

        theta += (meanrot / 2.0) * dt

        if r0 is None:
            r0x = 0.5 * (float(x[0]) + float(x[-1]))

            r0y = 0.5 * (float(y[0]) + float(y[-1]))

        else:
            rr = np.asarray(r0, dtype=float).ravel()

            r0x, r0y = float(rr[0]), float(rr[1])

        out = _rotate_about(out, theta_rad=theta, x0=r0x, y0=r0y)

        out_list.append(_with_history(out, f"subsbr2(ans, {dt}, [{r0x}, {r0y}])"))

    return out_list if isinstance(f, list) else out_list[0]


def tempfilterf(v: xr.Dataset, indexpos: ArrayLike, *opts: str) -> xr.Dataset:
    """Fourier temporal filter of a vector/scalar time series (PIVMAT-compatible).



    Port of PIVMAT's ``tempfilterf.m``.



    Parameters

    ----------

    indexpos:

        Integer frequency index/indices (PIVMAT/Matlab 1-based indexing into FFT bins).



    Options

    -------

    - 'remove': remove specified indices instead of keeping them

    - 'complex': keep only positive frequencies (output may be complex)

    - 'phaseaverf': for single frequency index, phase-average one period

    """

    if "t" not in v.dims:
        raise ValueError("tempfilterf requires a time dimension 't'")

    nt = int(v.sizes["t"])

    if nt <= 0:
        raise ValueError("Empty time dimension")

    idx = np.asarray(indexpos, dtype=int).ravel()

    if idx.size == 0:
        raise ValueError("indexpos must be non-empty")

    if np.any(idx < 1) or np.any(idx > nt):
        raise ValueError("indexpos values must be in [1, len(t)]")

    opts_l = {str(o).lower() for o in opts}

    complex_mode = any(o.startswith("comp") for o in opts_l)

    remove = any(o.startswith("rem") for o in opts_l)

    idx0 = (idx - 1).astype(int)

    mask = np.zeros(nt, dtype=bool)

    if complex_mode:
        mask[idx0] = True

    else:
        neg = (-idx0) % nt

        mask[idx0] = True

        mask[neg] = True

    if remove:
        mask = ~mask

    def _filt(a: np.ndarray) -> np.ndarray:

        A = np.fft.fft(a, axis=2)

        A *= mask[None, None, :]

        out = np.fft.ifft(A, axis=2)

        return out if complex_mode else out.real

    out = v.copy(deep=True)

    if _is_vector(out):
        out["u"] = xr.DataArray(
            _filt(np.asarray(v["u"].values)), dims=("y", "x", "t"), attrs=v["u"].attrs
        )

        out["v"] = xr.DataArray(
            _filt(np.asarray(v["v"].values)), dims=("y", "x", "t"), attrs=v["v"].attrs
        )

    elif _is_scalar(out):
        out["w"] = xr.DataArray(
            _filt(np.asarray(v["w"].values)), dims=("y", "x", "t"), attrs=v["w"].attrs
        )

    else:
        raise ValueError("tempfilterf expects a vector (u,v) or scalar (w) Dataset")

    # Phase average option for a single index.

    if any(o.startswith("phase") for o in opts_l):
        if idx.size != 1:
            raise ValueError(
                "Option 'phaseaverf' works only with a scalar frequency index"
            )

        period = float(nt) / float(idx[0] - 1) if idx[0] > 1 else float(nt)

        out = out.piv.phaseaverf(period)  # type: ignore[attr-defined]

        if complex_mode:
            omega = 2.0 * np.pi / period

            t = np.arange(out.sizes["t"], dtype=float)

            ph = np.exp(-1j * omega * t)

            if _is_vector(out):
                out["u"] = out["u"] * xr.DataArray(ph, dims=("t",))

                out["v"] = out["v"] * xr.DataArray(ph, dims=("t",))

                out = out.isel(t=[0]).copy(deep=True)

                out["u"] = out["u"].mean(dim="t")

                out["v"] = out["v"].mean(dim="t")

            else:
                out["w"] = out["w"] * xr.DataArray(ph, dims=("t",))

                out = out.isel(t=[0]).copy(deep=True)

                out["w"] = out["w"].mean(dim="t")

    return _with_history(out, f"tempfilterf(ans, {idx.tolist()})")


def surfheight(
    dr: xr.Dataset | list[xr.Dataset],
    h0: float,
    H: float = np.inf,
    n: float = 1.33,
    ctr: ArrayLike | None = None,
    *opts: str,
) -> xr.Dataset | list[xr.Dataset]:
    """Surface height reconstruction for FS-SS (PIVMAT-compatible, simplified).



    Port of PIVMAT's ``surfheight.m``.



    This implementation reconstructs height from gradients using a Fourier Poisson solver

    (periodic boundary assumption). It supports the main options:

    - 'submean'

    - 'nosetzero'

    - 'remap' (requires SciPy)

    """

    h0 = float(h0)

    H = float(H)

    n = float(n)

    opts_l = {str(o).lower() for o in opts}

    submean = any(o.startswith("subm") for o in opts_l)

    nosetzero = any(o.startswith("nose") for o in opts_l)

    remap = any(o.startswith("rema") for o in opts_l)

    def _integrate_grad_fft(
        dhdx: np.ndarray, dhdy: np.ndarray, dx: float, dy: float
    ) -> np.ndarray:

        # Solve Laplacian(h) = d/dx dhdx + d/dy dhdy in Fourier space.

        ny, nx = dhdx.shape

        kx = 2.0 * np.pi * np.fft.fftfreq(nx, d=dx)

        ky = 2.0 * np.pi * np.fft.fftfreq(ny, d=dy)

        kx2d, ky2d = np.meshgrid(kx, ky)

        denom = kx2d * kx2d + ky2d * ky2d

        F = np.fft.fft2(dhdx)

        G = np.fft.fft2(dhdy)

        rhs = 1j * kx2d * F + 1j * ky2d * G

        Hhat = np.zeros_like(rhs)

        mask = denom != 0

        Hhat[mask] = -rhs[mask] / denom[mask]

        h = np.fft.ifft2(Hhat).real

        return h

    out_fields: list[xr.Dataset] = []

    for ds in _as_field_list(dr):
        if not _is_vector(ds):
            raise ValueError(
                "surfheight expects a vector dataset with variables 'u' and 'v' (displacements)"
            )

        x = np.asarray(ds["x"].values, dtype=float)

        y = np.asarray(ds["y"].values, dtype=float)

        dx = abs(float(x[1] - x[0])) if x.size >= 2 else 1.0

        dy = abs(float(y[1] - y[0])) if y.size >= 2 else 1.0

        if ctr is None:
            ctrx = float(np.mean(x))

            ctry = float(np.mean(y))

        else:
            cc = np.asarray(ctr, dtype=float).ravel()

            ctrx, ctry = float(cc[0]), float(cc[1])

        alpha = 1.0 - 1.0 / n

        factor = 1.0 / H - 1.0 / (alpha * h0)

        out = ds.isel(t=[0]).copy(deep=True)

        out = out.drop_vars(
            [v for v in out.data_vars if v not in {"u", "v", "chc"}], errors="ignore"
        )

        # Subtract mean displacement if requested.

        u = np.asarray(ds["u"].isel(t=0).values, dtype=float)

        v = np.asarray(ds["v"].isel(t=0).values, dtype=float)

        if submean:
            u = u - float(np.mean(u))

            v = v - float(np.mean(v))

        dhdx = u * factor

        dhdy = v * factor

        if remap:
            if _sp_griddata is None:
                raise ImportError(
                    "surfheight(...,'remap') requires SciPy (scipy.interpolate.griddata)"
                )

            yy, xx = np.meshgrid(y, x, indexing="ij")

            xxmes = (1.0 - h0 / H) * (xx + u - ctrx) + ctrx

            yymes = (1.0 - h0 / H) * (yy + v - ctry) + ctry

            pts = np.column_stack([xxmes.ravel(), yymes.ravel()])

            grid = (xx.ravel(), yy.ravel())

            dhdx = _sp_griddata(pts, dhdx.ravel(), grid, method="cubic").reshape(
                dhdx.shape
            )

            dhdy = _sp_griddata(pts, dhdy.ravel(), grid, method="cubic").reshape(
                dhdy.shape
            )

            dhdx = np.nan_to_num(dhdx, nan=0.0)

            dhdy = np.nan_to_num(dhdy, nan=0.0)

        h = _integrate_grad_fft(dhdx, dhdy, dx=dx, dy=dy)

        if not nosetzero:
            h = h - float(np.mean(h)) + h0

        # Return scalar dataset with 'w'

        out = out.drop_vars(["u", "v"], errors="ignore")

        out["w"] = xr.DataArray(
            h[:, :, None],
            dims=("y", "x", "t"),
            attrs={"units": ds["x"].attrs.get("units", ""), "standard_name": "height"},
        )

        out.attrs = dict(ds.attrs)

        out_fields.append(_with_history(out, f"surfheight(ans,{h0},{H},{n})"))

    return out_fields if isinstance(dr, list) else out_fields[0]


def _apply_2d_slices(ds: xr.Dataset, func, *args, **kwargs) -> np.ndarray:
    """Helper to apply a 2D spatial function over all time frames in a dataset."""

    u = np.asarray(ds["u"].values, dtype=float)

    v = np.asarray(ds["v"].values, dtype=float)

    x = np.asarray(ds["x"].values, dtype=float)

    y = np.asarray(ds["y"].values, dtype=float)

    dx = float(x[1] - x[0]) if x.size >= 2 else 1.0

    dy = float(y[1] - y[0]) if y.size >= 2 else 1.0

    is_3d = u.ndim == 3

    if is_3d:
        ny, nx, nt = u.shape

        out = np.zeros((ny, nx, nt), dtype=float)

        for ti in range(nt):
            out[:, :, ti] = func(u[:, :, ti], v[:, :, ti], dx, dy, *args, **kwargs)

        return out

    else:
        return func(u, v, dx, dy, *args, **kwargs)


def _gamma1_2d(
    u: np.ndarray, v: np.ndarray, dx: float, dy: float, radius: int = 3
) -> np.ndarray:
    """Vectorized calculation of Gamma1 on a 2D velocity grid."""

    ny, nx = u.shape

    r = int(radius)

    if r < 1 or ny <= 2 * r or nx <= 2 * r:
        return np.zeros_like(u)

    accum = np.zeros((ny - 2 * r, nx - 2 * r), dtype=float)

    n_pts = 0

    for dj in range(-r, r + 1):
        for di in range(-r, r + 1):
            if di == 0 and dj == 0:
                continue

            rx = di * dx

            ry = dj * dy

            dist = np.sqrt(rx**2 + ry**2)

            if dist > (r + 0.5) * max(dx, dy):
                continue

            n_pts += 1

            u_s = u[r + dj : ny - r + dj, r + di : nx - r + di]

            v_s = v[r + dj : ny - r + dj, r + di : nx - r + di]

            speed = np.sqrt(u_s**2 + v_s**2)

            cross = rx * v_s - ry * u_s

            with np.errstate(divide="ignore", invalid="ignore"):
                sin_th = np.where(speed > 1e-12, cross / (dist * speed), 0.0)

                sin_th = np.nan_to_num(sin_th, nan=0.0)

            accum += sin_th

    g1 = np.zeros((ny, nx), dtype=float)

    if n_pts > 0:
        g1[r : ny - r, r : nx - r] = accum / n_pts

    return g1


def _gamma2_2d(
    u: np.ndarray, v: np.ndarray, dx: float, dy: float, radius: int = 3
) -> np.ndarray:
    """Vectorized calculation of Galilean-invariant Gamma2 on a 2D velocity grid."""

    ny, nx = u.shape

    r = int(radius)

    if r < 1 or ny <= 2 * r or nx <= 2 * r:
        return np.zeros_like(u)

    u_sum = np.zeros((ny - 2 * r, nx - 2 * r), dtype=float)

    v_sum = np.zeros((ny - 2 * r, nx - 2 * r), dtype=float)

    valid_count = np.zeros((ny - 2 * r, nx - 2 * r), dtype=float)

    offsets = []

    for dj in range(-r, r + 1):
        for di in range(-r, r + 1):
            rx = di * dx

            ry = dj * dy

            dist = np.sqrt(rx**2 + ry**2)

            if dist > (r + 0.5) * max(dx, dy):
                continue

            offsets.append((di, dj, rx, ry, dist))

            u_s = u[r + dj : ny - r + dj, r + di : nx - r + di]

            v_s = v[r + dj : ny - r + dj, r + di : nx - r + di]

            mask_fin = np.isfinite(u_s) & np.isfinite(v_s)

            u_sum += np.where(mask_fin, u_s, 0.0)

            v_sum += np.where(mask_fin, v_s, 0.0)

            valid_count += mask_fin.astype(float)

    with np.errstate(divide="ignore", invalid="ignore"):
        u_mean = np.where(valid_count > 0, u_sum / valid_count, 0.0)

        v_mean = np.where(valid_count > 0, v_sum / valid_count, 0.0)

    accum = np.zeros((ny - 2 * r, nx - 2 * r), dtype=float)

    n_pts = 0

    for di, dj, rx, ry, dist in offsets:
        if di == 0 and dj == 0:
            continue

        n_pts += 1

        u_s = u[r + dj : ny - r + dj, r + di : nx - r + di]

        v_s = v[r + dj : ny - r + dj, r + di : nx - r + di]

        u_rel = u_s - u_mean

        v_rel = v_s - v_mean

        speed_rel = np.sqrt(u_rel**2 + v_rel**2)

        cross = rx * v_rel - ry * u_rel

        with np.errstate(divide="ignore", invalid="ignore"):
            sin_th = np.where(speed_rel > 1e-12, cross / (dist * speed_rel), 0.0)

            sin_th = np.nan_to_num(sin_th, nan=0.0)

        accum += sin_th

    g2 = np.zeros((ny, nx), dtype=float)

    if n_pts > 0:
        g2[r : ny - r, r : nx - r] = accum / n_pts

    return g2


def _vorticity_circulation_2d(
    u: np.ndarray, v: np.ndarray, dx: float, dy: float, radius: int = 1
) -> np.ndarray:
    """Vectorized calculation of circulation vorticity via closed loop integration."""

    ny, nx = u.shape

    r = int(radius)

    if r < 1 or ny <= 2 * r or nx <= 2 * r:
        return np.zeros_like(u)

    w_x = np.ones(2 * r + 1, dtype=float)

    w_x[0] = 0.5

    w_x[-1] = 0.5

    w_y = np.ones(2 * r + 1, dtype=float)

    w_y[0] = 0.5

    w_y[-1] = 0.5

    bot_integral = np.zeros((ny - 2 * r, nx - 2 * r), dtype=float)

    top_integral = np.zeros((ny - 2 * r, nx - 2 * r), dtype=float)

    for k, di in enumerate(range(-r, r + 1)):
        bot_integral += w_x[k] * np.nan_to_num(
            u[0 : ny - 2 * r, r + di : nx - r + di], nan=0.0
        )

        top_integral += w_x[k] * np.nan_to_num(
            u[2 * r : ny, r + di : nx - r + di], nan=0.0
        )

    bot_integral *= dx

    top_integral *= dx

    right_integral = np.zeros((ny - 2 * r, nx - 2 * r), dtype=float)

    left_integral = np.zeros((ny - 2 * r, nx - 2 * r), dtype=float)

    for k, dj in enumerate(range(-r, r + 1)):
        right_integral += w_y[k] * np.nan_to_num(
            v[r + dj : ny - r + dj, 2 * r : nx], nan=0.0
        )

        left_integral += w_y[k] * np.nan_to_num(
            v[r + dj : ny - r + dj, 0 : nx - 2 * r], nan=0.0
        )

    right_integral *= dy

    left_integral *= dy

    gamma = bot_integral + right_integral - top_integral - left_integral

    area = (2 * r * dx) * (2 * r * dy)

    w_circ = np.zeros((ny, nx), dtype=float)

    w_circ[r : ny - r, r : nx - r] = gamma / area

    return w_circ


def _q_criterion_2d(u: np.ndarray, v: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Calculates Hunt's Q-criterion in 2D."""

    dudx = np.gradient(u, dx, axis=1)

    dudy = np.gradient(u, dy, axis=0)

    dvdx = np.gradient(v, dx, axis=1)

    dvdy = np.gradient(v, dy, axis=0)

    return -0.5 * (dudx**2 + dvdy**2 + 2.0 * dudy * dvdx)


def _okubo_weiss_2d(u: np.ndarray, v: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Calculates Okubo-Weiss parameter in 2D."""

    dudx = np.gradient(u, dx, axis=1)

    dudy = np.gradient(u, dy, axis=0)

    dvdx = np.gradient(v, dx, axis=1)

    dvdy = np.gradient(v, dy, axis=0)

    sn = dudx - dvdy

    ss = dvdx + dudy

    omega = dvdx - dudy

    return sn**2 + ss**2 - omega**2


def gamma1(ds: xr.Dataset, radius: int = 3, name: str = "gamma1") -> xr.Dataset:
    """Calculates the Gamma1 vortex criterion (normalized angular momentum).



    Gamma1 identifies vortex centers where abs(Gamma1) >= 2/pi (~0.6366),

    reaching +/-1 at ideal vortex cores.



    Args:

        ds (xr.Dataset): Velocity field containing 'u', 'v', 'x', 'y' (and optional 't').

        radius (int): Stencil radius in grid points. Defaults to 3.

        name (str): Variable name for the output field. Defaults to 'gamma1'.



    Returns:

        xr.Dataset: Dataset with new Gamma1 variable.

    """

    warn_if_overwriting_scalar(ds, name)

    out_arr = _apply_2d_slices(ds, _gamma1_2d, radius=radius)

    out = ds.copy(deep=False)

    dims = ("y", "x", "t") if "t" in ds.dims else ("y", "x")

    out[name] = xr.DataArray(out_arr, dims=dims, coords=ds.coords)

    out[name].attrs["standard_name"] = "Gamma 1"

    out[name].attrs["units"] = "dimensionless"

    out[name].attrs["radius"] = radius

    return out


def gamma2(ds: xr.Dataset, radius: int = 3, name: str = "gamma2") -> xr.Dataset:
    """Calculates the Galilean-invariant Gamma2 vortex identification criterion.



    Gamma2 identifies vortex core boundaries where abs(Gamma2) >= 2/pi (~0.6366),

    remaining invariant under uniform background convection.



    Args:

        ds (xr.Dataset): Velocity field containing 'u', 'v', 'x', 'y' (and optional 't').

        radius (int): Stencil radius in grid points. Defaults to 3.

        name (str): Variable name for the output field. Defaults to 'gamma2'.



    Returns:

        xr.Dataset: Dataset with new Gamma2 variable.

    """

    warn_if_overwriting_scalar(ds, name)

    out_arr = _apply_2d_slices(ds, _gamma2_2d, radius=radius)

    out = ds.copy(deep=False)

    dims = ("y", "x", "t") if "t" in ds.dims else ("y", "x")

    out[name] = xr.DataArray(out_arr, dims=dims, coords=ds.coords)

    out[name].attrs["standard_name"] = "Gamma 2"

    out[name].attrs["units"] = "dimensionless"

    out[name].attrs["radius"] = radius

    return out


def vorticity_circulation(
    ds: xr.Dataset, radius: int = 1, name: str = "w"
) -> xr.Dataset:
    """Calculates noise-robust vorticity via closed contour circulation integral.



    Args:

        ds (xr.Dataset): Velocity field containing 'u', 'v', 'x', 'y' (and optional 't').

        radius (int): Integration loop radius in grid points. Defaults to 1.

        name (str): Variable name for the output field. Defaults to 'w'.



    Returns:

        xr.Dataset: Dataset with circulation-based vorticity scalar field.

    """

    warn_if_overwriting_scalar(ds, name)

    out_arr = _apply_2d_slices(ds, _vorticity_circulation_2d, radius=radius)

    out = ds.copy(deep=False)

    dims = ("y", "x", "t") if "t" in ds.dims else ("y", "x")

    out[name] = xr.DataArray(out_arr, dims=dims, coords=ds.coords)

    out[name].attrs["standard_name"] = "vorticity_circulation"

    out[name].attrs["units"] = "1/s"

    out[name].attrs["radius"] = radius

    return out


def q_criterion(ds: xr.Dataset, name: str = "Q") -> xr.Dataset:
    """Calculates Hunt's Q-criterion for vortex core identification.



    Regions with Q > 0 indicate rotation-dominated vortex cores.



    Args:

        ds (xr.Dataset): Velocity field containing 'u', 'v', 'x', 'y' (and optional 't').

        name (str): Variable name for the output field. Defaults to 'Q'.



    Returns:

        xr.Dataset: Dataset with Q-criterion scalar field.

    """

    warn_if_overwriting_scalar(ds, name)

    out_arr = _apply_2d_slices(ds, _q_criterion_2d)

    out = ds.copy(deep=False)

    dims = ("y", "x", "t") if "t" in ds.dims else ("y", "x")

    out[name] = xr.DataArray(out_arr, dims=dims, coords=ds.coords)

    out[name].attrs["standard_name"] = "Q_criterion"

    out[name].attrs["units"] = "1/s^2"

    return out


def okubo_weiss(ds: xr.Dataset, name: str = "Q_ow") -> xr.Dataset:
    """Calculates the Okubo-Weiss criterion for vortex identification.



    Regions with Q_ow < 0 indicate vortex cores dominated by rotation over strain.



    Args:

        ds (xr.Dataset): Velocity field containing 'u', 'v', 'x', 'y' (and optional 't').

        name (str): Variable name for the output field. Defaults to 'Q_ow'.



    Returns:

        xr.Dataset: Dataset with Okubo-Weiss scalar field.

    """

    warn_if_overwriting_scalar(ds, name)

    out_arr = _apply_2d_slices(ds, _okubo_weiss_2d)

    out = ds.copy(deep=False)

    dims = ("y", "x", "t") if "t" in ds.dims else ("y", "x")

    out[name] = xr.DataArray(out_arr, dims=dims, coords=ds.coords)

    out[name].attrs["standard_name"] = "okubo_weiss"

    out[name].attrs["units"] = "1/s^2"

    return out


def Γ1_moving_window_function(
    fWin: xr.Dataset,
    n: int,
) -> xr.DataArray:
    """Legacy moving-window function for Γ1 calculation."""

    xcoords = fWin.get("xCoordinates", fWin.get("x"))

    ycoords = fWin.get("yCoordinates", fWin.get("y"))

    def _center_scalar(arr: xr.DataArray) -> float:

        if arr is None:
            return 0.0

        if "rollWx" in arr.dims and "rollWy" in arr.dims:
            sel = arr.isel(rollWx=n, rollWy=n)

        elif len(arr.dims) >= 2:
            sel = arr.isel(
                {
                    arr.dims[0]: min(n, arr.shape[0] - 1),
                    arr.dims[1]: min(n, arr.shape[1] - 1),
                }
            )

        else:
            sel = arr

        for d in list(sel.dims):
            sel = sel.isel({d: 0})

        return float(np.asarray(sel.values).reshape(-1)[0])

    cx = _center_scalar(xcoords)

    cy = _center_scalar(ycoords)

    PMx = (
        np.subtract(np.asarray(xcoords.to_numpy(), dtype=float), cx)
        if xcoords is not None
        else 0.0
    )

    PMy = (
        np.subtract(np.asarray(ycoords.to_numpy(), dtype=float), cy)
        if ycoords is not None
        else 0.0
    )

    u = np.asarray(fWin["u"].to_numpy(), dtype=float)

    v = np.asarray(fWin["v"].to_numpy(), dtype=float)

    num = PMx * v - PMy * u

    denom = np.hypot(PMx, PMy) * np.hypot(u, v)

    with np.errstate(divide="ignore", invalid="ignore"):
        values = np.divide(
            num,
            denom,
            out=np.full_like(num, np.nan, dtype=float),
            where=(denom != 0),
        )

    valid = np.isfinite(values)

    val = float(values[valid].mean()) if np.any(valid) else 0.0

    return xr.DataArray(val).fillna(0.0)


def Γ2_moving_window_function(
    fWin: xr.Dataset,
    n: int,
) -> xr.DataArray:
    """Legacy moving-window function for Γ2 calculation."""

    xcoords = fWin.get("xCoordinates", fWin.get("x"))

    ycoords = fWin.get("yCoordinates", fWin.get("y"))

    def _center_scalar(arr: xr.DataArray) -> float:

        if arr is None:
            return 0.0

        if "rollWx" in arr.dims and "rollWy" in arr.dims:
            sel = arr.isel(rollWx=n, rollWy=n)

        elif len(arr.dims) >= 2:
            sel = arr.isel(
                {
                    arr.dims[0]: min(n, arr.shape[0] - 1),
                    arr.dims[1]: min(n, arr.shape[1] - 1),
                }
            )

        else:
            sel = arr

        for d in list(sel.dims):
            sel = sel.isel({d: 0})

        return float(np.asarray(sel.values).reshape(-1)[0])

    cx = _center_scalar(xcoords)

    cy = _center_scalar(ycoords)

    PMx = (
        np.subtract(np.asarray(xcoords.to_numpy(), dtype=float), cx)
        if xcoords is not None
        else 0.0
    )

    PMy = (
        np.subtract(np.asarray(ycoords.to_numpy(), dtype=float), cy)
        if ycoords is not None
        else 0.0
    )

    u = np.asarray(fWin["u"].to_numpy(), dtype=float)

    v = np.asarray(fWin["v"].to_numpy(), dtype=float)

    finite_u = np.isfinite(u)

    finite_v = np.isfinite(v)

    u_mean = float(u[finite_u].mean()) if np.any(finite_u) else 0.0

    v_mean = float(v[finite_v].mean()) if np.any(finite_v) else 0.0

    uDif = u - u_mean

    vDif = v - v_mean

    num = PMx * vDif - PMy * uDif

    denom = np.hypot(PMx, PMy) * np.hypot(uDif, vDif)

    with np.errstate(divide="ignore", invalid="ignore"):
        values = np.divide(
            num,
            denom,
            out=np.full_like(num, np.nan, dtype=float),
            where=(denom != 0),
        )

    valid = np.isfinite(values)

    val = float(values[valid].mean()) if np.any(valid) else 0.0

    return xr.DataArray(val).fillna(0.0)


# ==============================================================================

# Work Package 3: Gradient Calculus, Spatial Filtering & Masking

# ==============================================================================


def _normalized_median_test_2d(
    u: np.ndarray,
    v: np.ndarray,
    radius: int = 1,
    threshold: float = 2.0,
    epsilon: float = 0.1,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Vectorized Westerweel & Scarano (2005) Normalized Median Test for 2D fields.



    Parameters

    ----------

    u, v : np.ndarray

        2D velocity component arrays of shape (ny, nx).

    radius : int

        Neighborhood radius in grid cells (default 1 for 3x3 window).

    threshold : float

        Outlier detection threshold for normalized residual (default 2.0).

    epsilon : float

        Minimum noise level in velocity units (default 0.1).

    valid_mask : np.ndarray, optional

        Boolean mask of existing valid vectors (True=valid, False=masked/invalid).



    Returns

    -------

    np.ndarray

        Boolean outlier mask of shape (ny, nx) where True indicates detected outlier.

    """

    from numpy.lib.stride_tricks import sliding_window_view

    ny, nx = u.shape

    r = int(radius)

    if r < 1:
        raise ValueError("radius must be at least 1")

    u_work = u.astype(float, copy=True)

    v_work = v.astype(float, copy=True)

    if valid_mask is not None:
        u_work[~valid_mask] = np.nan

        v_work[~valid_mask] = np.nan

    u_pad = np.pad(u_work, r, mode="edge")

    v_pad = np.pad(v_work, r, mode="edge")

    win_u = sliding_window_view(u_pad, (2 * r + 1, 2 * r + 1))

    win_v = sliding_window_view(v_pad, (2 * r + 1, 2 * r + 1))

    k_size = (2 * r + 1) ** 2

    win_u_flat = win_u.reshape(ny, nx, k_size).copy()

    win_v_flat = win_v.reshape(ny, nx, k_size).copy()

    center_idx = (2 * r + 1) * r + r

    mask_neigh = np.ones(k_size, dtype=bool)

    mask_neigh[center_idx] = False

    neigh_u = win_u_flat[:, :, mask_neigh]

    neigh_v = win_v_flat[:, :, mask_neigh]

    with np.errstate(all="ignore"):
        u_med = np.nanmedian(neigh_u, axis=-1)

        v_med = np.nanmedian(neigh_v, axis=-1)

        res_neigh_u = np.abs(neigh_u - u_med[:, :, None])

        res_neigh_v = np.abs(neigh_v - v_med[:, :, None])

        r_u_med = np.nanmedian(res_neigh_u, axis=-1)

        r_v_med = np.nanmedian(res_neigh_v, axis=-1)

        r_u_star = np.abs(u_work - u_med) / (r_u_med + epsilon)

        r_v_star = np.abs(v_work - v_med) / (r_v_med + epsilon)

        r_star = np.sqrt(r_u_star**2 + r_v_star**2)

        outlier_mask = np.nan_to_num(r_star, nan=np.inf) > threshold

    return outlier_mask


def normalized_median_test(
    ds: xr.Dataset,
    radius: int = 1,
    threshold: float = 2.0,
    epsilon: float = 0.1,
    name_mask: str | None = None,
) -> xr.Dataset:
    """Applies the Westerweel & Scarano (2005) Normalized Median Test to detect outliers.



    Flags detected spurious vectors by setting `chc = 0` (or updating `name_mask`).



    Parameters

    ----------

    ds : xr.Dataset

        Canonical velocity field containing 'u', 'v', 'x', 'y' (and optional 't', 'chc').

    radius : int

        Neighborhood radius in grid units (default 1 for 3x3 neighborhood).

    threshold : float

        Outlier threshold (default 2.0).

    epsilon : float

        Noise floor parameter in velocity units (default 0.1).

    name_mask : str, optional

        Optional variable name to store boolean outlier mask in the dataset.



    Returns

    -------

    xr.Dataset

        Updated dataset with flagged vectors in 'chc' (and optional mask variable).

    """

    out = ds.copy(deep=True)

    has_t = "t" in out.dims

    def _process_2d(
        u_2d: np.ndarray, v_2d: np.ndarray, chc_2d: np.ndarray | None
    ) -> tuple[np.ndarray, np.ndarray]:

        valid_mask = (
            (chc_2d > 0)
            if chc_2d is not None
            else np.isfinite(u_2d) & np.isfinite(v_2d)
        )

        is_outlier = _normalized_median_test_2d(
            u_2d,
            v_2d,
            radius=radius,
            threshold=threshold,
            epsilon=epsilon,
            valid_mask=valid_mask,
        )

        new_chc = (
            chc_2d.copy() if chc_2d is not None else np.ones_like(u_2d, dtype=float)
        )

        new_chc[is_outlier] = 0.0

        return is_outlier, new_chc

    if has_t:
        n_frames = out.sizes["t"]

        outlier_arr = np.zeros(out["u"].shape, dtype=bool)

        chc_arr = np.ones(out["u"].shape, dtype=float)

        has_chc = "chc" in out.data_vars

        for i in range(n_frames):
            u_i = out["u"].isel(t=i).to_numpy()

            v_i = out["v"].isel(t=i).to_numpy()

            chc_i = out["chc"].isel(t=i).to_numpy() if has_chc else None

            outl_i, chc_i_new = _process_2d(u_i, v_i, chc_i)

            outlier_arr[:, :, i] = outl_i

            chc_arr[:, :, i] = chc_i_new

        dims = ("y", "x", "t")

    else:
        u_2d = out["u"].to_numpy()

        v_2d = out["v"].to_numpy()

        chc_2d = out["chc"].to_numpy() if "chc" in out.data_vars else None

        outlier_arr, chc_arr = _process_2d(u_2d, v_2d, chc_2d)

        dims = ("y", "x")

    out["chc"] = xr.DataArray(chc_arr, dims=dims, coords=out.coords)

    out["chc"].attrs["standard_name"] = "confidence_flag"

    if name_mask:
        out[name_mask] = xr.DataArray(outlier_arr, dims=dims, coords=out.coords)

        out[name_mask].attrs["standard_name"] = "outlier_mask"

    return out


def clean(
    ds: xr.Dataset,
    method: str = "normalized_median",
    threshold: float = 2.0,
    epsilon: float = 0.1,
    inpaint_method: int | str = 0,
    radius: int = 1,
) -> xr.Dataset:
    """Detects spurious velocity outliers and inpaints missing/flagged vectors.



    Parameters

    ----------

    ds : xr.Dataset

        PIV velocity dataset.

    method : str

        Outlier detection method: 'normalized_median' (default) or 'mask' (existing chc <= 0 or NaNs).

    threshold : float

        Outlier threshold for normalized median test (default 2.0).

    epsilon : float

        Noise floor parameter for normalized median test (default 0.1).

    inpaint_method : int or str

        Inpainting scheme passed to `inpaint_missing_2d` (0=harmonic/Laplacian, 1=nearest, 2=linear).

    radius : int

        Stencil radius for median test (default 1).



    Returns

    -------

    xr.Dataset

        Cleaned dataset with outliers replaced by smooth interpolation.

    """

    m_str = str(method).lower()

    if m_str in ("normalized_median", "nmt", "median"):
        flagged_ds = normalized_median_test(
            ds, radius=radius, threshold=threshold, epsilon=epsilon
        )

    else:
        flagged_ds = ds.copy(deep=True)

    method_int = 0

    if isinstance(inpaint_method, str):
        inpaint_s = inpaint_method.lower()

        if inpaint_s.startswith("near"):
            method_int = 1

        elif inpaint_s.startswith("lin"):
            method_int = 2

        else:
            method_int = 0

    else:
        method_int = int(inpaint_method)

    out = flagged_ds.copy(deep=True)

    has_t = "t" in out.dims

    def _inpaint_slice(
        u_2d: np.ndarray, v_2d: np.ndarray, chc_2d: np.ndarray | None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:

        u_corrupt = u_2d.astype(float, copy=True)

        v_corrupt = v_2d.astype(float, copy=True)

        if chc_2d is not None:
            bad = (chc_2d <= 0) | ~np.isfinite(u_corrupt) | ~np.isfinite(v_corrupt)

        else:
            bad = ~np.isfinite(u_corrupt) | ~np.isfinite(v_corrupt)

        u_corrupt[bad] = np.nan

        v_corrupt[bad] = np.nan

        u_clean = inpaint_missing_2d(u_corrupt, method=method_int, missing="nan")

        v_clean = inpaint_missing_2d(v_corrupt, method=method_int, missing="nan")

        chc_clean = np.ones_like(u_2d, dtype=float)

        return u_clean, v_clean, chc_clean

    if has_t:
        n_frames = out.sizes["t"]

        for i in range(n_frames):
            u_i = out["u"].isel(t=i).to_numpy()

            v_i = out["v"].isel(t=i).to_numpy()

            chc_i = out["chc"].isel(t=i).to_numpy() if "chc" in out.data_vars else None

            u_c, v_c, chc_c = _inpaint_slice(u_i, v_i, chc_i)

            out["u"].values[:, :, i] = u_c

            out["v"].values[:, :, i] = v_c

            if "chc" in out.data_vars:
                out["chc"].values[:, :, i] = chc_c

    else:
        u_2d = out["u"].to_numpy()

        v_2d = out["v"].to_numpy()

        chc_2d = out["chc"].to_numpy() if "chc" in out.data_vars else None

        u_c, v_c, chc_c = _inpaint_slice(u_2d, v_2d, chc_2d)

        out["u"].values = u_c

        out["v"].values = v_c

        if "chc" in out.data_vars:
            out["chc"].values = chc_c

    return out


def smooth(
    ds: xr.Dataset,
    sigma: float | Sequence[float] = 1.0,
    method: str = "gaussian",
    **kwargs,
) -> xr.Dataset:
    """Applies spatial smoothing to velocity vector fields.



    Parameters

    ----------

    ds : xr.Dataset

        PIV velocity dataset.

    sigma : float or sequence of floats

        Filter kernel size (sigma for Gaussian, window size for median/boxcar, cutoff size for Butterworth).

    method : {'gaussian', 'median', 'boxcar', 'butterworth'}

        Smoothing algorithm (default 'gaussian').

    **kwargs : dict

        Additional arguments passed to filtering backend (e.g., order=2 for Butterworth).



    Returns

    -------

    xr.Dataset

        Smoothed dataset.

    """

    try:
        from scipy.ndimage import gaussian_filter, median_filter, uniform_filter

    except ImportError as exc:
        raise ImportError("smooth requires scipy.ndimage") from exc

    m = str(method).lower()

    out = ds.copy(deep=True)

    has_t = "t" in out.dims

    def _filter_2d(arr2: np.ndarray) -> np.ndarray:

        if m.startswith("gauss"):
            fs = (
                float(sigma)
                if not isinstance(sigma, (list, tuple))
                else float(sigma[0])
            )

            return gaussian_filter(arr2, sigma=fs, **kwargs)

        elif m.startswith("med"):
            size = (
                int(np.round(float(sigma)))
                if not isinstance(sigma, (list, tuple))
                else int(sigma[0])
            )

            if size % 2 == 0:
                size += 1

            return median_filter(arr2, size=max(1, size))

        elif m.startswith(("box", "uni", "flat")):
            size = (
                int(np.round(float(sigma)))
                if not isinstance(sigma, (list, tuple))
                else int(sigma[0])
            )

            return uniform_filter(arr2, size=max(1, size))

        elif m.startswith("butter"):
            fs = (
                float(sigma)
                if not isinstance(sigma, (list, tuple))
                else float(sigma[0])
            )

            order = float(kwargs.get("order", 2.0))

            ny, nx = arr2.shape

            pad_y = 1 if ny % 2 != 0 else 0

            pad_x = 1 if nx % 2 != 0 else 0

            if pad_y or pad_x:
                arr_pad = np.pad(arr2, ((0, pad_y), (0, pad_x)), mode="edge")

                res = bwfilter2d(arr_pad, filtsize=fs, order=order)

                return res[:ny, :nx]

            return bwfilter2d(arr2, filtsize=fs, order=order)

        else:
            raise ValueError(f"Unknown smoothing method: {method!r}")

    for var in ["u", "v"]:
        if var not in out.data_vars:
            continue

        if has_t:
            n_frames = out.sizes["t"]

            for i in range(n_frames):
                slice_arr = out[var].isel(t=i).to_numpy()

                out[var].values[:, :, i] = _filter_2d(slice_arr)

        else:
            slice_arr = out[var].to_numpy()

            out[var].values = _filter_2d(slice_arr)

    return out


def gradient_tensor(ds: xr.Dataset, return_components: bool = False) -> xr.Dataset:
    """Calculates velocity gradient tensor J, strain-rate tensor S, and principal strains.



    Computes:

    - Normal strain rates: s_xx = du/dx, s_yy = dv/dy

    - Shear strain rate: s_xy = 0.5 * (du/dy + dv/dx)

    - Principal strain rates: lambda_1, lambda_2

    - Maximum shear strain rate: max_shear = 0.5 * (lambda_1 - lambda_2)

    - Principal strain angle: strain_angle = 0.5 * atan2(2*s_xy, s_xx - s_yy)



    Parameters

    ----------

    ds : xr.Dataset

        PIV velocity dataset.

    return_components : bool

        If True, returns a new dataset containing only tensor components.

        If False (default), augments `ds` with tensor quantities.



    Returns

    -------

    xr.Dataset

    """

    dx = float(ds["x"][1] - ds["x"][0]) if len(ds["x"]) > 1 else 1.0

    dy = float(ds["y"][1] - ds["y"][0]) if len(ds["y"]) > 1 else 1.0

    has_t = "t" in ds.dims

    def _calc_2d(u_2d: np.ndarray, v_2d: np.ndarray) -> dict[str, np.ndarray]:

        dudx = np.gradient(u_2d, dx, axis=1)

        dudy = np.gradient(u_2d, dy, axis=0)

        dvdx = np.gradient(v_2d, dx, axis=1)

        dvdy = np.gradient(v_2d, dy, axis=0)

        s_xx = dudx

        s_yy = dvdy

        s_xy = 0.5 * (dudy + dvdx)

        diff = 0.5 * (s_xx - s_yy)

        rad = np.sqrt(diff**2 + s_xy**2)

        mean_s = 0.5 * (s_xx + s_yy)

        lambda_1 = mean_s + rad

        lambda_2 = mean_s - rad

        max_shear = rad

        strain_angle = 0.5 * np.arctan2(2.0 * s_xy, s_xx - s_yy)

        return {
            "s_xx": s_xx,
            "s_yy": s_yy,
            "s_xy": s_xy,
            "lambda_1": lambda_1,
            "lambda_2": lambda_2,
            "max_shear": max_shear,
            "strain_angle": strain_angle,
        }

    dims = ("y", "x", "t") if has_t else ("y", "x")

    if has_t:
        n_frames = ds.sizes["t"]

        ny, nx = ds.sizes["y"], ds.sizes["x"]

        comp_dict = {
            k: np.zeros((ny, nx, n_frames), dtype=float)
            for k in [
                "s_xx",
                "s_yy",
                "s_xy",
                "lambda_1",
                "lambda_2",
                "max_shear",
                "strain_angle",
            ]
        }

        for i in range(n_frames):
            u_i = ds["u"].isel(t=i).to_numpy()

            v_i = ds["v"].isel(t=i).to_numpy()

            res_i = _calc_2d(u_i, v_i)

            for k, val in res_i.items():
                comp_dict[k][:, :, i] = val

    else:
        u_2d = ds["u"].to_numpy()

        v_2d = ds["v"].to_numpy()

        comp_dict = _calc_2d(u_2d, v_2d)

    out = xr.Dataset(coords=ds.coords) if return_components else ds.copy(deep=False)

    for k, val in comp_dict.items():
        out[k] = xr.DataArray(val, dims=dims, coords=ds.coords)

        out[k].attrs["units"] = "1/delta_t" if k != "strain_angle" else "rad"

        out[k].attrs["standard_name"] = k

    return out


def material_acceleration(
    ds: xr.Dataset,
    name: str = "accel",
    unsteady: bool = True,
    return_vector: bool = False,
) -> xr.Dataset:
    """Calculates material acceleration D(u)/Dt = d(u)/dt + (u . grad)u.



    Parameters

    ----------

    ds : xr.Dataset

        PIV velocity dataset.

    name : str

        Output variable name for acceleration magnitude (default 'accel').

    unsteady : bool

        If True and time dimension 't' is present with multiple frames, includes local acceleration d(u)/dt.

    return_vector : bool

        If True, returns vector components 'ax' and 'ay' instead of magnitude.



    Returns

    -------

    xr.Dataset

    """

    float(ds["x"][1] - ds["x"][0]) if len(ds["x"]) > 1 else 1.0

    float(ds["y"][1] - ds["y"][0]) if len(ds["y"]) > 1 else 1.0

    u = ds["u"]

    v = ds["v"]

    # Spatial convective derivatives

    du_dx = u.differentiate("x")

    du_dy = u.differentiate("y")

    dv_dx = v.differentiate("x")

    dv_dy = v.differentiate("y")

    ax_conv = u * du_dx + v * du_dy

    ay_conv = u * dv_dx + v * dv_dy

    if unsteady and "t" in ds.dims and ds.sizes["t"] > 1:
        float(ds["t"][1] - ds["t"][0]) if len(ds["t"]) > 1 else 1.0

        ax_local = u.differentiate("t")

        ay_local = v.differentiate("t")

        ax = ax_local + ax_conv

        ay = ay_local + ay_conv

    else:
        ax = ax_conv

        ay = ay_conv

    out = ds.copy(deep=False)

    if return_vector:
        out["ax"] = ax

        out["ay"] = ay

        out["ax"].attrs["units"] = "1/delta_t^2"

        out["ay"].attrs["units"] = "1/delta_t^2"

        out["ax"].attrs["standard_name"] = "material_acceleration_x"

        out["ay"].attrs["standard_name"] = "material_acceleration_y"

    else:
        warn_if_overwriting_scalar(out, name)

        mag = np.sqrt(ax**2 + ay**2)

        out[name] = mag

        out[name].attrs["units"] = "1/delta_t^2"

        out[name].attrs["standard_name"] = "material_acceleration"

    return out


def reynolds_decomposition(
    ds: xr.Dataset,
    name_mean: str = "mean",
    name_prime: str = "prime",
) -> xr.Dataset:
    r"""Performs Reynolds decomposition on a time-series velocity dataset.



    Splits velocity vectors into temporal mean and turbulent fluctuations:



    .. math::



        \mathbf{u}(\mathbf{x}, t) = \overline{\mathbf{u}}(\mathbf{x}) + \mathbf{u}'(\mathbf{x}, t)



    Parameters

    ----------

    ds : xr.Dataset

        Multi-frame velocity dataset with time dimension 't'.

    name_mean : str

        Prefix for mean variables (default 'mean').

    name_prime : str

        Suffix for fluctuation variables (default 'prime').



    Returns

    -------

    xr.Dataset

        Dataset containing:

        - ``u_mean``, ``v_mean``: Temporal mean velocity components.

        - ``u_prime``, ``v_prime``: Fluctuating velocity components along 't'.

        - ``uu_prime``: Normal Reynolds stress <u'^2>.

        - ``vv_prime``: Normal Reynolds stress <v'^2>.

        - ``uv_prime``: Shear Reynolds stress -<u' v'>.

        - ``tke``: Turbulent kinetic energy 0.5*(<u'^2> + <v'^2>).

        - ``intensity_u``, ``intensity_v``: Turbulence intensities.



    Raises

    ------

    ValueError

        If dataset has no 't' dimension or fewer than 2 frames.

    """

    if "t" not in ds.dims or ds.sizes["t"] < 2:
        raise ValueError(
            "Reynolds decomposition requires a multi-frame dataset with at least 2 time steps along 't'."
        )

    u_mean = ds["u"].mean(dim="t")

    v_mean = ds["v"].mean(dim="t")

    u_prime = ds["u"] - u_mean

    v_prime = ds["v"] - v_mean

    uu_prime = (u_prime**2).mean(dim="t")

    vv_prime = (v_prime**2).mean(dim="t")

    uv_prime = -(u_prime * v_prime).mean(dim="t")

    tke = 0.5 * (uu_prime + vv_prime)

    u_mag_mean = np.sqrt(u_mean**2 + v_mean**2)

    eps_denom = 1e-12

    intensity_u = np.sqrt(uu_prime) / np.maximum(u_mag_mean, eps_denom)

    intensity_v = np.sqrt(vv_prime) / np.maximum(u_mag_mean, eps_denom)

    out = xr.Dataset(
        data_vars={
            f"u_{name_mean}": u_mean,
            f"v_{name_mean}": v_mean,
            f"u_{name_prime}": u_prime,
            f"v_{name_prime}": v_prime,
            "uu_prime": uu_prime,
            "vv_prime": vv_prime,
            "uv_prime": uv_prime,
            "tke": tke,
            "intensity_u": intensity_u,
            "intensity_v": intensity_v,
        },
        coords=ds.coords,
        attrs=ds.attrs.copy(),
    )

    out[f"u_{name_mean}"].attrs["units"] = ds["u"].attrs.get("units", "m/s")

    out[f"v_{name_mean}"].attrs["units"] = ds["v"].attrs.get("units", "m/s")

    out[f"u_{name_prime}"].attrs["units"] = ds["u"].attrs.get("units", "m/s")

    out[f"v_{name_prime}"].attrs["units"] = ds["v"].attrs.get("units", "m/s")

    out["uu_prime"].attrs["units"] = "(m/s)^2"

    out["vv_prime"].attrs["units"] = "(m/s)^2"

    out["uv_prime"].attrs["units"] = "(m/s)^2"

    out["tke"].attrs["units"] = "(m/s)^2"

    out["intensity_u"].attrs["units"] = "1"

    out["intensity_v"].attrs["units"] = "1"

    return out


def energy_spectrum(
    ds: xr.Dataset,
    window: str = "hann",
    detrend: bool = True,
    radial: bool = True,
) -> xr.Dataset:
    r"""Computes 2D and radial wavenumber energy spectra from velocity fields.



    Calculates the 2D energy spectrum:



    .. math::



        E_{2D}(k_x, k_y) = \frac{1}{2} \left( |\hat{u}(k_x, k_y)|^2 + |\hat{v}(k_x, k_y)|^2 \right)



    and the azimuthally integrated radial energy spectrum :math:`E(k)` such that:



    .. math::



        \int E(k)\,dk = \text{TKE}



    Parameters

    ----------

    ds : xr.Dataset

        PIV velocity dataset.

    window : {'hann', 'hamming', 'boxcar', 'none'}

        Windowing apodization function (default 'hann').

    detrend : bool

        If True, removes the spatial mean velocity before Fourier transform.

    radial : bool

        If True, includes azimuthally integrated 1D radial spectrum E(k).



    Returns

    -------

    xr.Dataset

        Dataset with 2D spectrum ``E2D(ky, kx)``, 1D spectra ``E_kx(kx)``, ``E_ky(ky)``,

        and optionally radial spectrum ``E_radial(k)``.

    """

    x = np.asarray(ds["x"].values, dtype=float)

    y = np.asarray(ds["y"].values, dtype=float)

    nx = len(x)

    ny = len(y)

    dx = float(np.mean(np.diff(x))) if nx > 1 else 1.0

    dy = float(np.mean(np.diff(y))) if ny > 1 else 1.0

    # Build window

    w_name = str(window).lower()

    if w_name.startswith("hann"):
        wx = np.hanning(nx)

        wy = np.hanning(ny)

        W = np.outer(wy, wx)

        w_norm = np.mean(W**2)

    elif w_name.startswith("hamm"):
        wx = np.hamming(nx)

        wy = np.hamming(ny)

        W = np.outer(wy, wx)

        w_norm = np.mean(W**2)

    else:
        W = np.ones((ny, nx))

        w_norm = 1.0

    has_t = "t" in ds.dims and ds.sizes["t"] > 1

    n_frames = ds.sizes["t"] if has_t else 1

    kx = np.fft.fftfreq(nx, d=dx) * 2.0 * np.pi

    ky = np.fft.fftfreq(ny, d=dy) * 2.0 * np.pi

    kx_shift = np.fft.fftshift(kx)

    ky_shift = np.fft.fftshift(ky)

    KX, KY = np.meshgrid(kx_shift, ky_shift)

    K = np.sqrt(KX**2 + KY**2)

    E2d_sum = np.zeros((ny, nx), dtype=float)

    for i in range(n_frames):
        u_slice = (
            ds["u"].isel(t=i).to_numpy().squeeze()
            if has_t
            else ds["u"].to_numpy().squeeze()
        )

        v_slice = (
            ds["v"].isel(t=i).to_numpy().squeeze()
            if has_t
            else ds["v"].to_numpy().squeeze()
        )

        if detrend:
            u_slice = u_slice - np.nanmean(u_slice)

            v_slice = v_slice - np.nanmean(v_slice)

        u_win = np.nan_to_num(u_slice) * W

        v_win = np.nan_to_num(v_slice) * W

        u_hat = np.fft.fft2(u_win) / (nx * ny)

        v_hat = np.fft.fft2(v_win) / (nx * ny)

        E2d = 0.5 * (np.abs(u_hat) ** 2 + np.abs(v_hat) ** 2) / w_norm

        E2d_shift = np.fft.fftshift(E2d)

        E2d_sum += E2d_shift

    E2D_mean = E2d_sum / n_frames

    # 1D slice spectra

    E_kx = np.sum(E2D_mean, axis=0)

    E_ky = np.sum(E2D_mean, axis=1)

    data_vars = {
        "E2D": (("ky", "kx"), E2D_mean),
        "E_kx": (("kx",), E_kx),
        "E_ky": (("ky",), E_ky),
    }

    coords = {"kx": kx_shift, "ky": ky_shift}

    if radial:
        dk = min(2.0 * np.pi / (nx * dx), 2.0 * np.pi / (ny * dy))

        k_max = np.max(K)

        k_bins = np.arange(0, k_max + dk, dk)

        k_centers = 0.5 * (k_bins[:-1] + k_bins[1:])

        E_rad = np.zeros(len(k_centers), dtype=float)

        for b in range(len(k_centers)):
            mask = (K >= k_bins[b]) & (K < k_bins[b + 1])

            if np.any(mask):
                E_rad[b] = np.sum(E2D_mean[mask]) / dk

        data_vars["E_radial"] = (("k",), E_rad)

        coords["k"] = k_centers

    out = xr.Dataset(data_vars=data_vars, coords=coords)

    out["E2D"].attrs["units"] = "(m/s)^2 / (rad/m)^2"

    out["E_kx"].attrs["units"] = "(m/s)^2 / (rad/m)"

    out["E_ky"].attrs["units"] = "(m/s)^2 / (rad/m)"

    if radial:
        out["E_radial"].attrs["units"] = "(m/s)^2 / (rad/m)"

        out["E_radial"].attrs["standard_name"] = "radial_energy_spectrum"

    return out


def spatial_correlation(
    ds: xr.Dataset,
    component: str = "u",
    dim: str = "x",
    normalize: bool = True,
) -> xr.Dataset:
    r"""Calculates spatial two-point autocorrelation function R_ij(r).



    Computes:



    .. math::



        R(r) = \frac{\langle u'(\mathbf{x}) u'(\mathbf{x} + r\hat{\mathbf{e}}) \rangle}{\sqrt{\langle u'(\mathbf{x})^2 \rangle \langle u'(\mathbf{x} + r\hat{\mathbf{e}})^2 \rangle}}



    Parameters

    ----------

    ds : xr.Dataset

        PIV velocity dataset (single-frame or multi-frame ensemble).

    component : {'u', 'v'}

        Velocity component to correlate (default 'u').

    dim : {'x', 'y'}

        Spatial dimension along which separation lag r is evaluated (default 'x').

    normalize : bool

        If True, normalizes such that R(0) = 1.0 (default True).



    Returns

    -------

    xr.Dataset

        Dataset with coordinate ``r`` (separation distance) and correlation variable ``R``.

    """

    comp = str(component).lower()

    if comp not in ds.data_vars:
        raise ValueError(
            f"Component {component!r} not found in dataset data variables."
        )

    val = ds[comp].to_numpy()

    has_t = "t" in ds.dims and ds.sizes["t"] > 1

    # Subtract mean

    if has_t:
        mean_field = np.nanmean(val, axis=-1, keepdims=True)

        fluc = val - mean_field

    else:
        fluc = val - np.nanmean(val)

    if dim.lower() == "x":
        # Correlate along axis 1 (x)

        nx = ds.sizes["x"]

        dx = float(np.mean(np.diff(ds["x"].values))) if nx > 1 else 1.0

        r_coords = np.arange(nx, dtype=float) * dx

        auto = np.zeros(nx, dtype=float)

        for r_idx in range(nx):
            if has_t:
                s1 = fluc[:, : nx - r_idx, :]

                s2 = fluc[:, r_idx:, :]

            else:
                s1 = fluc[:, : nx - r_idx]

                s2 = fluc[:, r_idx:]

            cov = np.nanmean(s1 * s2)

            if normalize:
                denom = np.sqrt(np.nanmean(s1**2) * np.nanmean(s2**2))

                auto[r_idx] = cov / max(1e-12, denom)

            else:
                auto[r_idx] = cov

    elif dim.lower() == "y":
        # Correlate along axis 0 (y)

        ny = ds.sizes["y"]

        dy = float(np.mean(np.diff(ds["y"].values))) if ny > 1 else 1.0

        r_coords = np.arange(ny, dtype=float) * dy

        auto = np.zeros(ny, dtype=float)

        for r_idx in range(ny):
            if has_t:
                s1 = fluc[: ny - r_idx, :, :]

                s2 = fluc[r_idx:, :, :]

            else:
                s1 = fluc[: ny - r_idx, :]

                s2 = fluc[r_idx:, :]

            cov = np.nanmean(s1 * s2)

            if normalize:
                denom = np.sqrt(np.nanmean(s1**2) * np.nanmean(s2**2))

                auto[r_idx] = cov / max(1e-12, denom)

            else:
                auto[r_idx] = cov

    else:
        raise ValueError(f"dim must be 'x' or 'y', got {dim!r}")

    R = auto

    out = xr.Dataset(
        data_vars={"R": (("r",), R)},
        coords={"r": r_coords},
    )

    out["R"].attrs["units"] = "1" if normalize else "(m/s)^2"

    out["R"].attrs["standard_name"] = f"spatial_autocorrelation_{comp}_{dim}"

    out["r"].attrs["units"] = ds[dim].attrs.get("units", "m")

    return out


def integral_length_scale(
    ds: xr.Dataset,
    component: str = "u",
    dim: str = "x",
) -> float:
    r"""Calculates integral length scale L by integrating spatial autocorrelation R(r).



    .. math::



        L = \int_0^{r_0} R(r)\,dr



    where :math:`r_0` is the location of the first zero-crossing (:math:`R(r_0) \le 0`).



    Parameters

    ----------

    ds : xr.Dataset

        PIV velocity dataset.

    component : {'u', 'v'}

        Velocity component (default 'u').

    dim : {'x', 'y'}

        Spatial dimension (default 'x').



    Returns

    -------

    float

        Integral length scale in physical length units.

    """

    corr_ds = spatial_correlation(ds, component=component, dim=dim, normalize=True)

    r = corr_ds["r"].values

    R = corr_ds["R"].values

    zero_crossings = np.where(R <= 0.0)[0]

    idx_zero = int(zero_crossings[0]) if len(zero_crossings) > 0 else len(R)

    if idx_zero <= 1:
        return float(r[1] if len(r) > 1 else 0.0)

    # Trapezoidal integration up to first zero crossing

    from scipy.integrate import trapezoid

    L = float(trapezoid(R[:idx_zero], r[:idx_zero]))

    return max(0.0, L)


def taylor_microscale(
    ds: xr.Dataset,
    component: str = "u",
    dim: str = "x",
    method: str = "curvature",
) -> float:
    r"""Estimates the Taylor microscale lambda_T from velocity fluctuations.



    Parameters

    ----------

    ds : xr.Dataset

        PIV velocity dataset.

    component : {'u', 'v'}

        Velocity component (default 'u').

    dim : {'x', 'y'}

        Spatial dimension (default 'x').

    method : {'curvature', 'parabolic', 'gradient'}

        - ``'curvature'`` / ``'parabolic'``: Fits osculating parabola :math:`R(r) \approx 1 - (r/\lambda_T)^2` at :math:`r \to 0`.

        - ``'gradient'``: Uses definition :math:`\lambda_T = \sqrt{\langle u'^2 \rangle / \langle (\partial u'/\partial x)^2 \rangle}`.



    Returns

    -------

    float

        Taylor microscale lambda_T in physical length units.

    """

    m = str(method).lower()

    comp = str(component).lower()

    if m.startswith("grad"):
        val = ds[comp]

        has_t = "t" in ds.dims and ds.sizes["t"] > 1

        u_prime = val - val.mean(dim="t") if has_t else val - val.mean()

        grad = u_prime.differentiate(dim)

        var_fluc = float((u_prime**2).mean().values)

        var_grad = float((grad**2).mean().values)

        return float(np.sqrt(var_fluc / max(1e-12, var_grad)))

    # Default: Curvature at origin via spatial correlation

    corr_ds = spatial_correlation(ds, component=component, dim=dim, normalize=True)

    r = corr_ds["r"].values

    R = corr_ds["R"].values

    if len(r) < 2:
        return 0.0

    # Fit R(r) = 1 - a * r^2 using first points

    r1 = float(r[1])

    R1 = float(R[1])

    diff = max(1e-12, 1.0 - R1)

    lambda_T = r1 / np.sqrt(diff)

    return float(lambda_T)


def dissipation(
    ds: xr.Dataset,
    method: str = "direct",
    nu: float = 1.5e-5,
    name: str = "w",
) -> xr.Dataset:
    r"""Estimates turbulent kinetic energy dissipation rate epsilon.



    Surrogate estimation methods:



    - ``'direct'``: In-plane 2D surrogate with continuity substitution for out-of-plane gradients:



      .. math::



          \varepsilon = \nu \left[ 2 \overline{\left(\frac{\partial u'}{\partial x}\right)^2} + 2 \overline{\left(\frac{\partial v'}{\partial y}\right)^2} + 2 \overline{\left(\frac{\partial u'}{\partial x} + \frac{\partial v'}{\partial y}\right)^2} + \overline{\left(\frac{\partial u'}{\partial y} + \frac{\partial v'}{\partial x}\right)^2} \right]



    - ``'isotropic'``: Homogeneous isotropic turbulence surrogate:



      .. math::



          \varepsilon = 15 \nu \overline{\left(\frac{\partial u'}{\partial x}\right)^2}



    - ``'smagorinsky'``: Subgrid-scale eddy viscosity model for coarse PIV grids:



      .. math::



          \varepsilon_{\text{sgs}} = (C_s \Delta)^2 \left(2 \bar{S}_{ij} \bar{S}_{ij}\right)^{3/2}



    Parameters

    ----------

    ds : xr.Dataset

        PIV velocity dataset.

    method : {'direct', 'isotropic', 'smagorinsky'}

        Dissipation rate estimation model (default 'direct').

    nu : float

        Kinematic viscosity in m^2/s (default 1.5e-5 for air).

    name : str

        Name for output scalar variable (default 'w').



    Returns

    -------

    xr.Dataset

        Dataset with computed dissipation rate field.

    """

    m = str(method).lower()

    has_t = "t" in ds.dims and ds.sizes["t"] > 1

    u = ds["u"] - ds["u"].mean(dim="t") if has_t else ds["u"] - ds["u"].mean()

    v = ds["v"] - ds["v"].mean(dim="t") if has_t else ds["v"] - ds["v"].mean()

    du_dx = u.differentiate("x")

    du_dy = u.differentiate("y")

    dv_dx = v.differentiate("x")

    dv_dy = v.differentiate("y")

    if m.startswith("iso"):
        eps = 15.0 * nu * (du_dx**2)

    elif m.startswith("smag"):
        dx = float(np.mean(np.diff(ds["x"].values))) if ds.sizes["x"] > 1 else 1.0

        dy = float(np.mean(np.diff(ds["y"].values))) if ds.sizes["y"] > 1 else 1.0

        delta = np.sqrt(dx * dy)

        Cs = 0.17

        s_xx = du_dx

        s_yy = dv_dy

        s_xy = 0.5 * (du_dy + dv_dx)

        S_mag = np.sqrt(2.0 * (s_xx**2 + s_yy**2 + 2.0 * s_xy**2))

        eps = (Cs * delta) ** 2 * (S_mag**3)

    else:  # 'direct' 2D surrogate
        term_xx = 2.0 * (du_dx**2)

        term_yy = 2.0 * (dv_dy**2)

        term_cont = 2.0 * ((du_dx + dv_dy) ** 2)

        term_cross = (du_dy + dv_dx) ** 2

        eps = nu * (term_xx + term_yy + term_cont + term_cross)

    if has_t:
        eps_field = eps.mean(dim="t")

    else:
        eps_field = eps

    out = ds.copy(deep=False)

    warn_if_overwriting_scalar(out, name)

    out[name] = eps_field

    out[name].attrs["units"] = "m^2/s^3"

    out[name].attrs["standard_name"] = f"turbulent_dissipation_rate_{method}"

    return out


# =========================================================================

# TURBULENCE ANALYSIS FUNCTIONS (Adopted & adapted from xrturb)

# =========================================================================


def _detect_time_dim(ds: xr.Dataset | xr.DataArray, dim: str | None = None) -> str:
    """Helper to detect time/ensemble dimension ('t' or 'time')."""

    if dim is not None:
        return dim

    for candidate in ("t", "time"):
        if candidate in ds.dims:
            return candidate

    return "t"


def _weighted_mean(
    da: xr.DataArray,
    weights: xr.DataArray | None = None,
    dim: str | None = None,
) -> xr.DataArray:
    """Internal helper for weighted averaging over time/ensemble dimension."""

    d = _detect_time_dim(da, dim)

    if d not in da.dims:
        return da

    if weights is not None:
        return da.weighted(weights).mean(dim=d)

    return da.mean(dim=d)


def fluct(
    ds: xr.Dataset,
    var_key: str,
    weights: xr.DataArray | None = None,
    dim: str | None = None,
) -> xr.DataArray:
    """Calculate fluctuations of a variable relative to its ensemble mean: u' = u - <u_weighted>.



    Parameters

    ----------

    ds : xr.Dataset

        Input dataset containing `var_key`.

    var_key : str

        Variable name in `ds` (e.g. 'u', 'v', 'w').

    weights : xr.DataArray, optional

        Weighting array for mean calculation.

    dim : str, optional

        Ensemble dimension (defaults to 't' or 'time').



    Returns

    -------

    xr.DataArray

        Fluctuation field with name f"{var_key}'".

    """

    if var_key not in ds:
        aliases = {"u": "U", "v": "V", "w": "W", "U": "u", "V": "v", "W": "w"}

        if var_key in aliases and aliases[var_key] in ds:
            var_key = aliases[var_key]

        else:
            raise KeyError(f"Variable '{var_key}' not found in dataset.")

    d = _detect_time_dim(ds, dim)

    mean_val = _weighted_mean(ds[var_key], weights=weights, dim=d)

    fluctuation = ds[var_key] - mean_val

    fluctuation.name = f"{var_key}'"

    fluctuation.attrs = dict(ds[var_key].attrs)

    fluctuation.attrs["standard_name"] = f"fluctuation_{var_key}"

    return fluctuation


def calculate_product(
    ds: xr.Dataset,
    product_key: str,
    weights: xr.DataArray | None = None,
    dim: str | None = None,
) -> xr.DataArray:
    """Calculate element-wise product of raw or fluctuating variables.



    Supports notation such as:

    - "u'v'" -> fluct('u') * fluct('v')

    - "u'u'" -> fluct('u') ** 2

    - "u'v'w'" -> fluct('u') * fluct('v') * fluct('w')

    - "uv" -> ds['u'] * ds['v']

    - "u'v" -> fluct('u') * ds['v']



    Parameters

    ----------

    ds : xr.Dataset

        Input dataset.

    product_key : str

        Product specification string.

    weights : xr.DataArray, optional

        Weighting array for fluctuation means.

    dim : str, optional

        Ensemble dimension (defaults to 't' or 'time').



    Returns

    -------

    xr.DataArray

        Instantaneous product series with name product_key.

    """

    import re

    tokens = re.findall(r"([a-zA-Z0-9_]+?)('?)", product_key)

    tokens = [t for t in tokens if t[0]]

    if not tokens:
        raise ValueError(f"Could not parse product key: {product_key!r}")

    d = _detect_time_dim(ds, dim)

    combined: xr.DataArray | None = None

    for var_name, prime_tag in tokens:
        actual_var = var_name

        if actual_var not in ds:
            for alias in [var_name.lower(), var_name.upper()]:
                if alias in ds:
                    actual_var = alias

                    break

            else:
                raise KeyError(f"Variable '{var_name}' not found in dataset.")

        if prime_tag == "'":
            term = fluct(ds, actual_var, weights=weights, dim=d)

        else:
            term = ds[actual_var]

        combined = term if combined is None else combined * term

    assert combined is not None

    combined.name = product_key

    combined.attrs["standard_name"] = f"product_{product_key}"

    return combined


def reynolds_stresses(
    ds: xr.Dataset,
    weights: xr.DataArray | None = None,
    dim: str | None = None,
    components: list[str] | None = None,
) -> xr.Dataset:
    """Calculates all Reynolds stress components <u_i' u_j'> (density-independent).



    Parameters

    ----------

    ds : xr.Dataset

        Input dataset with time frames.

    weights : xr.DataArray, optional

        Optional weighting array for averaging.

    dim : str, optional

        Ensemble dimension.

    components : list of str, optional

        Velocity component names to include (default: detected from ['u', 'v', 'w']).



    Returns

    -------

    xr.Dataset

        Dataset containing normal and shear stress components.

    """

    import itertools

    d = _detect_time_dim(ds, dim)

    if d not in ds.dims:
        raise ValueError(
            f"Time/ensemble dimension '{d}' required for Reynolds stress calculation."
        )

    if components is None:
        components = [c for c in ["u", "v", "w"] if c in ds.data_vars]

        if not components:
            components = [c for c in ["U", "V", "W"] if c in ds.data_vars]

    if len(components) < 2:
        raise ValueError(
            f"At least 2 velocity components required; found: {components}"
        )

    rss_dict = {}

    for i, j in itertools.combinations_with_replacement(components, 2):
        key = f"{i}'{j}'"

        prod = calculate_product(ds, key, weights=weights, dim=d)

        mean_prod = _weighted_mean(prod, weights=weights, dim=d)

        mean_prod.name = key

        mean_prod.attrs["units"] = "(m/s)^2"

        mean_prod.attrs["standard_name"] = f"Reynolds_stress_{key}"

        rss_dict[key] = mean_prod

    out = xr.Dataset(rss_dict)

    out.attrs["description"] = "Reynolds stress components"

    return out


def tke_turb(
    ds: xr.Dataset,
    weights: xr.DataArray | None = None,
    dim: str | None = None,
    components: list[str] | None = None,
) -> xr.DataArray:
    """Calculates Turbulent Kinetic Energy: 0.5 * sum(<u_i' u_i'>).



    Parameters

    ----------

    ds : xr.Dataset

        Input dataset.

    weights : xr.DataArray, optional

        Optional weights for averaging.

    dim : str, optional

        Ensemble dimension.

    components : list of str, optional

        Velocity component names. Defaults to detected from ['u', 'v', 'w'].



    Returns

    -------

    xr.DataArray

        TKE scalar field.

    """

    if components is None:
        components = [c for c in ["u", "v", "w"] if c in ds.data_vars]

        if not components:
            components = [c for c in ["U", "V", "W"] if c in ds.data_vars]

    if not components:
        raise ValueError("No velocity components found in dataset.")

    d = _detect_time_dim(ds, dim)

    if d not in ds.dims:
        ke = 0.5 * sum(ds[comp] ** 2 for comp in components)

        ke.attrs["standard_name"] = "kinetic_energy"

        ke.attrs["units"] = "(m/s)^2"

        return ke

    tke_sum = 0

    for comp in components:
        prod = calculate_product(ds, f"{comp}'{comp}'", weights=weights, dim=d)

        tke_sum = tke_sum + _weighted_mean(prod, weights=weights, dim=d)

    k = 0.5 * tke_sum

    k.name = "tke"

    k.attrs["standard_name"] = "TKE"

    k.attrs["units"] = "(m/s)^2"

    if len(components) < 3:
        k.attrs["note"] = (
            f"TKE calculated with {len(components)} components: {', '.join(components)}"
        )

    return k


def calc_moments(
    ds: xr.Dataset,
    variables: list[str] | None = None,
    order: int = 2,
    weights: xr.DataArray | None = None,
    standardized: bool = False,
    dim: str | None = None,
) -> xr.Dataset:
    """Calculate high-order turbulence moments up to specified order.



    Parameters

    ----------

    ds : xr.Dataset

        Input dataset.

    variables : list of str, optional

        Variable names to compute moments for (default: velocity components).

    order : int, default 2

        Maximum moment order (>= 2).

    weights : xr.DataArray, optional

        Weighting array for ensemble averaging.

    standardized : bool, default False

        Whether to normalize by standard deviation (e.g. for skewness / flatness).

    dim : str, optional

        Ensemble dimension (defaults to 't' or 'time').



    Returns

    -------

    xr.Dataset

        Dataset containing computed moments.

    """

    import itertools

    if variables is None:
        variables = [c for c in ["u", "v", "w"] if c in ds.data_vars]

        if not variables:
            variables = [c for c in ["U", "V", "W"] if c in ds.data_vars]

    if not variables:
        raise ValueError("No valid variables found for moment calculation.")

    d = _detect_time_dim(ds, dim)

    if standardized:
        stds = {}

        for var in variables:
            var_sq = _weighted_mean(
                calculate_product(ds, f"{var}'{var}'", weights=weights, dim=d),
                weights=weights,
                dim=d,
            )

            stds[var] = np.sqrt(np.maximum(var_sq, 0.0))

    ds_moments = xr.Dataset()

    for n in range(2, order + 1):
        for combo in itertools.combinations_with_replacement(variables, n):
            product_key = "".join(v + "'" for v in combo)

            prod = calculate_product(ds, product_key, weights=weights, dim=d)

            raw_moment = _weighted_mean(prod, weights=weights, dim=d)

            if standardized:
                norm_factor = 1.0

                for v in combo:
                    norm_factor = norm_factor * stds[v]

                norm_factor = xr.where(norm_factor == 0, np.nan, norm_factor)

                var_name = "M" + product_key

                ds_moments[var_name] = raw_moment / norm_factor

                ds_moments[var_name].attrs["standard_name"] = (
                    f"standardized_moment_{product_key}"
                )

            else:
                var_name = product_key

                ds_moments[var_name] = raw_moment

                ds_moments[var_name].attrs["standard_name"] = (
                    f"central_moment_{product_key}"
                )

    return ds_moments


def calc_all_products(
    ds: xr.Dataset,
    variables: list[str] | None = None,
    order: int = 2,
    weights: xr.DataArray | None = None,
    dim: str | None = None,
) -> xr.Dataset:
    """Calculate all instantaneous fluctuation products up to order and add to dataset.



    Parameters

    ----------

    ds : xr.Dataset

        Input dataset.

    variables : list of str, optional

        Variables to compute products for.

    order : int, default 2

        Maximum order.

    weights : xr.DataArray, optional

        Weights for mean subtraction.

    dim : str, optional

        Ensemble dimension.



    Returns

    -------

    xr.Dataset

        Dataset containing original variables plus all fluctuation products.

    """

    import itertools

    if variables is None:
        variables = [c for c in ["u", "v", "w"] if c in ds.data_vars]

        if not variables:
            variables = [c for c in ["U", "V", "W"] if c in ds.data_vars]

    if not variables:
        raise ValueError("No valid variables found for product calculation.")

    d = _detect_time_dim(ds, dim)

    ds_out = ds.copy()

    for n in range(2, order + 1):
        for combo in itertools.combinations_with_replacement(variables, n):
            product_key = "".join(v + "'" for v in combo)

            prod = calculate_product(ds, product_key, weights=weights, dim=d)

            ds_out[product_key] = prod

    return ds_out


def two_point_correlation(
    ds: xr.Dataset,
    var_name: str = "u",
    x_ref: float | None = None,
    y_ref: float | None = None,
    x_dim: str = "x",
    y_dim: str = "y",
    time_dim: str | None = None,
    weights: xr.DataArray | None = None,
    swap_dims: bool = True,
) -> xr.DataArray:
    """Calculates the 2-point spatial correlation relative to a reference probe location (x_ref, y_ref).



    .. math::



        R(x, y; x_{ref}, y_{ref}) = \\frac{\\langle u'(x, y) u'(x_{ref}, y_{ref}) \\rangle}{\\sqrt{\\langle u'^2(x, y) \\rangle \\langle u'^2(x_{ref}, y_{ref}) \\rangle}}



    Parameters

    ----------

    ds : xr.Dataset

        PIV velocity dataset with time/ensemble frames.

    var_name : str, default 'u'

        Variable to correlate.

    x_ref, y_ref : float, optional

        Reference point coordinates. If None, defaults to the center of the domain.

    x_dim, y_dim : str

        Spatial coordinate names (default 'x', 'y').

    time_dim : str, optional

        Time/ensemble dimension (default 't' or 'time').

    weights : xr.DataArray, optional

        Weights for averaging.

    swap_dims : bool, default True

        If True, swaps spatial dimensions to 'lag_x' and 'lag_y'.



    Returns

    -------

    xr.DataArray

        Spatial correlation map with coordinates `lag_x` and `lag_y` added.

    """

    if var_name not in ds:
        raise KeyError(f"Variable '{var_name}' not found in dataset.")

    if x_dim not in ds.coords or y_dim not in ds.coords:
        raise KeyError(f"Dimensions '{x_dim}' or '{y_dim}' not found in dataset.")

    t_dim = _detect_time_dim(ds, time_dim)

    if t_dim not in ds.dims:
        raise ValueError(
            f"Ensemble/time dimension '{t_dim}' required for two-point correlation."
        )

    # Determine reference coordinates

    if x_ref is None:
        x_ref = float(ds[x_dim].mean().values)

    if y_ref is None:
        y_ref = float(ds[y_dim].mean().values)

    u_prime = fluct(ds, var_name, weights=weights, dim=t_dim)

    ref_point = u_prime.sel({x_dim: x_ref, y_dim: y_ref}, method="nearest")

    actual_x_ref = (
        float(ref_point[x_dim].values) if x_dim in ref_point.coords else x_ref
    )

    actual_y_ref = (
        float(ref_point[y_dim].values) if y_dim in ref_point.coords else y_ref
    )

    cov = _weighted_mean(u_prime * ref_point, weights=weights, dim=t_dim)

    var_field = _weighted_mean(u_prime**2, weights=weights, dim=t_dim)

    var_ref = _weighted_mean(ref_point**2, weights=weights, dim=t_dim)

    denom = np.sqrt(var_field * var_ref)

    corr = xr.where(denom > 0, cov / denom, 0.0)

    corr.name = f"R_{var_name}{var_name}"

    corr.attrs["standard_name"] = f"two_point_correlation_{var_name}"

    corr.attrs["description"] = (
        f"Two-point correlation of {var_name} relative to ({actual_x_ref}, {actual_y_ref})"
    )

    corr.attrs["x_ref"] = actual_x_ref

    corr.attrs["y_ref"] = actual_y_ref

    lag_x = corr[x_dim] - actual_x_ref

    lag_y = corr[y_dim] - actual_y_ref

    corr = corr.assign_coords(lag_x=lag_x, lag_y=lag_y)

    if swap_dims:
        corr = corr.swap_dims({x_dim: "lag_x", y_dim: "lag_y"})

    return corr


def _calc_L_1e_kernel(lag_values: np.ndarray, corr_values: np.ndarray) -> float:

    finite_mask = np.isfinite(lag_values) & np.isfinite(corr_values)

    lags = lag_values[finite_mask]

    corrs = corr_values[finite_mask]

    if len(corrs) < 2:
        return np.nan

    zero_idx = np.where(corrs <= 0)[0]

    if len(zero_idx) > 0:
        lim = int(zero_idx[0]) + 1

        lags = lags[:lim]

        corrs = corrs[:lim]

    target = 1.0 / np.e

    if np.min(corrs) > target:
        return np.nan

    below = np.where(corrs <= target)[0]

    if len(below) == 0:
        return np.nan

    i = int(below[0])

    if i == 0:
        return float(lags[0])

    c0, c1 = corrs[i - 1], corrs[i]

    l0, l1 = lags[i - 1], lags[i]

    if c0 == c1:
        return float(l0)

    t = (target - c1) / (c0 - c1)

    return float((1.0 - t) * l1 + t * l0)


def _calc_L_integral_kernel(lag_values: np.ndarray, corr_values: np.ndarray) -> float:

    finite_mask = np.isfinite(lag_values) & np.isfinite(corr_values)

    lags = lag_values[finite_mask]

    corrs = corr_values[finite_mask]

    if len(corrs) < 2:
        return np.nan

    c0 = corrs[0]

    if not np.isfinite(c0) or c0 <= 0:
        return np.nan

    corr_norm = corrs / c0

    zero_idx = np.where(corr_norm <= 0)[0]

    if len(zero_idx) == 0:
        end = len(corr_norm)

        tau = lags[:end]

        c_use = corr_norm[:end]

    else:
        end = int(zero_idx[0])

        if end == 0:
            return 0.0

        x0, x1 = lags[end - 1], lags[end]

        y0, y1 = corr_norm[end - 1], corr_norm[end]

        x_zero = x0 if y1 == y0 else x0 + (0.0 - y0) * (x1 - x0) / (y1 - y0)

        tau = np.concatenate([lags[:end], [x_zero]])

        c_use = np.concatenate([corr_norm[:end], [0.0]])

    try:
        from scipy.integrate import trapezoid

        return float(trapezoid(c_use, tau))

    except (ImportError, TypeError, ValueError):
        return float(np.trapz(c_use, tau))


def _calc_L_fit_kernel(lag_values: np.ndarray, corr_values: np.ndarray) -> float:

    from scipy.optimize import curve_fit

    finite_mask = np.isfinite(lag_values) & np.isfinite(corr_values)

    lags = lag_values[finite_mask]

    corrs = corr_values[finite_mask]

    if len(corrs) < 3:
        return np.nan

    def exp_decay(x, L):

        return np.exp(-x / np.maximum(L, 1e-12))

    p0 = float(np.nanmax(lags) / 4.0) if np.nanmax(lags) > 0 else 1.0

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")

            popt, _ = curve_fit(exp_decay, lags, corrs, p0=[p0], maxfev=10000)

        return float(popt[0])

    except (RuntimeError, TypeError, ValueError):
        return np.nan


def _calc_L_fit_biexp_kernel(
    lag_values: np.ndarray, corr_values: np.ndarray
) -> np.ndarray:

    from scipy.optimize import curve_fit

    finite_mask = np.isfinite(lag_values) & np.isfinite(corr_values)

    lags = np.asarray(lag_values[finite_mask], dtype=float)

    corrs = np.asarray(corr_values[finite_mask], dtype=float)

    if lags.size < 4:
        return np.array([np.nan, np.nan, np.nan], dtype=float)

    def biexp_decay(x, a, L1, L2):

        return a * np.exp(-x / np.maximum(L1, 1e-12)) + (1.0 - a) * np.exp(
            -x / np.maximum(L2, 1e-12)
        )

    lag_max = float(np.nanmax(lags)) if lags.size > 0 else 1.0

    p0 = [0.5, max(lag_max / 10.0, 1e-4), max(lag_max / 2.0, 1e-4)]

    bounds = ([0.0, 1e-12, 1e-12], [1.0, np.inf, np.inf])

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")

            popt, _ = curve_fit(
                biexp_decay, lags, corrs, p0=p0, bounds=bounds, maxfev=20000
            )

        return np.asarray(popt, dtype=float)

    except (RuntimeError, TypeError, ValueError):
        return np.array([np.nan, np.nan, np.nan], dtype=float)


def compute_length_scale(
    da: xr.DataArray,
    dim: str = "lag_x",
    method: str = "1e",
    fit_model: str = "single",
) -> xr.DataArray:
    """Computes integral length scale from a spatial correlation DataArray.



    Parameters

    ----------

    da : xr.DataArray

        Correlation data array with lag dimension `dim`.

    dim : str, default 'lag_x'

        Lag coordinate dimension to evaluate along.

    method : {'1e', 'integral', 'fit'}

        - '1e': Lag distance where R drops to 1/e (linear interpolation).

        - 'integral': Trapezoidal integration to the first zero crossing.

        - 'fit': Exponential decay fit.

    fit_model : {'single', 'bi'}

        If method='fit', whether to fit single exponential or bi-exponential.



    Returns

    -------

    xr.DataArray

        Calculated length scale(s), broadcasted across remaining dimensions.

    """

    actual_dim = dim

    if dim not in da.dims:
        if dim in da.coords:
            coord_dims = da[dim].dims

            if len(coord_dims) == 1:
                da = da.swap_dims({coord_dims[0]: dim})

                actual_dim = dim

        elif f"lag_{dim}" in da.dims:
            actual_dim = f"lag_{dim}"

        elif f"lag_{dim}" in da.coords:
            coord_dims = da[f"lag_{dim}"].dims

            if len(coord_dims) == 1:
                da = da.swap_dims({coord_dims[0]: f"lag_{dim}"})

                actual_dim = f"lag_{dim}"

        else:
            raise KeyError(f"Lag dimension '{dim}' not found in DataArray.")

    dim = actual_dim

    subset = da.where(da[dim] >= 0, drop=True)

    if subset[dim].size < 2:
        raise ValueError(
            f"Not enough non-negative lag points along '{dim}' to compute length scale."
        )

    subset = subset.sortby(dim)

    if bool(subset.isnull().any()):
        subset = subset.interpolate_na(dim=dim)

    m = str(method).lower()

    if m == "1e":
        kernel = _calc_L_1e_kernel

        output_core_dims = [[]]

    elif m.startswith("int"):
        kernel = _calc_L_integral_kernel

        output_core_dims = [[]]

    elif m == "fit" and str(fit_model).lower().startswith("bi"):
        kernel = _calc_L_fit_biexp_kernel

        output_core_dims = [["parameter"]]

    else:
        kernel = _calc_L_fit_kernel

        output_core_dims = [[]]

    is_bi = m == "fit" and str(fit_model).lower().startswith("bi")

    kwargs = {"dask_gufunc_kwargs": {"output_sizes": {"parameter": 3}}} if is_bi else {}

    result = xr.apply_ufunc(
        kernel,
        subset[dim],
        subset,
        input_core_dims=[[dim], [dim]],
        output_core_dims=output_core_dims,
        vectorize=True,
        dask="parallelized",
        output_dtypes=[float],
        **kwargs,
    )

    if is_bi:
        result = result.assign_coords(parameter=["a", "L1", "L2"])

        result.name = "biexp_length_scale_parameters"

    else:
        result.name = f"length_scale_{m}"

        result.attrs["units"] = subset[dim].attrs.get("units", "m")

        result.attrs["standard_name"] = f"integral_length_scale_{m}"

    return result


def add_quadrants(
    ds: xr.Dataset,
    x_var: str = "u",
    y_var: str = "v",
    z_var: str | None = None,
    analysis_type: str = "quadrant",
    hole_size: float = 0.0,
    hole_vars: tuple[str, str] | None = None,
    weights: xr.DataArray | None = None,
    dim: str | None = None,
) -> xr.Dataset:
    """Classify data points into quadrants (2D) or octants (3D) and apply hyperbolic hole filtering.



    Parameters

    ----------

    ds : xr.Dataset

        Input dataset.

    x_var, y_var : str

        Variables for quadrant classification (default 'u', 'v').

    z_var : str, optional

        Third variable if analysis_type='octant'.

    analysis_type : {'quadrant', 'octant'}

        Classification mode.

    hole_size : float

        Hole threshold parameter H (0 = no hole). Hole mask is 1 where |u'v'| >= H * |<u'v'>|.

    hole_vars : tuple of str, optional

        Variables used for hole filtering (default: (x_var, y_var)).

    weights : xr.DataArray, optional

        Weighting array for mean calculation.

    dim : str, optional

        Ensemble dimension.



    Returns

    -------

    xr.Dataset

        Dataset with `quadrant` and `hole` variables/coordinates added.

    """

    if analysis_type not in ["quadrant", "octant"]:
        raise ValueError(
            f"analysis_type must be 'quadrant' or 'octant', got {analysis_type!r}"
        )

    d = _detect_time_dim(ds, dim)

    u_prime = fluct(ds, x_var, weights=weights, dim=d)

    v_prime = fluct(ds, y_var, weights=weights, dim=d)

    if analysis_type == "quadrant":
        quad = xr.where(
            (u_prime > 0) & (v_prime > 0),
            1,
            xr.where(
                (u_prime < 0) & (v_prime > 0),
                2,
                xr.where(
                    (u_prime < 0) & (v_prime < 0),
                    3,
                    xr.where((u_prime > 0) & (v_prime < 0), 4, 0),
                ),
            ),
        )

    else:
        if z_var is None:
            z_var = "w" if "w" in ds else "c"

        if z_var not in ds:
            raise KeyError(f"Third variable '{z_var}' required for octant analysis.")

        w_prime = fluct(ds, z_var, weights=weights, dim=d)

        quad = (
            xr.where((u_prime > 0) & (v_prime > 0) & (w_prime > 0), 1, 0)
            + xr.where((u_prime < 0) & (v_prime > 0) & (w_prime > 0), 2, 0)
            + xr.where((u_prime < 0) & (v_prime > 0) & (w_prime < 0), 3, 0)
            + xr.where((u_prime > 0) & (v_prime > 0) & (w_prime < 0), 4, 0)
            + xr.where((u_prime > 0) & (v_prime < 0) & (w_prime > 0), 5, 0)
            + xr.where((u_prime < 0) & (v_prime < 0) & (w_prime > 0), 6, 0)
            + xr.where((u_prime < 0) & (v_prime < 0) & (w_prime < 0), 7, 0)
            + xr.where((u_prime > 0) & (v_prime < 0) & (w_prime < 0), 8, 0)
        )

    # Hole filtering

    hx_var, hy_var = hole_vars if hole_vars is not None else (x_var, y_var)

    hu_prime = fluct(ds, hx_var, weights=weights, dim=d)

    hv_prime = fluct(ds, hy_var, weights=weights, dim=d)

    prod = hu_prime * hv_prime

    prod_mean = _weighted_mean(prod, weights=weights, dim=d)

    hole_mask = xr.where(np.abs(prod) >= hole_size * np.abs(prod_mean), 1, 0)

    out = ds.copy()

    out = out.assign_coords(quadrant=quad, hole=hole_mask)

    return out


def calc_quadrant_mean(
    ds: xr.Dataset,
    analysis_type: str = "quadrant",
    x_var: str = "u",
    y_var: str = "v",
    z_var: str | None = None,
    hole_size: float = 0.0,
    hole_vars: tuple[str, str] | None = None,
    weights: xr.DataArray | None = None,
    dim: str | None = None,
) -> xr.Dataset:
    """Calculate conditional averages for each quadrant/octant."""

    d = _detect_time_dim(ds, dim)

    ds_c = add_quadrants(
        ds,
        x_var=x_var,
        y_var=y_var,
        z_var=z_var,
        analysis_type=analysis_type,
        hole_size=hole_size,
        hole_vars=hole_vars,
        weights=weights,
        dim=d,
    )

    n_q = 4 if analysis_type == "quadrant" else 8

    q_list = []

    q_coords = []

    for q in range(1, n_q + 1):
        mask = (ds_c.quadrant == q) & (ds_c.hole == 1)

        sub = ds_c.where(mask)

        mean_ds = _weighted_mean(sub, weights=weights, dim=d)

        q_list.append(mean_ds)

        q_coords.append(q)

    out = xr.concat(q_list, dim="quadrant")

    out = out.assign_coords(quadrant=q_coords)

    return out


def calc_quadrant_fraction(
    ds: xr.Dataset,
    analysis_type: str = "quadrant",
    x_var: str = "u",
    y_var: str = "v",
    z_var: str | None = None,
    hole_size: float = 0.0,
    hole_vars: tuple[str, str] | None = None,
    weights: xr.DataArray | None = None,
    dim: str | None = None,
) -> xr.Dataset:
    """Calculate the fractional contribution of each quadrant to total stress sum(u'v')."""

    d = _detect_time_dim(ds, dim)

    ds_c = add_quadrants(
        ds,
        x_var=x_var,
        y_var=y_var,
        z_var=z_var,
        analysis_type=analysis_type,
        hole_size=hole_size,
        hole_vars=hole_vars,
        weights=weights,
        dim=d,
    )

    n_q = 4 if analysis_type == "quadrant" else 8

    u_prime = fluct(ds_c, x_var, weights=weights, dim=d)

    v_prime = fluct(ds_c, y_var, weights=weights, dim=d)

    uv_prime = u_prime * v_prime

    total_sum = (uv_prime.where(ds_c.hole == 1)).sum(dim=d)

    q_list = []

    q_coords = []

    for q in range(1, n_q + 1):
        mask = (ds_c.quadrant == q) & (ds_c.hole == 1)

        q_sum = uv_prime.where(mask).sum(dim=d)

        q_frac = xr.where(total_sum != 0, q_sum / total_sum, 0.0)

        q_list.append(q_frac)

        q_coords.append(q)

    out = xr.concat(q_list, dim="quadrant")

    out = out.assign_coords(quadrant=q_coords)

    out.name = f"quadrant_fraction_{x_var}_{y_var}"

    return xr.Dataset({"fraction": out})


def calc_quadrant_duration(
    ds: xr.Dataset,
    analysis_type: str = "quadrant",
    x_var: str = "u",
    y_var: str = "v",
    z_var: str | None = None,
    hole_size: float = 0.0,
    hole_vars: tuple[str, str] | None = None,
    weights: xr.DataArray | None = None,
    dim: str | None = None,
) -> xr.Dataset:
    """Calculate time or event fraction spent in each quadrant."""

    d = _detect_time_dim(ds, dim)

    ds_c = add_quadrants(
        ds,
        x_var=x_var,
        y_var=y_var,
        z_var=z_var,
        analysis_type=analysis_type,
        hole_size=hole_size,
        hole_vars=hole_vars,
        weights=weights,
        dim=d,
    )

    n_q = 4 if analysis_type == "quadrant" else 8

    total_valid = (ds_c.hole == 1).sum(dim=d)

    q_list = []

    q_coords = []

    for q in range(1, n_q + 1):
        q_count = ((ds_c.quadrant == q) & (ds_c.hole == 1)).sum(dim=d)

        q_dur = xr.where(total_valid > 0, q_count / total_valid, 0.0)

        q_list.append(q_dur)

        q_coords.append(q)

    out = xr.concat(q_list, dim="quadrant")

    out = out.assign_coords(quadrant=q_coords)

    out.name = "quadrant_duration"

    return xr.Dataset({"duration": out})


def quadrant_analysis(
    ds: xr.Dataset,
    x_var: str = "u",
    y_var: str = "v",
    z_var: str | None = None,
    analysis_type: str = "quadrant",
    hole_size: float = 0.0,
    hole_vars: tuple[str, str] | None = None,
    weights: xr.DataArray | None = None,
    dim: str | None = None,
) -> xr.Dataset:
    """Comprehensive quadrant/octant turbulence analysis.



    Returns a Dataset containing:

    - `fraction`: fractional contribution of each quadrant to total Reynolds stress <u'v'>

    - `duration`: time fraction / occurrence frequency in each quadrant

    - `conditional_u`: conditionally averaged u for each quadrant

    - `conditional_v`: conditionally averaged v for each quadrant

    """

    d = _detect_time_dim(ds, dim)

    q_means = calc_quadrant_mean(
        ds,
        analysis_type=analysis_type,
        x_var=x_var,
        y_var=y_var,
        z_var=z_var,
        hole_size=hole_size,
        hole_vars=hole_vars,
        weights=weights,
        dim=d,
    )

    q_frac = calc_quadrant_fraction(
        ds,
        analysis_type=analysis_type,
        x_var=x_var,
        y_var=y_var,
        z_var=z_var,
        hole_size=hole_size,
        hole_vars=hole_vars,
        weights=weights,
        dim=d,
    )

    q_dur = calc_quadrant_duration(
        ds,
        analysis_type=analysis_type,
        x_var=x_var,
        y_var=y_var,
        z_var=z_var,
        hole_size=hole_size,
        hole_vars=hole_vars,
        weights=weights,
        dim=d,
    )

    out = xr.Dataset(
        {
            "fraction": q_frac["fraction"],
            "duration": q_dur["duration"],
            f"conditional_{x_var}": q_means[x_var],
            f"conditional_{y_var}": q_means[y_var],
        }
    )

    if z_var and z_var in q_means:
        out[f"conditional_{z_var}"] = q_means[z_var]

    out.attrs["analysis_type"] = analysis_type

    out.attrs["hole_size"] = float(hole_size)

    return out


def smooth_savgol(
    ds: xr.Dataset,
    var_key: str,
    dim: str = "x",
    window_length: int = 5,
    polyorder: int = 2,
    **kwargs,
) -> xr.DataArray:
    """Smooth a DataArray variable using 1D Savitzky-Golay filter along dimension `dim`.

    Automatically handles non-uniform coordinates.

    """

    from scipy.signal import savgol_filter

    if var_key not in ds:
        raise KeyError(f"Variable '{var_key}' not found in dataset.")

    da = ds[var_key]

    if dim not in da.dims:
        raise KeyError(f"Dimension '{dim}' not present in variable '{var_key}'.")

    coord_vals = np.asarray(da[dim].values, dtype=float)

    diffs = np.diff(coord_vals)

    is_uniform = (
        np.allclose(diffs, diffs[0], rtol=1e-3, atol=1e-6) if diffs.size > 0 else True
    )

    if not is_uniform and diffs.size > 0:
        min_val, max_val = float(np.nanmin(coord_vals)), float(np.nanmax(coord_vals))

        pos_diffs = diffs[diffs > 0]

        step = float(np.nanmin(pos_diffs)) if pos_diffs.size > 0 else 1.0

        agrid = np.arange(min_val, max_val + step, step)

        da_interp = da.interp({dim: agrid})

        delta = step

    else:
        da_interp = da

        delta = float(diffs[0]) if diffs.size > 0 else 1.0

    sg_kwargs = dict(kwargs)

    sg_kwargs.update(
        {
            "window_length": int(window_length),
            "polyorder": int(polyorder),
            "delta": float(delta),
        }
    )

    smoothed = xr.apply_ufunc(
        savgol_filter,
        da_interp,
        input_core_dims=[[dim]],
        output_core_dims=[[dim]],
        kwargs=sg_kwargs,
    )

    if not is_uniform:
        smoothed = smoothed.interp({dim: coord_vals})

    smoothed = smoothed.transpose(*da.dims)

    smoothed.name = f"{var_key}_savgol"

    smoothed.attrs = dict(da.attrs)

    return smoothed


def smooth_spline(
    ds: xr.Dataset,
    var_key: str,
    dim: str = "x",
    s_factor: float | None = None,
    order: int = 3,
    deriv: int = 0,
) -> xr.DataArray:
    """Smooth a variable using B-Splines along dimension `dim` (robust to non-uniform data)

    with optional analytical derivative calculation.

    """

    from scipy.interpolate import BSpline, splrep

    if var_key not in ds:
        raise KeyError(f"Variable '{var_key}' not found in dataset.")

    da = ds[var_key]

    if dim not in da.dims:
        raise KeyError(f"Dimension '{dim}' not present in variable '{var_key}'.")

    coords = ds[dim]

    def _spline_smoother_func(y, x, s, k, nu):

        finite_mask = np.isfinite(y) & np.isfinite(x)

        if finite_mask.sum() <= k:
            return np.full_like(y, np.nan)

        x_fin, y_fin = x[finite_mask], y[finite_mask]

        sort_idx = np.argsort(x_fin)

        x_fin, y_fin = x_fin[sort_idx], y_fin[sort_idx]

        try:
            tck = splrep(x_fin, y_fin, s=s, k=k)

            spl = BSpline(*tck)

            if nu > 0:
                spl = spl.derivative(nu=nu)

            return spl(x)

        except (TypeError, ValueError):
            return np.full_like(y, np.nan)

    smoothed = xr.apply_ufunc(
        _spline_smoother_func,
        da,
        coords,
        input_core_dims=[[dim], [dim]],
        output_core_dims=[[dim]],
        kwargs={"s": s_factor, "k": int(order), "nu": int(deriv)},
        vectorize=True,
    )

    smoothed = smoothed.transpose(*da.dims)

    smoothed.name = f"{var_key}_spline" if deriv == 0 else f"d{var_key}_d{dim}"

    smoothed.attrs = dict(da.attrs)

    return smoothed


def non_uniform_spectra(
    t: np.ndarray,
    u: np.ndarray,
    w: np.ndarray | None = None,
    dt: float | None = None,
    K2: int | None = None,
    meanrem: bool = True,
    atw: bool = False,
    locnor: bool = False,
    selfproducts: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Estimate the autocorrelation and PSD for irregularly sampled 1D velocity data."""

    t_arr = np.asarray(t, dtype=float)

    u_arr = np.asarray(u, dtype=float)

    w_arr = (
        np.ones_like(u_arr, dtype=float) if w is None else np.asarray(w, dtype=float)
    )

    N = len(t_arr)

    if not (len(u_arr) == N and len(w_arr) == N):
        raise ValueError("time, signal, and weights vectors must have the same length.")

    if N < 2:
        raise ValueError("At least two samples are required.")

    if dt is None:
        diffs = np.diff(t_arr)

        pos_diffs = diffs[diffs > 0]

        if pos_diffs.size == 0:
            raise ValueError("Cannot infer dt from non-positive time increments.")

        dt = float(np.median(pos_diffs))

    if K2 is None:
        K2 = max(1, N // 4)

    K1 = -int(K2)

    K2 = int(K2)

    K = K2 - K1 + 1

    if atw:
        wf = np.append(t_arr[1:N] - t_arr[0 : N - 1], [0.0])

        avg_dt = (t_arr[N - 1] - t_arr[0]) / max(1, N - 1)

        wf[(wf > 5 * avg_dt) | (wf < 0)] = 0.0

        wb = np.append([0.0], t_arr[1:N] - t_arr[0 : N - 1])

        wb[(wb > 5 * avg_dt) | (wb < 0)] = 0.0

    else:
        wf = w_arr

        wb = w_arr

    if meanrem:
        sum_wb = float(np.sum(wb))

        ur = u_arr - (np.sum(wb * u_arr) / sum_wb if sum_wb != 0 else np.mean(u_arr))

    else:
        ur = u_arr

    Je = int(np.ceil(t_arr[N - 1] / float(dt))) + K2

    Je = 2 ** int(np.ceil(np.log2(max(Je, 2))))

    if atw:
        df = 1.0 / float(Je * dt)

        fe = np.roll(np.arange(-(Je // 2), Je - (Je // 2)), -(Je // 2)) * df

        U1 = np.zeros(Je, dtype=complex)

        U0 = np.zeros(Je, dtype=complex)

        Ub = np.zeros(Je, dtype=complex)

        Wb = np.zeros(Je, dtype=complex)

        if locnor:
            Ui = np.zeros(Je, dtype=complex)

            Uj = np.zeros(Je, dtype=complex)

            Qb = np.zeros(Je, dtype=complex)

        for i in range(N):
            E = np.exp(-2j * np.pi * fe * np.floor(t_arr[i] / float(dt)) * dt)

            Uf = wf[i] * ur[i] * E

            U1 += np.conj(Ub) * Uf

            Ub += wb[i] * ur[i] * E

            Wf = wf[i] * E

            U0 += np.conj(Wb) * Wf

            if locnor:
                Qf = wf[i] * (np.abs(ur[i]) ** 2) * E

                Ui += np.conj(Qb) * Wf

                Uj += np.conj(Wb) * Qf

                Qb += wb[i] * (np.abs(ur[i]) ** 2) * E

            Wb += wb[i] * E

        R1 = np.fft.ifft(U1 + np.conj(U1))

        if locnor:
            Ri = np.real(np.fft.ifft(Ui + np.conj(Uj)))

            Rj = np.real(np.fft.ifft(Uj + np.conj(Ui)))

        if (not locnor) or meanrem:
            R0 = np.real(np.fft.ifft(U0 + np.conj(U0)))

    else:
        ue = np.zeros(Je, dtype=complex)

        we = np.zeros(Je, dtype=float)

        if locnor:
            qe = np.zeros(Je, dtype=float)

        for i in range(N):
            idx = int(np.floor(t_arr[i] / dt))

            if idx < Je:
                ue[idx] += w_arr[i] * ur[i]

                we[idx] += w_arr[i]

                if locnor:
                    qe[idx] += w_arr[i] * (np.abs(ur[i]) ** 2)

        U1 = np.fft.fft(ue)

        U0 = np.fft.fft(we)

        if locnor:
            U2 = np.fft.fft(qe)

        R1 = np.fft.ifft(np.conj(U1) * U1 - np.sum(np.abs(w_arr * ur) ** 2))

        if locnor:
            Ri = np.real(
                np.fft.ifft(np.conj(U2) * U0 - np.sum(np.abs(w_arr * ur) ** 2))
            )

            Rj = np.real(
                np.fft.ifft(np.conj(U0) * U2 - np.sum(np.abs(w_arr * ur) ** 2))
            )

        if (not locnor) or meanrem:
            R0 = np.real(np.fft.ifft(np.conj(U0) * U0 - np.sum(w_arr**2)))

    if selfproducts:
        R1[0] += np.sum(wb * wf * (np.abs(ur) ** 2))

        if locnor:
            Ri[0] += np.sum(wb * wf * (np.abs(ur) ** 2))

            Rj[0] += np.sum(wb * wf * (np.abs(ur) ** 2))

        if (not locnor) or meanrem:
            R0[0] += np.sum(wb * wf)

    tau = np.roll(np.arange(K1, K2 + 1), K1) * dt

    R = np.zeros(K, dtype=complex)

    if locnor:
        sum_wb = float(np.sum(wb))

        s2u = np.sum(wb * (np.abs(ur) ** 2)) / sum_wb if sum_wb != 0 else 1.0

        for k in range(K1, K2 + 1):
            if Ri[k] * Rj[k] > 0:
                R[k] = s2u * R1[k] / np.sqrt(Ri[k] * Rj[k])

    else:
        for k in range(K1, K2 + 1):
            if R0[k] > 0:
                R[k] = R1[k] / float(R0[k])

    if meanrem:
        denom = float(np.sum(wf) * np.sum(wb) - R0[0] - 2 * np.sum(R0[1 : K2 + 1]))

        if denom != 0:
            if selfproducts:
                R += (R[0] * R0[0] + 2 * np.sum(np.real(R1[1 : K2 + 1]))) / denom

            else:
                d2 = denom - np.sum(wf * wb)

                if d2 != 0:
                    R += (
                        R[0] * R0[0]
                        + 2 * np.sum(np.real(R1[1 : K2 + 1]))
                        + np.sum(wf * wb * (np.abs(ur) ** 2))
                    ) / d2

    df = 1.0 / float(K * dt)

    f = np.roll(np.arange(-(K // 2), K - (K // 2)), -(K // 2)) * df

    S = dt * np.fft.fft(R)

    return tau, R, f, S


# ---------------------------------------------------------------------------

# Temporal helpers adapted from pyTurb (https://github.com/ajpetersen25/pyTurb,

# pyTurb/flow/flowstats.py) by Alec Petersen. Credit for the original

# algorithms belongs to the pyTurb authors; these versions operate on

# xarray PIV datasets (dims ``y, x, t``) rather than bare arrays.

# ---------------------------------------------------------------------------


def _nextpow2(i: int) -> int:
    """Smallest power of two greater than or equal to ``i`` (FFT padding)."""

    n = 1

    while n < i:
        n *= 2

    return n


def _esd_of_series(
    signal: np.ndarray,
    fs: float,
    windows: int,
    overlap: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Welch-style energy spectral density of a 1-D series.



    Adapted from pyTurb's ``esd1d`` (Alec Petersen). The signal is detrended,

    split into ``windows`` overlapping Hann-windowed segments, and the squared

    magnitudes of their zero-padded FFTs are averaged. The spectrum is scaled

    so that its integral over frequency equals the variance of the detrended

    signal. Frequencies below ``fs / window_size`` are removed.



    Deviation from pyTurb: its cutoff (``f[f >= fmin]``) was computed but never

    applied. The mask is applied here.

    """

    from scipy.integrate import trapezoid
    from scipy.signal import detrend

    if windows < 1:
        raise ValueError("windows must be >= 1")

    if not 0 <= overlap < 1:
        raise ValueError("overlap must be in [0, 1)")

    window_size = int(np.floor(len(signal) / (windows * (1 - overlap) + overlap)))

    if window_size < 2:
        raise ValueError("series is too short for the requested number of windows")

    signal = detrend(signal)

    W = np.hanning(window_size)

    on = int(np.floor(overlap * window_size))

    nfft = 2 * _nextpow2(2 * window_size - 1)

    R_hat = np.zeros((nfft, windows))

    for i in range(windows):
        start = i * on

        R_hat[:, i] = (
            np.abs(np.fft.fft(signal[start : start + window_size] * W, nfft)) ** 2
        )

    R_hat = np.nanmean(R_hat, axis=1)

    # one-sided spectrum; the n = 0 and n = N/2 bins are not doubled

    E = 2 * R_hat[: nfft // 2 + 1]

    f = fs / 2 * np.linspace(0, 1, nfft // 2 + 1)

    E = E * np.var(signal) / trapezoid(E, f)

    keep = f >= fs / window_size

    return f[keep], E[keep]


def probe_esd(
    ds: xr.Dataset,
    x0: float,
    y0: float,
    *,
    variable: str = "u",
    windows: int = 8,
    overlap: float = 0.5,
    fs: float | None = None,
    method: str = "linear",
) -> xr.Dataset:
    """Energy spectral density of a velocity component at a probe point.



    Samples ``variable`` at ``(x0, y0)`` over time (as in :func:`probef`) and

    returns its one-sided energy spectral density. Adapted from pyTurb's

    ``esd1d`` by Alec Petersen (https://github.com/ajpetersen25/pyTurb).



    Parameters

    ----------

    ds:

        PIV dataset with dims ``y, x, t``.

    x0, y0:

        Probe location in physical units (interpolated linearly by default).

    variable:

        Variable to analyse, typically ``"u"`` or ``"v"``.

    windows:

        Number of Hann-windowed segments averaged to form the estimate.

    overlap:

        Fractional overlap between segments, in ``[0, 1)``.

    fs:

        Sampling frequency. Defaults to ``1 / mean(diff(ds.t))``, so the

        result is in cycles per frame when ``t`` holds frame numbers.

    method:

        Interpolation method passed to ``DataArray.interp``.



    Returns

    -------

    xr.Dataset

        Data variable ``esd`` with dimension ``f`` (frequency) and attributes

        recording the probe location, variable, and sampling frequency.

    """

    if variable not in ds:
        raise KeyError(f"variable {variable!r} not in dataset")

    series = ds[variable].interp(x=x0, y=y0, method=method)

    values = np.asarray(series.values, dtype=float)

    if not np.all(np.isfinite(values)):
        raise ValueError(
            "probe time series contains non-finite values; fill or clean the field first"
        )

    if fs is None:
        t = np.asarray(ds["t"].values, dtype=float)

        if t.size < 2:
            raise ValueError(
                "need at least two time steps to infer the sampling frequency"
            )

        fs = 1.0 / float(np.mean(np.diff(t)))

    f, esd = _esd_of_series(values, float(fs), windows, overlap)

    out = xr.Dataset(
        {"esd": (("f",), esd)},
        coords={"f": ("f", f)},
        attrs=dict(ds.attrs),
    )

    out["esd"].attrs.update(
        long_name=f"energy spectral density of {variable}",
        probe_x=float(x0),
        probe_y=float(y0),
        fs=float(fs),
        windows=int(windows),
        overlap=float(overlap),
        source="adapted from pyTurb esd1d (Alec Petersen)",
    )

    out["f"].attrs.update(units="cycles per time unit")

    return out


def moving_average(
    ds: xr.Dataset,
    window: int = 3,
    *,
    dim: str = "t",
) -> xr.Dataset:
    """Moving average along a dimension, keeping only fully-covered windows.



    Equivalent to a 'valid'-mode convolution: the output has

    ``n - window + 1`` samples along ``dim``. Adapted from pyTurb's

    ``moving_average`` by Alec Petersen (https://github.com/ajpetersen25/pyTurb).



    Parameters

    ----------

    ds:

        PIV dataset (or any xarray object with ``dim``).

    window:

        Number of samples averaged at each position (>= 1).

    dim:

        Dimension to average along; defaults to time ``"t"``.

    """

    if window < 1:
        raise ValueError("window must be >= 1")

    if dim not in ds.dims:
        raise ValueError(f"dimension {dim!r} not in dataset")

    smoothed = ds.rolling({dim: window}, center=False).mean()

    return smoothed.isel({dim: slice(window - 1, None)}).assign_attrs(ds.attrs)


import numpy as np


def tke_budget(ds, nu=None, rho=1.0, method="central"):

    if "t" not in ds.dims or ds.sizes.get("t", 1) < 2:
        raise ValueError(
            "tke_budget requires a multi-frame dataset with 't' dimension (>=2 frames)."
        )

    x = np.asarray(ds["x"].values, dtype=float)

    y = np.asarray(ds["y"].values, dtype=float)

    dx = float(np.mean(np.diff(x))) if len(x) > 1 else 1.0

    dy = float(np.mean(np.diff(y))) if len(y) > 1 else 1.0

    has_w = "w" in ds.data_vars

    U = ds["u"].to_numpy()  # (y,x,t) or (y,x,t)

    V = ds["v"].to_numpy()

    # ensure shape (ny,nx,nt)

    if U.ndim == 2:
        U = U[:, :, None]
        V = V[:, :, None]

    W = ds["w"].to_numpy() if has_w else None

    if W is not None and W.ndim == 2:
        W = W[:, :, None]

    nt = U.shape[2]

    Ubar = U.mean(axis=2)

    Vbar = V.mean(axis=2)

    Wbar = W.mean(axis=2) if W is not None else None

    up = U - Ubar[:, :, None]

    vp = V - Vbar[:, :, None]

    wp = (W - Wbar[:, :, None]) if W is not None else None

    # Reynolds stresses <u_i' u_j'>

    ruu = (up**2).mean(axis=2)

    rvv = (vp**2).mean(axis=2)

    ruv = (up * vp).mean(axis=2)

    if W is not None:
        rww = (wp**2).mean(axis=2)

        ruw = (up * wp).mean(axis=2)

        rvw = (vp * wp).mean(axis=2)

    else:
        rww = np.zeros_like(ruu)
        ruw = np.zeros_like(ruu)
        rvw = np.zeros_like(ruu)

    k = 0.5 * (ruu + rvv + rww)

    # gradients of mean

    def grad(f, axis, h):

        return np.gradient(f, h, axis=axis)

    dUdx = grad(Ubar, 1, dx)
    dUdy = grad(Ubar, 0, dy)

    dVdx = grad(Vbar, 1, dx)
    dVdy = grad(Vbar, 0, dy)

    production = -(ruu * dUdx + ruv * dUdy + ruv * dVdx + rvv * dVdy)

    if W is not None:
        dWdx = grad(Wbar, 1, dx)
        dWdy = grad(Wbar, 0, dy)

        production = production - (
            ruw * dWdx + rvw * dWdy + rww * 0.0
        )  # z-deriv unavailable in 2D

    # advection

    dkdx = grad(k, 1, dx)
    dkdy = grad(k, 0, dy)

    advection = Ubar * dkdx + Vbar * dkdy

    if W is not None and Wbar is not None:
        advection = advection + Wbar * 0.0

    # turbulent transport: -d/dx(<up*kp'>) - d/dy(<vp*kp'>)

    kp = 0.5 * (up**2 + vp**2 + (wp**2 if wp is not None else 0.0))

    flux_x = (up * kp).mean(axis=2)

    flux_y = (vp * kp).mean(axis=2)

    turb_transport = -grad(flux_x, 1, dx) - grad(flux_y, 0, dy)

    # dissipation

    if nu is None:
        dissipation = np.full_like(k, np.nan)

        visc_diff = np.full_like(k, np.nan)

    else:
        # per-frame gradients of fluctuations

        dudx = np.zeros_like(U)
        dudy = np.zeros_like(U)

        dvdx = np.zeros_like(V)
        dvdy = np.zeros_like(V)

        for i in range(nt):
            dudx[:, :, i] = np.gradient(up[:, :, i], dx, axis=1)

            dudy[:, :, i] = np.gradient(up[:, :, i], dy, axis=0)

            dvdx[:, :, i] = np.gradient(vp[:, :, i], dx, axis=1)

            dvdy[:, :, i] = np.gradient(vp[:, :, i], dy, axis=0)

        eps_sum = (dudx**2 + dudy**2 + dvdx**2 + dvdy**2).mean(axis=2)

        if W is not None and wp is not None:
            dwdx = np.zeros_like(W)
            dwdy = np.zeros_like(W)

            for i in range(nt):
                dwdx[:, :, i] = np.gradient(wp[:, :, i], dx, axis=1)

                dwdy[:, :, i] = np.gradient(wp[:, :, i], dy, axis=0)

            eps_sum = eps_sum + (dwdx**2 + dwdy**2).mean(axis=2)

        dissipation = nu * eps_sum

        # viscous diffusion

        d2kdx2 = np.gradient(np.gradient(k, dx, axis=1), dx, axis=1)

        d2kdy2 = np.gradient(np.gradient(k, dy, axis=0), dy, axis=0)

        visc_diff = nu * (d2kdx2 + d2kdy2)

    residual = production - dissipation - advection - turb_transport - visc_diff

    # build dataset

    coords = {"y": ds["y"], "x": ds["x"]}

    out = xr.Dataset(
        data_vars={
            "k": (("y", "x"), k),
            "production": (("y", "x"), production),
            "dissipation": (("y", "x"), dissipation),
            "advection": (("y", "x"), advection),
            "turbulent_transport": (("y", "x"), turb_transport),
            "viscous_diffusion": (("y", "x"), visc_diff),
            "residual": (("y", "x"), residual),
        },
        coords=coords,
        attrs=ds.attrs.copy(),
    )

    for v in [
        "k",
        "production",
        "dissipation",
        "advection",
        "turbulent_transport",
        "viscous_diffusion",
        "residual",
    ]:
        out[v].attrs["units"] = "(m/s)^3/m" if v != "k" else "(m/s)^2"

        out[v].attrs["standard_name"] = v

    out.attrs["nu"] = nu if nu is not None else "None"

    out.attrs["rho"] = rho

    return out


def convergence_analysis(
    ds, quantities=None, kernel="cumulative", window=None, threshold=0.05, point=None
):
    if quantities is None:
        quantities = ["u", "v", "uu", "vv", "uv", "k"]
    if "t" not in ds.dims or ds.sizes.get("t", 0) < 2:
        raise ValueError(
            "convergence_analysis requires a multi-frame dataset with 't'."
        )
    np.asarray(ds["x"].values, dtype=float)
    np.asarray(ds["y"].values, dtype=float)
    nt = ds.sizes["t"]
    # spatial index for point
    if point is None:
        # spatial mean over all grid points
        def spatial_mean(arr):
            return (
                arr.reshape(arr.shape[0] * arr.shape[1], arr.shape[2]).mean(axis=0)
                if arr.ndim == 3
                else arr.mean()
            )
    else:
        _iy, _ix = point
    # compute per-frame arrays
    U = ds["u"].to_numpy()
    V = ds["v"].to_numpy()
    if U.ndim == 2:
        U = U[:, :, None]
        V = V[:, :, None]
    # cumulative mean of u,v
    np.zeros_like(U)
    np.zeros_like(V)
    # running means
    np.zeros(U.shape[:2])
    np.zeros(V.shape[:2])
    # store series
    series = {q: np.zeros(nt) for q in quantities}
    # fluctuations cumulative not trivial; do incremental Welford for stresses
    # We'll compute cumulative stresses by recomputing mean over first n frames (O(nt^2) but fine for tests)
    for n in range(1, nt + 1):
        Us = U[:, :, :n]
        Vs = V[:, :, :n]
        Ubar = Us.mean(axis=2)
        Vbar = Vs.mean(axis=2)
        up = Us - Ubar[:, :, None]
        vp = Vs - Vbar[:, :, None]
        uu = (up**2).mean(axis=2)
        vv = (vp**2).mean(axis=2)
        uv = (up * vp).mean(axis=2)
        k = 0.5 * (uu + vv)
        fields = {"u": Ubar, "v": Vbar, "uu": uu, "vv": vv, "uv": uv, "k": k}
        for q in quantities:
            f = fields[q]
            if point is None:
                val = float(np.nanmean(f))
            else:
                val = float(f[point[0], point[1]])
            series[q][n - 1] = val
    # convergence N: smallest n such that relative change over last 5 (or window) < threshold for 3 consecutive
    conv_n = {}
    m = window if window is not None else min(5, nt // 4 if nt // 4 > 1 else 2)
    for q in quantities:
        s = series[q]
        cn = nt
        # relative change
        for n in range(m + 1, nt + 1):
            prev = s[n - m - 1]
            cur = s[n - 1]
            rel = abs(cur - prev) / (abs(prev) + 1e-12)
            if rel < threshold:
                # check few consecutive
                ok = True
                for j in range(1, 4):
                    if n + j - 1 >= nt:
                        ok = False
                        break
                    p2 = s[n + j - 2]
                    c2 = s[n + j - 1]
                    if abs(c2 - p2) / (abs(p2) + 1e-12) >= threshold:
                        ok = False
                        break
                if ok:
                    cn = n
                    break
        conv_n[q] = int(cn)
    # build dataset
    out = xr.Dataset(coords={"n": np.arange(1, nt + 1)})
    for q in quantities:
        out[q] = (("n",), series[q])
        out[q].attrs["units"] = "varies"
        out[q].attrs["convergence_n"] = conv_n[q]
    out.attrs["threshold"] = threshold
    out.attrs["kernel"] = kernel
    return out


from scipy import ndimage


def detect_vortices(ds, criterion="gamma2", threshold=0.5, sign="all", min_area=4):
    # Compute field from ds via this module's gamma/gamma2/Q functions
    if criterion == "gamma2":
        tmp = gamma2(ds)
        field = (
            tmp["gamma2"].to_numpy()
            if "gamma2" in tmp.data_vars
            else tmp[next(iter(tmp.data_vars))].to_numpy()
        )
    elif criterion == "gamma1":
        tmp = gamma1(ds)
        field = (
            tmp["gamma1"].to_numpy()
            if "gamma1" in tmp.data_vars
            else tmp[next(iter(tmp.data_vars))].to_numpy()
        )
    elif criterion == "q":
        tmp = q_criterion(ds)
        field = (
            tmp["Q"].to_numpy()
            if "Q" in tmp.data_vars
            else tmp[next(iter(tmp.data_vars))].to_numpy()
        )
    else:
        # fallback: vorticity
        w = ds["w"] if "w" in ds.data_vars else None
        if w is None:
            # compute vorticity via accessor? use gradient
            field = np.zeros((ds.sizes["y"], ds.sizes["x"]))
        else:
            field = w.to_numpy()
    if field.ndim == 3:
        field = field[:, :, 0]
    mask = np.abs(field) >= threshold
    if sign == "positive":
        mask = mask & (field >= 0)
    elif sign == "negative":
        mask = mask & (field <= 0)
    labeled, nlab = ndimage.label(mask)
    vortices = []
    for lab in range(1, nlab + 1):
        region = labeled == lab
        area = int(region.sum())
        if area < min_area:
            continue
        ys, xs = np.where(region)
        cy = round(ys.mean())
        cx = round(xs.mean())
        peak_idx = np.unravel_index(np.argmax(np.abs(field) * region), field.shape)
        vortices.append(
            {
                "label": lab,
                "center": (int(peak_idx[0]), int(peak_idx[1])),
                "centroid": (cy, cx),
                "area": area,
                "peak": float(field[peak_idx]),
            }
        )
    return vortices


def spatial_vortex_probability(ds, criterion="gamma2", threshold=0.5, sign="all"):
    if "t" not in ds.dims:
        # single frame -> 0/1
        vs = detect_vortices(ds, criterion=criterion, threshold=threshold, sign=sign)
        prob = np.zeros((ds.sizes["y"], ds.sizes["x"]))
        for v in vs:
            prob[v["center"][0], v["center"][1]] = 1.0
        return xr.DataArray(prob, dims=("y", "x"), coords={"y": ds["y"], "x": ds["x"]})
    nt = ds.sizes["t"]
    prob = np.zeros((ds.sizes["y"], ds.sizes["x"]))
    for i in range(nt):
        sub = ds.isel(t=i)
        # criterion field for this frame
        vs = detect_vortices(sub, criterion=criterion, threshold=threshold, sign=sign)
        for v in vs:
            prob[v["center"][0], v["center"][1]] += 1.0
        # also mark regions? Use centers only for simplicity
    prob = prob / nt
    return xr.DataArray(prob, dims=("y", "x"), coords={"y": ds["y"], "x": ds["x"]})


def fft_spectrum_2d(ds, component="u", window="hann", detrend=True, azimuthal=True):
    x = np.asarray(ds["x"].values, dtype=float)
    y = np.asarray(ds["y"].values, dtype=float)
    nx = len(x)
    ny = len(y)
    dx = float(np.mean(np.diff(x))) if nx > 1 else 1.0
    dy = float(np.mean(np.diff(y))) if ny > 1 else 1.0
    has_t = "t" in ds.dims and ds.sizes.get("t", 1) > 1
    nt = ds.sizes["t"] if has_t else 1
    # window
    wname = str(window).lower()
    if wname.startswith("hann"):
        W = np.outer(np.hanning(ny), np.hanning(nx))
    elif wname.startswith("hamm"):
        W = np.outer(np.hamming(ny), np.hamming(nx))
    else:
        W = np.ones((ny, nx))
    wnorm = np.mean(W**2) if np.mean(W**2) > 0 else 1.0
    kx = np.fft.fftfreq(nx, d=dx) * 2 * np.pi
    ky = np.fft.fftfreq(ny, d=dy) * 2 * np.pi
    KX, KY = np.meshgrid(np.fft.fftshift(kx), np.fft.fftshift(ky))
    K = np.sqrt(KX**2 + KY**2)
    E2d_sum = np.zeros((ny, nx))
    for i in range(nt):
        if component == "u":
            sl = ds["u"].isel(t=i).to_numpy() if has_t else ds["u"].to_numpy()
        elif component == "v":
            sl = ds["v"].isel(t=i).to_numpy() if has_t else ds["v"].to_numpy()
        else:
            u = ds["u"].isel(t=i).to_numpy() if has_t else ds["u"].to_numpy()
            v = ds["v"].isel(t=i).to_numpy() if has_t else ds["v"].to_numpy()
            sl = np.sqrt(u * u + v * v)
        sl = np.asarray(sl, dtype=float).squeeze()
        if detrend:
            sl = sl - np.nanmean(sl)
        slw = np.nan_to_num(sl) * W
        hat = np.fft.fft2(slw) / (nx * ny)
        E2d = (np.abs(hat) ** 2) / wnorm
        E2d_sum += np.fft.fftshift(E2d)
    E2D = E2d_sum / nt
    E_kx = E2D.sum(axis=0)
    E_ky = E2D.sum(axis=1)
    data_vars = {
        "E2D": (("ky", "kx"), E2D),
        "E_kx": (("kx",), E_kx),
        "E_ky": (("ky",), E_ky),
    }
    coords = {"kx": np.fft.fftshift(kx), "ky": np.fft.fftshift(ky)}
    if azimuthal:
        dk = min(2 * np.pi / (nx * dx), 2 * np.pi / (ny * dy))
        kmax = K.max()
        kbins = np.arange(0, kmax + dk, dk)
        kc = 0.5 * (kbins[:-1] + kbins[1:])
        Er = np.zeros(len(kc))
        for bi in range(len(kc)):
            msk = (K >= kbins[bi]) & (K < kbins[bi + 1])
            if msk.sum() > 0:
                Er[bi] = E2D[msk].mean() * (kbins[bi + 1] - kbins[bi])  # approx
        data_vars["E_radial"] = (("k",), Er)
        coords["k"] = kc
    out = xr.Dataset(data_vars=data_vars, coords=coords, attrs=ds.attrs.copy())
    out.attrs["component"] = component
    return out


def reynolds_stress_std(ds, ddof=1):
    # std of Reynolds stresses across time? Compute std of uu, vv, uv over t if present
    if "t" not in ds.dims or ds.sizes.get("t", 1) < 2:
        raise ValueError("reynolds_stress_std requires multi-frame data.")
    U = ds["u"].to_numpy()
    V = ds["v"].to_numpy()
    if U.ndim == 2:
        U = U[:, :, None]
        V = V[:, :, None]
    U.shape[2]
    Ubar = U.mean(axis=2)
    Vbar = V.mean(axis=2)
    up = U - Ubar[:, :, None]
    vp = V - Vbar[:, :, None]
    uu = up**2
    vv = vp**2
    uv = up * vp
    # std over time of these instantaneous stresses
    uu_std = uu.std(axis=2, ddof=ddof)
    vv_std = vv.std(axis=2, ddof=ddof)
    uv_std = uv.std(axis=2, ddof=ddof)
    k_inst = 0.5 * (uu + vv)
    tke_stdv = k_inst.std(axis=2, ddof=ddof)
    out = xr.Dataset(coords={"y": ds["y"], "x": ds["x"]})
    out["uu_std"] = (("y", "x"), uu_std)
    out["vv_std"] = (("y", "x"), vv_std)
    out["uv_std"] = (("y", "x"), uv_std)
    out["tke_std"] = (("y", "x"), tke_stdv)
    return out


def tke_std(ds, mode="2d", ddof=1):
    out = reynolds_stress_std(ds, ddof=ddof)
    return out["tke_std"]


def stress_line_profile(ds, x0, y0, x1, y1, component="uu"):
    # compute Reynolds stress field for component then sample along line
    import numpy as np

    U = ds["u"].to_numpy()
    V = ds["v"].to_numpy()
    if U.ndim == 2:
        U = U[:, :, None]
        V = V[:, :, None]
    Ubar = U.mean(axis=2)
    Vbar = V.mean(axis=2)
    up = U - Ubar[:, :, None]
    vp = V - Vbar[:, :, None]
    if component == "uu":
        field = (up**2).mean(axis=2)
    elif component == "vv":
        field = (vp**2).mean(axis=2)
    elif component == "uv":
        field = (up * vp).mean(axis=2)
    else:
        field = 0.5 * ((up**2).mean(axis=2) + (vp**2).mean(axis=2))
    x = np.asarray(ds["x"].values, dtype=float)
    y = np.asarray(ds["y"].values, dtype=float)
    n = 50
    xs = np.linspace(x0, x1, n)
    ys = np.linspace(y0, y1, n)
    # nearest neighbor sampling
    vals = []
    for xx, yy in zip(xs, ys):
        ix = int(np.argmin(np.abs(x - xx)))
        iy = int(np.argmin(np.abs(y - yy)))
        vals.append(field[iy, ix])
    dist = np.sqrt((xs - xs[0]) ** 2 + (ys - ys[0]) ** 2)
    out = xr.Dataset(coords={"s": dist})
    out["value"] = (("s",), np.asarray(vals))
    out["x"] = (("s",), xs)
    out["y"] = (("s",), ys)
    out.attrs["component"] = component
    return out


def anisotropy_tensor(ds):
    # Reynolds stresses
    U = ds["u"].to_numpy()
    V = ds["v"].to_numpy()
    if U.ndim == 2:
        U = U[:, :, None]
        V = V[:, :, None]
    Ubar = U.mean(axis=2)
    Vbar = V.mean(axis=2)
    up = U - Ubar[:, :, None]
    vp = V - Vbar[:, :, None]
    ruu = (up**2).mean(axis=2)
    rvv = (vp**2).mean(axis=2)
    ruv = (up * vp).mean(axis=2)
    0.5 * (ruu + rvv)
    # anisotropy tensor b_ij = R_ij/(2k) - delta_ij/3 (2D approx; w'=0 assumed -> rww=0? use 0)
    # R_ij matrix entries: ruu, ruv; rvv. Trace = ruu+rvv (+rww=0). k = 0.5*trace.
    trace = ruu + rvv
    # avoid div by zero
    denom = np.where(trace > 0, trace, 1.0)
    b_xx = ruu / denom - 1.0 / 3.0
    b_yy = rvv / denom - 1.0 / 3.0
    b_xy = ruv / denom
    ruv / denom
    out = xr.Dataset(coords={"y": ds["y"], "x": ds["x"]})
    out["b_xx"] = (("y", "x"), b_xx)
    out["b_yy"] = (("y", "x"), b_yy)
    out["b_xy"] = (("y", "x"), b_xy)
    return out


def anisotropy_invariants(ds):
    at = anisotropy_tensor(ds)
    bxx = at["b_xx"].to_numpy()
    byy = at["b_yy"].to_numpy()
    bxy = at["b_xy"].to_numpy()
    # II = -0.5 b_ij b_ji ; III = det(b)
    b2_xx = bxx * bxx + bxy * bxy
    b2_yy = bxy * bxy + byy * byy
    II = -0.5 * (b2_xx + b2_yy)  # trace of b^2 with sign
    # III = det(b) in 2D (with third eigenvalue from incompressibility? approximate)
    III = bxx * byy - bxy * bxy
    out = xr.Dataset(coords={"y": ds["y"], "x": ds["x"]})
    out["neg_II"] = (("y", "x"), -II)
    out["III"] = (("y", "x"), III)
    return out


def barycentric_map(ds):
    inv = anisotropy_invariants(ds)
    negII = inv["neg_II"].to_numpy()
    III = inv["III"].to_numpy()
    # barycentric coordinates (approx): x = III^(1/3)? Use simple mapping
    # Standard barycentric: C1 = (III + 1/27? )... We'll provide normalized invariants as coords.
    x_b = III
    y_b = negII
    out = xr.Dataset(coords={"y": ds["y"], "x": ds["x"]})
    out["x_b"] = (("y", "x"), x_b)
    out["y_b"] = (("y", "x"), y_b)
    return out
