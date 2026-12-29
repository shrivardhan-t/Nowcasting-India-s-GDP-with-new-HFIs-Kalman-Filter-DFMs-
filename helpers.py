import numpy as np
import pandas as pd
from scipy import stats


def growth(s, kind="yoy", periods_per_year=12):
    """Log growth in percent. kind: 'yoy' or 'pop' (period on period)."""
    s = s.astype(float)
    if (s.dropna() <= 0).any():
        raise ValueError("log growth needs strictly positive values")
    lag = periods_per_year if kind == "yoy" else 1
    return 100 * (np.log(s) - np.log(s.shift(lag)))


def available_as_of(series_dict, lags_days, asof):
    """Pseudo-real-time information set.

    series_dict: {name: Series indexed by period-END date}
    lags_days:   {name: days after period end that the value is published}
    Returns each series cut to what was published by `asof`.
    """
    asof = pd.Timestamp(asof)
    out = {}
    for name, s in series_dict.items():
        published = s.index + pd.Timedelta(days=int(lags_days[name]))
        out[name] = s[published <= asof]
    return out


def rmse(e):
    e = np.asarray(e, float)
    return float(np.sqrt(np.nanmean(e ** 2)))


def mae(e):
    e = np.asarray(e, float)
    return float(np.nanmean(np.abs(e)))


def dm_test(e1, e2, h=1, power=2):
    """Diebold-Mariano test with Harvey-Leybourne-Newbold small-sample correction.

    e1, e2: forecast errors of model 1 and model 2 (same length).
    Negative statistic means model 1 has the smaller loss.
    """
    e1, e2 = np.asarray(e1, float), np.asarray(e2, float)
    d = np.abs(e1) ** power - np.abs(e2) ** power
    d = d[~np.isnan(d)]
    T = len(d)
    dbar = d.mean()
    var = np.var(d, ddof=0)
    for k in range(1, h):
        cov = np.mean((d[k:] - dbar) * (d[:-k] - dbar))
        var += 2 * cov
    var = var / T
    if var <= 0:
        return {"stat": np.nan, "pvalue": np.nan, "better": None, "T": T}
    dm = dbar / np.sqrt(var)
    hln = dm * np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    p = 2 * (1 - stats.t.cdf(abs(hln), df=T - 1))
    return {"stat": float(hln), "pvalue": float(p),
            "better": "model 1" if dbar < 0 else "model 2", "T": T}


def audit_series(s, name=None, freq=None):
    """One-row audit of a series: coverage, gaps, outliers."""
    s = s.sort_index()
    freq = freq or pd.infer_freq(s.index)
    full = pd.date_range(s.index.min(), s.index.max(), freq=freq) if freq else s.index
    s_full = s.reindex(full)
    d = s_full.diff().dropna()
    mad = np.median(np.abs(d - d.median())) or np.nan
    robust_z = (d - d.median()) / (1.4826 * mad) if mad == mad else d * np.nan
    na = s_full.isna()
    runs = (na != na.shift()).cumsum()
    max_gap = int(na.groupby(runs).sum().max()) if na.any() else 0
    return {
        "series": name,
        "start": s.index.min().date(),
        "end": s.index.max().date(),
        "freq": freq,
        "n_obs": int(s.notna().sum()),
        "missing_in_span": int(na.sum()),
        "max_gap": max_gap,
        "outliers_|z|>4": int((robust_z.abs() > 4).sum()),
    }


def load_series(path, date_col, value_col, period_end=True):
    """Read a user-downloaded CSV into a clean, sorted Series indexed by date.

    period_end=True snaps monthly dates to month end so that
    available_as_of() can apply release lags consistently.
    """
    df = pd.read_csv(path)
    idx = pd.to_datetime(df[date_col])
    if period_end:
        idx = idx + pd.offsets.MonthEnd(0)
    s = pd.Series(pd.to_numeric(df[value_col], errors="coerce").values, index=idx, name=value_col)
    return s[~s.index.duplicated(keep="last")].sort_index()


# ---------------------------------------------------------------- Step 2 additions

def align_to_activity(s, months=1):
    """Move a series back `months` month-ends so it lines up with the activity it
    measures (e.g. GST collected in month t mostly reflects month t-1).
    Remember: the information is NOT available earlier. Add `months` x ~30 days
    to that series' release lag when you use the release calendar."""
    return s.shift(-months, freq="ME")


def apply_transforms(panel, spec):
    """spec: {column: kind}. kinds:
       'yoy_log' : 100*(log x_t - log x_{t-12})   for positive flows/levels
       'mom_log' : 100*(log x_t - log x_{t-1})
       'diff12'  : x_t - x_{t-12}                  for series already in percent/index points
       'level'   : unchanged                       for series already seasonally neutral
    """
    out = pd.DataFrame(index=panel.index)
    for col, kind in spec.items():
        s = panel[col]
        if kind == "yoy_log":
            out[col] = growth(s, "yoy", 12)
        elif kind == "mom_log":
            out[col] = growth(s, "pop", 12)
        elif kind == "diff12":
            out[col] = s - s.shift(12)
        elif kind == "level":
            out[col] = s
        else:
            raise ValueError(f"unknown transform '{kind}' for {col}")
    return out


def missing_report(panel):
    """Per-column coverage: first/last valid date, share missing inside the span, longest gap."""
    rows = []
    for c in panel.columns:
        s = panel[c]
        v = s.dropna()
        if v.empty:
            rows.append({"series": c, "first": None, "last": None, "n_valid": 0,
                         "missing_in_span": np.nan, "pct_missing": np.nan, "longest_gap": np.nan})
            continue
        span = s.loc[v.index.min():v.index.max()]
        na = span.isna()
        runs = (na != na.shift()).cumsum()
        longest = int(na.groupby(runs).sum().max()) if na.any() else 0
        rows.append({"series": c, "first": v.index.min().date(), "last": v.index.max().date(),
                     "n_valid": int(v.shape[0]), "missing_in_span": int(na.sum()),
                     "pct_missing": round(100 * na.mean(), 1), "longest_gap": longest})
    return pd.DataFrame(rows).set_index("series")


def flag_outliers(df, z=4.0):
    """Boolean frame: True where |robust z| > z (median/MAD). Flags only; never edits data."""
    med = df.median()
    mad = (df - med).abs().median() * 1.4826
    return ((df - med).abs() / mad.replace(0, np.nan)) > z
