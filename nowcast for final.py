"""Pseudo-real-time nowcasting backtest for Indian GDP growth (YoY).

Pieces
  load_excel_panel / build_panel / load_target : your workbook -> model variables
  vintage                                      : what was published as of a date
  nowcast_ar, nowcast_bridge, nowcast_factor_bridge : the models
  pca_factors, DFMFactors                      : two ways to extract monthly factors
  run_backtest, summarize                      : evaluation
"""
import numpy as np
import pandas as pd
from helpers import growth, dm_test, rmse, mae, align_to_activity

GDP_RELEASE_LAG = 60            # days after quarter end that GDP is published (approx.)
DEFAULT_LAG = 30
OFFSETS = [-60, -30, 0, 30, 55]  # nowcast date = quarter end + offset (days)
OFFSET_LABELS = {-60: "~1 month into quarter", -30: "~2 months in", 0: "quarter end",
                 30: "+30 days", 55: "+55 days (just before GDP)"}

# ----------------------------------------------------------------------------------
# CONFIG: model variable -> workbook column(s) and transform. EDIT to match your sheet.
#   col   : a column name, or [old, new] to link (old used until it ends, then new)
#   kind  : 'level' (already YoY / index / departure), 'yoy_log' (levels -> YoY log growth), 'diff12'
#   align : months to shift back (GST: 1)
# ----------------------------------------------------------------------------------
SPEC = {
    "IIP_YoY":      dict(col=["IIP_General_Old_YoY", "IIP_General_New_YoY"], kind="level"),
    "Core8_YoY":    dict(col=["Core8_Overall_Old_YoY", "Core8_Overall_New_YoY"], kind="level"),
    "Mfg_PMI":      dict(col="Mfg_PMI", kind="level"),
    "Services_PMI": dict(col="Services_PMI", kind="level"),
    "UPI_Vol":      dict(col="UPI_Volume_Mn", kind="yoy_log", flow=True),
    "UPI_Val":      dict(col="UPI_Value_Cr", kind="yoy_log", flow=True),
    "GST_Dom":      dict(col="GST_Domestic_Cr", kind="yoy_log", align=1),
    "EWB_Count":    dict(col="EWB_Count", kind="yoy_log", flow=True),
    "EWB_Val":      dict(col="EWB_Value_Cr", kind="yoy_log", flow=True),
    "Vahan":        dict(col="Vahan_Registrations", kind="yoy_log", flow=True),
    "DGCA_Pax":     dict(col="DGCA_Passengers_Lakh", kind="yoy_log", flow=True),
    "Grid_Energy":  dict(col="Grid_Energy_Met_Mu", kind="yoy_log", flow=True),
    "NPP_Gen":      dict(col="NPP_Generation_Mu", kind="yoy_log", flow=True),
    "VIIRS":        dict(col="VIIRS_YoY_Pct", kind="level"),
    "Credit":       dict(col="NonFood_Credit_YoY_Pct", kind="level"),
    "Rain_Dep":     dict(col="Rainfall_Departure_Pct", kind="level"),
    "CWC_YoY":      dict(col="CWC_Storage_Pct_YoY", kind="level"),
}
# Days after the END of the (aligned) activity month that a value is published. VERIFY each.
LAGS = {
    "IIP_YoY": 28, "Core8_YoY": 21, "Mfg_PMI": 1, "Services_PMI": 3,
    "UPI_Vol": 2, "UPI_Val": 2, "GST_Dom": 32,           # GST: ~1 day after month t+1 ends the aligned month t
    "EWB_Count": 30, "EWB_Val": 30, "Vahan": 2, "DGCA_Pax": 45, "Grid_Energy": 2, "NPP_Gen": 2,
    "VIIRS": 90, "Credit": 45, "Rain_Dep": 2, "CWC_YoY": 2,
}
BLOCKS = {
    "traditional": ["IIP_YoY", "Core8_YoY", "Mfg_PMI", "Services_PMI"],
    "digital":     ["UPI_Vol", "UPI_Val", "GST_Dom", "EWB_Count", "EWB_Val"],
    "physical":    ["Vahan", "DGCA_Pax", "Grid_Energy", "NPP_Gen", "VIIRS"],
    "financial":   ["Credit"],
    "agri":        ["Rain_Dep", "CWC_YoY"],
}


def model_sets(blocks=None):
    """The model variants for the block-removal test."""
    b = blocks or BLOCKS
    allcols = [c for cols in b.values() for c in cols]
    sets = {"all": allcols, "traditional_only": list(b["traditional"])}
    for name, cols in b.items():
        if name != "traditional":
            sets[f"no_{name}"] = [c for c in allcols if c not in cols]
    return sets


# ------------------------------------------------------------------ data
def load_excel_panel(path, sheet="Monthly_Panel", date_col=None, header_row="auto"):
    """Read the workbook. header_row='auto' finds the row that holds your column names
    (it picks the first 15 rows' best match to the names in SPEC), so a title row above is fine.
    Or pass the row number yourself (0 = first row, 1 = second row)."""
    import warnings
    if header_row == "auto":
        probe = pd.read_excel(path, sheet_name=sheet, header=None, nrows=15)
        known = {c for cfg in SPEC.values() for c in (cfg["col"] if isinstance(cfg["col"], list) else [cfg["col"]])}
        known |= {"GDP_Linked_YoY_Pct"}
        scores = [sum(str(v).strip() in known for v in probe.iloc[i]) for i in range(len(probe))]
        header_row = int(np.argmax(scores)) if max(scores) > 0 else 0
    raw = pd.read_excel(path, sheet_name=sheet, header=header_row)
    raw.columns = [str(c).strip() for c in raw.columns]
    raw = raw.loc[:, ~(raw.columns.str.startswith("Unnamed") & raw.isna().all().values)]
    date_col = date_col or raw.columns[0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        d = pd.to_datetime(raw[date_col], errors="coerce")
    bad = d.isna()
    if bad.all():
        raise ValueError(f"No readable dates in column '{date_col}' (header row = {header_row}). "
                         f"First values: {raw[date_col].head(5).tolist()}. Pass date_col= or header_row=.")
    if bad.any():
        print(f"Dropped {int(bad.sum())} rows with unreadable dates, e.g. {raw.loc[bad, date_col].head(3).tolist()}")
    raw = raw.loc[~bad].drop(columns=[date_col])
    raw.index = d[~bad] + pd.offsets.MonthEnd(0)
    raw = raw[~raw.index.duplicated(keep="last")].sort_index()
    return raw.apply(pd.to_numeric, errors="coerce")


def build_panel(raw, spec=None, last_complete=None, per_day=False, adjust=None):
    spec = dict(spec or SPEC)
    if adjust:
        unknown = [k for k in adjust if k not in spec]
        if unknown:
            raise KeyError(f"adjust names not in SPEC: {unknown}")
        spec = {k: ({**v, **adjust[k]} if k in adjust else v) for k, v in spec.items()}
    need = sorted({c for cfg in spec.values() for c in (cfg["col"] if isinstance(cfg["col"], list) else [cfg["col"]])})
    missing = [c for c in need if c not in raw.columns]
    if missing:
        raise KeyError(f"Columns not in the workbook: {missing}. Edit SPEC to match your headers.")
    out = {}
    for name, cfg in spec.items():
        cols = cfg["col"] if isinstance(cfg["col"], list) else [cfg["col"]]
        s = raw[cols[0]]
        for c in cols[1:]:
            s = s.combine_first(raw[c])
        if cfg.get("align"):
            s = align_to_activity(s, cfg["align"]).reindex(raw.index)
        if per_day and cfg.get("flow"):
            s = s / s.index.days_in_month.values        # removes the leap-year and month-length effect
        kind = cfg["kind"]
        if kind == "yoy_log":
            s = growth(s, "yoy", 12)
        elif kind == "diff12":
            s = s - s.shift(12)
        elif kind != "level":
            raise ValueError(f"unknown kind {kind} for {name}")
        # optional, real-time-safe smoothing and de-trending (trailing windows only: never uses future data)
        if cfg.get("smooth"):
            s = s.rolling(cfg["smooth"], min_periods=cfg["smooth"]).mean()
        if cfg.get("detrend"):
            w = cfg["detrend"]
            s = s - s.shift(1).rolling(w, min_periods=max(6, int(0.6 * w))).median()
        out[name] = s
    P = pd.DataFrame(out)
    return P.loc[:last_complete] if last_complete else P


def load_target(raw, col="GDP_Linked_YoY_Pct"):
    s = raw[col].dropna()
    return s[s.index.month.isin([3, 6, 9, 12])]


def vintage(panel, lags, asof, end=None):
    """Panel as it looked on `asof`: a month's value is visible only after its release lag."""
    asof = pd.Timestamp(asof)
    out = panel.copy()
    for c in out.columns:
        pub = out.index + pd.Timedelta(days=int(lags.get(c, DEFAULT_LAG)))
        out.loc[pub > asof, c] = np.nan
    return out.loc[:end] if end is not None else out


def _published(y, qend, asof):
    yp = y[(y.index + pd.Timedelta(days=GDP_RELEASE_LAG)) <= pd.Timestamp(asof)]
    return yp[yp.index < qend]


def _mask_excluded(yp, exclude):
    """Blank out GDP quarters inside any (start, end) window so they are not used for TRAINING."""
    yp = yp.copy()
    for a, b in (exclude or []):
        yp[(yp.index >= pd.Timestamp(a)) & (yp.index <= pd.Timestamp(b))] = np.nan
    return yp


def _ols_predict(X, y, x_new, ridge=1e-3):
    X = np.column_stack([np.ones(len(X)), X])
    xn = np.r_[1.0, np.atleast_1d(x_new)]
    A = X.T @ X + ridge * np.eye(X.shape[1])
    A[0, 0] -= ridge
    return float(xn @ np.linalg.solve(A, X.T @ y))


# ------------------------------------------------------------------ models
def nowcast_ar(y, qend, asof, min_train=8, exclude=None):
    """Direct AR(1): regress y_t on y_{t-h}, where h = quarters since the last PUBLISHED GDP."""
    yp = _published(y, qend, asof)
    if len(yp) < min_train + 2:
        return np.nan
    h = (pd.Period(qend, "Q") - pd.Period(yp.index[-1], "Q")).n
    last = yp.iloc[-1]
    ypm = _mask_excluded(yp, exclude)
    full = ypm.reindex(pd.date_range(yp.index.min(), yp.index.max(), freq="QE"))
    d = pd.concat([full, full.shift(h)], axis=1).dropna()
    if len(d) < min_train or np.isnan(last):
        return np.nan
    return _ols_predict(d.iloc[:, 1:2].values, d.iloc[:, 0].values, [last])


def _qfeat(V, qend, cols):
    """Quarter-average of each column over the quarter's 3 months; if none seen, last observed value."""
    months = pd.date_range(end=qend, periods=3, freq="ME")
    m = V.reindex(months)[cols].mean(skipna=True)
    for c in cols:
        if np.isnan(m[c]):
            s = V[c].loc[:qend].dropna()
            m[c] = s.iloc[-1] if len(s) else np.nan
    return m


def nowcast_bridge(V, y, qend, asof, cols, min_train=12, exclude=None):
    """Equal-weight composite of z-scored indicators (quarter averages) -> OLS on GDP growth."""
    X = V[cols].loc[:qend]
    Z = (X - X.mean()) / X.std()
    yp = _mask_excluded(_published(y, qend, asof), exclude)
    comp = lambda q: _qfeat(Z, q, cols).mean(skipna=True)
    xs = pd.Series({q: comp(q) for q in yp.index})
    train = pd.concat([yp.rename("y"), xs.rename("x")], axis=1).dropna()
    xn = comp(qend)
    if len(train) < min_train or np.isnan(xn):
        return np.nan
    return _ols_predict(train[["x"]].values, train["y"].values, [xn])


def pca_factors(k=2):
    """Fast stand-in factor extractor: principal components with mean-filled gaps (crude ragged edge)."""
    def fn(V, qend):
        X = V.loc[:qend]
        Z = (X - X.mean()) / X.std()
        Zf = Z.fillna(0.0)
        use = Z.notna().mean(axis=1) >= 0.5
        _, _, Vt = np.linalg.svd(Zf[use].values, full_matrices=False)
        F = Zf.values @ Vt[:k].T
        return pd.DataFrame(F, index=Z.index, columns=[f"F{i+1}" for i in range(k)])
    return fn


class DFMFactors:
    """Dynamic factor model (statsmodels DynamicFactorMQ). Parameters are estimated ONCE per target
    quarter, at the earliest nowcast date; later dates re-run only the Kalman filter/smoother with
    those fixed parameters (fast). NOT tested in the build environment: run the smoke test first."""
    def __init__(self, k=2, factor_order=1, maxiter=100):
        self.k, self.factor_order, self.maxiter, self.cache = k, factor_order, maxiter, {}

    def __call__(self, V, qend):
        from statsmodels.tsa.statespace.dynamic_factor_mq import DynamicFactorMQ
        X = V.loc[:qend]
        key = (qend, tuple(X.columns))
        if key not in self.cache:
            keep = [c for c in X.columns if X[c].notna().sum() >= 12]
            mu, sd = X[keep].mean(), X[keep].std()
            Z = ((X[keep] - mu) / sd).asfreq("ME")
            mod = DynamicFactorMQ(Z, factors=self.k, factor_orders=self.factor_order,
                                  idiosyncratic_ar1=True, standardize=False)
            self.cache[key] = (mod.fit(maxiter=self.maxiter, disp=False), keep, mu, sd)
        res, keep, mu, sd = self.cache[key]
        Z = ((X[keep] - mu) / sd).asfreq("ME")
        res_h = res.apply(Z)
        return res_h.factors.smoothed.iloc[:, :self.k]


def nowcast_factor_bridge(V, y, qend, asof, cols, factor_fn, min_train=12, exclude=None):
    F = factor_fn(V[cols], qend)
    yp = _mask_excluded(_published(y, qend, asof), exclude)
    fq = lambda q: F.reindex(pd.date_range(end=q, periods=3, freq="ME")).mean()
    xs = pd.DataFrame({q: fq(q) for q in list(yp.index) + [qend]}).T
    train = pd.concat([yp.rename("y"), xs.loc[yp.index]], axis=1).dropna()
    xn = xs.loc[qend].values
    if len(train) < min_train or np.isnan(xn).any():
        return np.nan
    return _ols_predict(train[xs.columns].values, train["y"].values, xn)


# ------------------------------------------------------------------ evaluation
def run_backtest(panel, y, lags=None, sets=None, factor_fns=None, offsets=None,
                 test_start="2022-06-30", min_train=12, exclude_train=None, verbose=True):
    """For each test quarter and nowcast date: build the vintage, run every model, record the error."""
    lags = lags or LAGS
    sets = sets or model_sets()
    offsets = sorted(offsets or OFFSETS)          # ascending: DFM parameters get fitted at the earliest date
    factor_fns = factor_fns or {}
    rows = []
    qends = [q for q in y.index if q >= pd.Timestamp(test_start)]
    for qend in qends:
        if verbose:
            print("quarter", qend.date(), end=" | ")
        for off in offsets:
            asof = qend + pd.Timedelta(days=off)
            V = vintage(panel, lags, asof, end=qend).reindex(pd.date_range(panel.index.min(), qend, freq="ME"))
            act = y[qend]
            rec = lambda m, v: rows.append(dict(qend=qend, offset=off, model=m, nowcast=v, actual=act))
            rec("AR", nowcast_ar(y, qend, asof, exclude=exclude_train))
            for sname, cols in sets.items():
                cols = [c for c in cols if c in V.columns]
                rec(f"Bridge[{sname}]", nowcast_bridge(V, y, qend, asof, cols, min_train, exclude_train))
                for fname, fn in factor_fns.items():
                    rec(f"{fname}[{sname}]", nowcast_factor_bridge(V, y, qend, asof, cols, fn, min_train, exclude_train))
    if verbose:
        print()
    out = pd.DataFrame(rows)
    out["error"] = out["actual"] - out["nowcast"]
    return out


def summarize(res):
    """RMSE by model and horizon on the COMMON sample, RMSE relative to AR, and DM p-values vs AR."""
    E = res.pivot_table(index=["qend", "offset"], columns="model", values="error")
    E = E.dropna(axis=0, how="any")
    offs = sorted(E.index.get_level_values("offset").unique())
    rm = pd.DataFrame({o: E.xs(o, level="offset").pow(2).mean().pow(0.5) for o in offs})
    rel = rm.div(rm.loc["AR"])
    dm = {}
    for o in offs:
        Eo = E.xs(o, level="offset")
        dm[o] = {m: dm_test(Eo[m].values, Eo["AR"].values)["pvalue"] for m in Eo.columns if m != "AR"}
    n = E.xs(offs[0], level="offset").shape[0]
    return dict(rmse=rm.round(3), rel_rmse=rel.round(3), dm_pvalue=pd.DataFrame(dm).round(3), n_quarters=n)


# =====================================================================================
# SPECIFICATION V2 (frozen before testing): the series chosen from the literature
# =====================================================================================
# Edit the header names marked CHECK to match your workbook. NPP and OECD CLI are deliberately absent
# (NPP duplicates grid energy; CLI is revised and leading, so it is kept out of the model).
SPEC_V2 = {
    "IIP_YoY":      dict(col=["IIP_General_Old_YoY", "IIP_General_New_YoY"], kind="level"),
    "Core8_YoY":    dict(col=["Core8_Overall_Old_YoY", "Core8_Overall_New_YoY"], kind="level"),
    "Mfg_PMI":      dict(col="Mfg_PMI", kind="level"),
    "Services_PMI": dict(col="Services_PMI", kind="level"),
    "UPI_Vol":      dict(col="UPI_Volume_Mn", kind="yoy_log", flow=True, detrend=24),
    "GST_Dom":      dict(col="GST_Domestic_Cr", kind="yoy_log", align=1),
    "EWB_Count":    dict(col="EWB_Count", kind="yoy_log", flow=True, detrend=24),
    "Vahan":        dict(col="Vahan_Registrations", kind="yoy_log", flow=True),
    "DGCA_Pax":     dict(col="DGCA_Passengers_Lakh", kind="yoy_log", flow=True),
    "Grid_Energy":  dict(col="Grid_Energy_Met_Mu", kind="yoy_log", flow=True),
    "Port_Cargo":   dict(col="Port_Cargo_Tonnes", kind="yoy_log", flow=True),        # CHECK header
    "VIIRS":        dict(col="VIIRS_YoY_Pct", kind="level"),
    "Credit":       dict(col="NonFood_Credit_YoY_Pct", kind="level"),
    "Rain_Dep":     dict(col="Rainfall_Departure_Pct", kind="level"),
    "CWC_YoY":      dict(col="CWC_Storage_Pct_YoY", kind="level"),
    "Exp_NonOil":   dict(col="Exports_NonOil_USD_Mn", kind="yoy_log", flow=True),
    "Imp_Core":     dict(col="Imports_NonOilNonGold_USD_Mn", kind="yoy_log", flow=True),
    "Repo":         dict(col="Repo_Rate_Pct", kind="diff12"),                          # control; in no factor set
}
LAGS_V2 = dict(LAGS)
LAGS_V2.update({"Port_Cargo": 25, "Exp_NonOil": 16, "Imp_Core": 16, "Repo": 1, "EWB_Count": 30})   # VERIFY each
BLOCKS_V2 = {
    "core":     ["IIP_YoY", "Core8_YoY", "Mfg_PMI", "Services_PMI"],
    "digital":  ["UPI_Vol", "GST_Dom", "EWB_Count"],
    "physical": ["Vahan", "DGCA_Pax", "Grid_Energy", "Port_Cargo", "VIIRS"],
    "financial": ["Credit"],
    "agri":     ["Rain_Dep", "CWC_YoY"],
    "external": ["Exp_NonOil", "Imp_Core"],
}


def holm_adjust(p):
    """Holm step-down adjustment for multiple comparisons (NaNs pass through)."""
    p = np.asarray(p, float)
    out = np.full(len(p), np.nan)
    ok = np.where(~np.isnan(p))[0]
    order = ok[np.argsort(p[ok])]
    m, running = len(order), 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        out[i] = min(1.0, running)
    return out


def block_tests(panel, y, core, blocks, make_factor_fn, lags=None, label="DFM", test_start="2023-06-30",
                min_train=10, exclude_train=None, report_offsets=(0, 55), include_full=True, verbose=False):
    """Add one block at a time to the core and compare with the core, with Holm-adjusted p-values.
    make_factor_fn: a function returning a NEW factor extractor (never share one between panels)."""
    allb = [c for cols in blocks.values() for c in cols]
    sets = {"core": list(core)}
    for name, cols in blocks.items():
        sets[f"core+{name}"] = list(core) + [c for c in cols if c not in core]
    if include_full:
        sets["core+all"] = list(core) + [c for c in allb if c not in core]
    res = run_backtest(panel, y, lags=lags, sets=sets, factor_fns={label: make_factor_fn()}, test_start=test_start,
                       min_train=min_train, exclude_train=exclude_train, verbose=verbose)
    E = res.pivot_table(index=["qend", "offset"], columns="model", values="error")
    base = f"{label}[core]"
    rows = []

    def compare(m, other, name, off):
        Eo = E.xs(off, level="offset")[[m, other]].dropna()
        if len(Eo) < 5:
            return
        r = dm_test(Eo[m].values, Eo[other].values)
        rows.append(dict(comparison=name, offset=off, rel_rmse=round(rmse(Eo[m]) / rmse(Eo[other]), 3),
                         dm_stat=round(r["stat"], 2), p_raw=round(r["pvalue"], 4), n_quarters=len(Eo)))

    for off in report_offsets:
        Ea = E.xs(off, level="offset")
        if "AR" in Ea.columns:
            Eb = pd.DataFrame({"x": Ea[base], "AR": Ea["AR"]}).dropna()
            r = dm_test(Eb["x"].values, Eb["AR"].values)
            rows.append(dict(comparison="core vs AR", offset=off, rel_rmse=round(rmse(Eb["x"]) / rmse(Eb["AR"]), 3),
                             dm_stat=round(r["stat"], 2), p_raw=round(r["pvalue"], 4), n_quarters=len(Eb)))
        for sname in sets:
            if sname != "core":
                compare(f"{label}[{sname}]", base, f"{sname} vs core", off)
    T = pd.DataFrame(rows)
    T["p_holm"] = holm_adjust(T["p_raw"].values).round(4)
    T["verdict"] = np.where((T["p_holm"] < 0.05) & (T["rel_rmse"] < 1), "improves",
                    np.where((T["p_holm"] < 0.05) & (T["rel_rmse"] > 1), "worse", "no clear difference"))
    return T, res


def availability(V, qend, cols):
    """How many of the quarter's 3 months each series has visible in this vintage."""
    months = pd.date_range(end=qend, periods=3, freq="ME")
    return {c: int(V.reindex(months)[c].notna().sum()) for c in cols}


def nowcast_live(panel, y, cols, factor_fn, qend, asof=None, lags=None, exclude_train=None, min_train=10,
                 label="DFM2", log_path=None, kind="factor"):
    """Nowcast the CURRENT (unpublished) quarter from what is visible on `asof`, and append a dated line to a log.
    `panel` must already be trimmed to complete months (build_panel(..., last_complete=...))."""
    import os, hashlib, datetime
    lags = lags or LAGS
    qend = pd.Timestamp(qend)
    asof = pd.Timestamp(asof) if asof is not None else pd.Timestamp.today().normalize()
    V = vintage(panel, lags, asof, end=qend).reindex(pd.date_range(panel.index.min(), qend, freq="ME"))
    if kind == "bridge":          # equal-weight composite bridge (no factor model); factor_fn is ignored
        est = nowcast_bridge(V, y, qend, asof, cols, min_train, exclude_train)
    else:
        est = nowcast_factor_bridge(V, y, qend, asof, cols, factor_fn, min_train, exclude_train)
    ar = nowcast_ar(y, qend, asof, exclude=exclude_train)
    yp = _mask_excluded(_published(y, qend, asof), exclude_train)
    avail = availability(V, qend, cols)
    out = dict(logged_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
               asof=asof.date().isoformat(), quarter_end=qend.date().isoformat(), model=label,
               nowcast_yoy_pct=None if np.isnan(est) else round(float(est), 3),
               ar_benchmark_yoy_pct=None if np.isnan(ar) else round(float(ar), 3),
               n_train_quarters=int(yp.notna().sum()),
               series_months_visible=";".join(f"{c}:{n}/3" for c, n in avail.items()),
               spec_hash=hashlib.md5(",".join(cols).encode()).hexdigest()[:8])
    if log_path:
        row = pd.DataFrame([out])
        row.to_csv(log_path, mode="a", header=not os.path.exists(log_path), index=False)
    return out


def live_diagnostics(panel, y, cols, factor_fn, qend, asof=None, lags=None, exclude_train=None, min_train=10):
    """Open up the bridge regression behind a (live) nowcast: factor values, coefficients, fit by quarter."""
    lags = lags or LAGS
    qend = pd.Timestamp(qend)
    asof = pd.Timestamp(asof) if asof is not None else pd.Timestamp.today().normalize()
    V = vintage(panel, lags, asof, end=qend).reindex(pd.date_range(panel.index.min(), qend, freq="ME"))
    F = factor_fn(V[cols], qend)
    yp = _published(y, qend, asof)
    ypm = _mask_excluded(yp, exclude_train)
    fq = lambda q: F.reindex(pd.date_range(end=q, periods=3, freq="ME")).mean()
    xs = pd.DataFrame({q: fq(q) for q in list(yp.index) + [qend]}).T
    train = pd.concat([ypm.rename("y"), xs.loc[yp.index]], axis=1).dropna()
    fac = list(xs.columns)
    X = np.column_stack([np.ones(len(train)), train[fac].values])
    ridge = 1e-3
    A = X.T @ X + ridge * np.eye(X.shape[1]); A[0, 0] -= ridge
    b = np.linalg.solve(A, X.T @ train["y"].values)
    fitted = X @ b
    tab = train.rename(columns={"y": "actual"}).assign(fitted=fitted, resid=train["y"].values - fitted)
    xn = xs.loc[qend]
    mu, sd = train[fac].mean(), train[fac].std()
    contrib = pd.Series(b[1:] * (xn.values - mu.values), index=fac)
    return dict(prediction=float(np.r_[1.0, xn.values] @ b),
                coef=pd.Series(b, index=["const"] + fac).round(3).to_dict(),
                target_factor=xn.round(2).to_dict(),
                target_factor_z=((xn - mu) / sd).round(2).to_dict(),
                contribution_vs_training_mean=contrib.round(2).to_dict(),
                training_mean_growth=float(train["y"].mean()),
                residual_sd=float(tab["resid"].std()),
                train_table=tab)


# =====================================================================================
# FINAL RESULTS: V2.1 specification, the averaged (pooled) model, and the final comparison
# =====================================================================================
def add_pooled(res, dfm_name, bridge_name, pooled_name):
    """Append rows for the equal-weight average of two models' nowcasts (errors are computed against the same actual)."""
    N = res.pivot_table(index=["qend", "offset"], columns="model", values="nowcast")
    A = res.groupby(["qend", "offset"])["actual"].first()
    pooled = ((N[dfm_name] + N[bridge_name]) / 2).dropna().rename("nowcast").reset_index()
    pooled["actual"] = A.reindex(pd.MultiIndex.from_frame(pooled[["qend", "offset"]])).values
    pooled["model"] = pooled_name
    pooled["error"] = pooled["actual"] - pooled["nowcast"]
    return pd.concat([res, pooled[res.columns]], ignore_index=True)


def final_results(panel, y, core, digital, make_factor_fn, lags=None, label="DFM2", test_start="2023-06-30",
                  min_train=10, exclude_train=None, report_offsets=(0, 55), verbose=False):
    """Final specification: core + digital, DFM and bridge, and their equal-weight average ('Pooled').
    Returns accuracy tables on the COMMON sample of quarters, tests with Holm correction, and a by-quarter table."""
    sets = {"core": list(core), "core+digital": list(core) + [c for c in digital if c not in core]}
    res = run_backtest(panel, y, lags=lags, sets=sets, factor_fns={label: make_factor_fn()}, test_start=test_start,
                       min_train=min_train, exclude_train=exclude_train, verbose=verbose)
    for s in sets:
        res = add_pooled(res, f"{label}[{s}]", f"Bridge[{s}]", f"Pooled[{s}]")
    E = res.pivot_table(index=["qend", "offset"], columns="model", values="error").dropna()
    offs = sorted(E.index.get_level_values("offset").unique())
    rm = pd.DataFrame({o: E.xs(o, level="offset").pow(2).mean().pow(0.5) for o in offs})
    order = ["AR", "Bridge[core]", f"{label}[core]", "Pooled[core]",
             "Bridge[core+digital]", f"{label}[core+digital]", "Pooled[core+digital]"]
    rm = rm.loc[[m for m in order if m in rm.index]]
    rel = rm.div(rm.loc["AR"])
    final = "Pooled[core+digital]"
    comps = [("final vs AR", "AR"), ("final vs core (pooled)", "Pooled[core]"),
             ("final vs DFM alone", f"{label}[core+digital]"), ("final vs bridge alone", "Bridge[core+digital]")]
    rows = []
    for o in report_offsets:
        Eo = E.xs(o, level="offset")
        for name, other in comps:
            r = dm_test(Eo[final].values, Eo[other].values)
            rows.append(dict(comparison=name, offset=o, rel_rmse=round(rmse(Eo[final]) / rmse(Eo[other]), 3),
                             dm_stat=round(r["stat"], 2), p_raw=round(r["pvalue"], 4)))
    tests = pd.DataFrame(rows)
    p_adj = np.full(len(tests), np.nan)
    p_adj[:] = _holm(tests["p_raw"].values)
    tests["p_holm"] = np.round(p_adj, 4)
    tests["verdict"] = np.where((tests["p_holm"] < 0.05) & (tests["rel_rmse"] < 1), "final is better",
                         np.where((tests["p_holm"] < 0.05) & (tests["rel_rmse"] > 1), "final is worse", "no clear difference"))
    # by-quarter table
    N = res.pivot_table(index=["qend", "offset"], columns="model", values="nowcast")
    act = res.groupby(["qend", "offset"])["actual"].first()
    bq = pd.DataFrame({"actual": act, "final_nowcast": N[final], "ar_nowcast": N["AR"]}).dropna()
    bq["final_error"] = bq["actual"] - bq["final_nowcast"]
    bq["ar_error"] = bq["actual"] - bq["ar_nowcast"]
    bq["final_beats_ar"] = bq["final_error"].abs() < bq["ar_error"].abs()
    wins = {o: (int(bq.xs(o, level="offset")["final_beats_ar"].sum()), int(len(bq.xs(o, level="offset")))) for o in report_offsets}
    return dict(res=res, rmse=rm.round(3), rel=rel.round(3), tests=tests, by_quarter=bq, wins=wins, n_quarters=int(len(E) / len(offs)))


def _holm(p):
    return holm_adjust(p)


def plot_rel_rmse(rel, models, path=None, labels=None):
    import matplotlib.pyplot as plt
    labels = labels or OFFSET_LABELS
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for m in models:
        if m in rel.index:
            ax.plot([labels.get(o, o) for o in rel.columns], rel.loc[m].values, marker="o", label=m)
    ax.axhline(1.0, color="k", lw=0.8, ls="--"); ax.set_ylabel("RMSE relative to AR (below 1 = better)")
    ax.set_title("Nowcast error relative to the AR benchmark, by nowcast date"); ax.grid(alpha=.3); ax.legend(fontsize=8)
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right"); fig.tight_layout()
    if path: fig.savefig(path, dpi=150)
    return fig


def plot_actual_vs_nowcast(bq, offset=0, path=None):
    import matplotlib.pyplot as plt
    d = bq.xs(offset, level="offset")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(d.index, d["actual"], "k-o", label="published GDP growth")
    ax.plot(d.index, d["final_nowcast"], "-s", label="final model (average)")
    ax.plot(d.index, d["ar_nowcast"], "--^", label="AR benchmark")
    ax.set_ylabel("GDP growth, % year on year"); ax.grid(alpha=.3); ax.legend(fontsize=8)
    ax.set_title(f"Nowcast against published GDP, {OFFSET_LABELS.get(offset, offset)}"); fig.tight_layout()
    if path: fig.savefig(path, dpi=150)
    return fig
