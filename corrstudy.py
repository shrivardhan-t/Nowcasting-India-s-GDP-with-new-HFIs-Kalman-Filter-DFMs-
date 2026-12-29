"""Descriptive correlation study: indicators vs GDP growth (same quarter, lead/lag, month-of-quarter, redundancy).
DESCRIPTIVE ONLY: nothing here may be used to select or weight indicators for a backtest on the same quarters."""
import numpy as np
import pandas as pd
from scipy import stats

COVID = ("2020-06-30", "2021-06-30")
COVID_LONG = ("2020-06-30", "2022-09-30")


def quarter_views(panel):
    """Monthly panel -> dict of quarterly frames (index = quarter end). m1/m2/m3 = 1st/2nd/3rd month of the quarter;
    avg12 = mean of months 1-2, avg123 = full-quarter mean. Strict: NaN unless every month needed is present."""
    qe = pd.date_range(panel.index.min() + pd.offsets.QuarterEnd(0), panel.index.max(), freq="QE")
    out = {}
    for name, back in (("m1", 2), ("m2", 1), ("m3", 0)):
        idx = [q - pd.offsets.MonthEnd(back) for q in qe]
        out[name] = panel.reindex(idx).set_axis(qe)
    out["avg12"] = (out["m1"] + out["m2"]) / 2
    out["avg123"] = (out["m1"] + out["m2"] + out["m3"]) / 3
    return out


def sample_masks(index, covid=COVID, covid_long=COVID_LONG, post_start="2022-12-31"):
    ix = pd.DatetimeIndex(index)
    inw = lambda a, b: (ix >= pd.Timestamp(a)) & (ix <= pd.Timestamp(b))
    return {"full": pd.Series(True, index=ix),
            "excl_covid": pd.Series(~inw(*covid), index=ix),
            "excl_covid_long": pd.Series(~inw(*covid_long), index=ix),
            "post_2022": pd.Series(ix >= pd.Timestamp(post_start), index=ix)}


def _pairs(y, x, keep):
    return pd.concat([y[keep].rename("y"), x.reindex(y.index)[keep].rename("x")], axis=1).dropna()


def lag_corr(Q, y, masks, lags=(-2, -1, 0, 1, 2), min_n=10):
    """Correlation of GDP growth in quarter t with the indicator in quarter t-k.
    k > 0: indicator k quarters BEFORE the GDP quarter (leads). k < 0: indicator in a LATER quarter."""
    rows = []
    for sname, m in masks.items():
        keep = m.reindex(y.index).fillna(False).values
        for k in lags:
            Xk = Q.shift(k)
            for c in Q.columns:
                d = _pairs(y, Xk[c], keep)
                r = d["y"].corr(d["x"]) if len(d) >= min_n and d["x"].std() > 0 else np.nan
                rows.append(dict(sample=sname, series=c, lag=k, r=r, n=len(d)))
    return pd.DataFrame(rows)


def adj_p(x, yv):
    """Pearson r with a p-value that allows for persistence (Bartlett effective sample size)."""
    n = len(x)
    r = float(np.clip(np.corrcoef(x, yv)[0, 1], -0.999999, 0.999999))
    rx, ry = pd.Series(x).autocorr(1), pd.Series(yv).autocorr(1)
    rx, ry = (0.0 if np.isnan(rx) else rx), (0.0 if np.isnan(ry) else ry)
    f = (1 - rx * ry) / (1 + rx * ry) if (1 + rx * ry) > 0.05 else 1.0
    neff = float(np.clip(n * f, 4, n))
    t = r * np.sqrt((neff - 2) / (1 - r ** 2))
    return r, n, neff, float(2 * stats.t.sf(abs(t), df=neff - 2))


def bh_fdr(p):
    """Benjamini-Hochberg q-values (NaNs pass through)."""
    p = np.asarray(p, float)
    out = np.full(len(p), np.nan)
    ok = np.where(~np.isnan(p))[0]
    order = ok[np.argsort(p[ok])]
    m, prev = len(order), 1.0
    for rank in range(m, 0, -1):
        i = order[rank - 1]
        prev = min(prev, p[i] * m / rank)
        out[i] = prev
    return out


def lag0_table(Q, y, masks, min_n=10):
    """Same-quarter correlation with persistence-adjusted p-values and FDR q-values (per sample)."""
    rows = []
    for sname, m in masks.items():
        keep = m.reindex(y.index).fillna(False).values
        for c in Q.columns:
            d = _pairs(y, Q[c], keep)
            if len(d) < min_n or d["x"].std() == 0:
                rows.append(dict(sample=sname, series=c, r=np.nan, n=len(d), n_eff=np.nan, p_adj=np.nan))
                continue
            r, n, neff, p = adj_p(d["x"].values, d["y"].values)
            rows.append(dict(sample=sname, series=c, r=r, n=n, n_eff=neff, p_adj=p))
    T = pd.DataFrame(rows)
    T["q_fdr"] = T.groupby("sample")["p_adj"].transform(lambda s: pd.Series(bh_fdr(s.values), index=s.index))
    return T


def month_table(views, y, masks, windows=("m1", "m2", "m3", "avg12", "avg123"), min_n=10):
    """How early does each indicator already correlate with the quarter's GDP growth?"""
    rows = []
    for sname, m in masks.items():
        keep = m.reindex(y.index).fillna(False).values
        for w in windows:
            X = views[w]
            for c in X.columns:
                d = _pairs(y, X[c], keep)
                r = d["y"].corr(d["x"]) if len(d) >= min_n and d["x"].std() > 0 else np.nan
                rows.append(dict(sample=sname, series=c, window=w, r=r, n=len(d)))
    return pd.DataFrame(rows)


def timing_flags(L, sample="excl_covid", margin=0.10):
    """Flag series whose correlation with GDP is clearly stronger with a LATER quarter's indicator than the same quarter's."""
    t = L[L["sample"] == sample].pivot(index="series", columns="lag", values="r").dropna(how="all")
    neg = [k for k in t.columns if k < 0]
    rows = []
    for c in t.index:
        r0 = t.loc[c, 0] if 0 in t.columns else np.nan
        rneg = t.loc[c, neg].abs().max() if neg else np.nan
        best = t.loc[c].abs().idxmax() if t.loc[c].notna().any() else np.nan
        rows.append(dict(series=c, r_lag0=round(r0, 2), best_lag=best, best_abs_r=round(t.loc[c].abs().max(), 2),
                         max_abs_r_later_quarters=round(rneg, 2),
                         timing_flag=bool(rneg > abs(r0) + margin) if not (np.isnan(rneg) or np.isnan(r0)) else False))
    return pd.DataFrame(rows).set_index("series")


def redundancy(Q, y, masks, sample="excl_covid", min_n=10):
    keep = masks[sample].reindex(y.index).fillna(False).values
    return Q.reindex(y.index)[keep].corr(min_periods=min_n)


def diff_corr(Q, y, masks, min_n=10):
    """Robustness to persistence: correlate quarter-on-quarter CHANGES in the indicator and in GDP growth."""
    dy, dQ = y.diff(), Q.diff()
    rows = []
    for sname, m in masks.items():
        mm = m.reindex(y.index).fillna(False)
        keep = (mm & mm.shift(1, fill_value=False)).values
        for c in Q.columns:
            d = _pairs(dy, dQ[c], keep)
            r = d["y"].corr(d["x"]) if len(d) >= min_n and d["x"].std() > 0 else np.nan
            rows.append(dict(sample=sname, series=c, r_changes=r, n=len(d)))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- plots
def plot_lag_heatmap(L, sample="excl_covid", path=None):
    import matplotlib.pyplot as plt
    t = L[L["sample"] == sample].pivot(index="series", columns="lag", values="r").dropna(how="all")
    fig, ax = plt.subplots(figsize=(6, 0.4 * len(t) + 1.5))
    im = ax.imshow(t.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(t.shape[1])); ax.set_xticklabels(t.columns)
    ax.set_yticks(range(t.shape[0])); ax.set_yticklabels(t.index)
    for i in range(t.shape[0]):
        for j in range(t.shape[1]):
            if not np.isnan(t.values[i, j]):
                ax.text(j, i, f"{t.values[i, j]:.2f}", ha="center", va="center", fontsize=7)
    ax.set_xlabel("lag k (quarters): +k = indicator k quarters before GDP quarter, -k = later quarter")
    ax.set_title(f"Correlation with GDP growth ({sample})"); fig.colorbar(im)
    fig.tight_layout()
    if path: fig.savefig(path, dpi=150)
    return fig


def plot_month_chart(M, sample="excl_covid", path=None):
    import matplotlib.pyplot as plt
    t = M[(M["sample"] == sample) & (M["window"].isin(["m1", "avg12", "avg123"]))].pivot(index="series", columns="window", values="r")
    t = t[["m1", "avg12", "avg123"]].dropna(how="all").sort_values("avg123")
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(t) + 1.5))
    y0 = np.arange(len(t))
    for j, (col, lab) in enumerate([("m1", "month 1 only"), ("avg12", "months 1-2"), ("avg123", "full quarter")]):
        ax.barh(y0 + (j - 1) * 0.27, t[col].values, height=0.27, label=lab)
    ax.set_yticks(y0); ax.set_yticklabels(t.index); ax.axvline(0, color="k", lw=0.5)
    ax.set_xlabel("correlation with the quarter's GDP growth"); ax.legend(); ax.set_title(f"How early does each indicator carry information? ({sample})")
    fig.tight_layout()
    if path: fig.savefig(path, dpi=150)
    return fig


def plot_corr_matrix(C, path=None):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(C.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(C))); ax.set_xticklabels(C.columns, rotation=90, fontsize=7)
    ax.set_yticks(range(len(C))); ax.set_yticklabels(C.index, fontsize=7)
    ax.set_title("Correlation among indicators (quarterly averages)"); fig.colorbar(im)
    fig.tight_layout()
    if path: fig.savefig(path, dpi=150)
    return fig
