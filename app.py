#!/usr/bin/env python3
"""
生統統計分析與可投稿級繪圖伺服器 (Biostatistics & Publication Plotting Server)
依賴套件：標準函式庫 http.server + scipy + statsmodels + seaborn + matplotlib + lifelines + pandas + numpy
"""

import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")

import base64
import io
import json
import math
import mimetypes
import threading
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
import seaborn as sns
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.plotting import add_at_risk_counts
from lifelines.statistics import (
    logrank_test,
    multivariate_logrank_test,
    pairwise_logrank_test,
)
from lifelines.utils import median_survival_times
from scipy import stats
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from statsmodels.stats.oneway import anova_oneway

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PLOT_LOCK = threading.Lock()

JOURNAL_PALETTES = {
    "Nature (NPG)": ["#E64B35", "#4DBBD5", "#00A087", "#3C5488", "#F39B7F", "#8491B4", "#91D1C2", "#DC0000", "#7E6148", "#B09C85"],
    "Lancet": ["#00468B", "#ED0000", "#42B540", "#0099B4", "#925E9F", "#FDAF91", "#AD002A", "#ADB6B6"],
    "JAMA": ["#374E55", "#DF8F44", "#00A1D5", "#B24745", "#79AF97", "#6A6599", "#80796B"],
    "NEJM": ["#BC3C29", "#0072B5", "#E18727", "#20854E", "#7876B1", "#6F99AD", "#FFDC91", "#EE4C97"],
}


def clean_val(v):
    if v is None:
        return None
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        f = float(v)
        if math.isnan(f) or math.isinf(f):
            return None
        return f
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    if isinstance(v, dict):
        return {str(k): clean_val(val) for k, val in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean_val(x) for x in v]
    return v


def to_numeric_series(s: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(s):
        return pd.to_numeric(s, errors="coerce")
    cleaned = s.astype(str).str.strip().str.replace("\u2212", "-", regex=False)
    cleaned = (
        cleaned
        .str.replace(r"^\((.*)\)$", r"-\1", regex=True)
        .str.strip()
        .str.replace(",", "", regex=False)
        .str.replace(r"^(-?)[$NT¥€£]+", r"\1", regex=True)
        .str.replace(r"%$", "", regex=True)
    )
    return pd.to_numeric(cleaned, errors="coerce")


def parse_event_series(s: pd.Series) -> tuple[pd.Series, str]:
    """將存活事件欄位正規化為 0 (censored) / 1 (event)"""
    num = pd.to_numeric(s, errors="coerce")
    valid_num = num.dropna()
    if len(valid_num) > 0 and set(valid_num.unique()).issubset({0, 1, 0.0, 1.0}):
        return num, "numeric (0/1)"

    mapping = {}
    str_vals = s.dropna().astype(str).str.strip()
    for val in str_vals.unique():
        low = val.lower()
        if low.startswith("1:") or low in {"1", "deceased", "dead", "event", "progression", "yes", "true", "死亡", "發生"}:
            mapping[val] = 1.0
        elif low.startswith("0:") or low in {"0", "living", "alive", "censored", "diseasefree", "no", "false", "存活", "設限"}:
            mapping[val] = 0.0
        else:
            raise ValueError(f"無法自動辨識存活事件值「{val}」，請使用 0/1 或 DECEASED/LIVING 等標準編碼。")

    mapped = s.map(lambda x: mapping.get(str(x).strip(), np.nan) if pd.notna(x) else np.nan)
    return mapped.astype(float), "categorical -> (0/1)"


def get_palette(name: str, n: int):
    if name in JOURNAL_PALETTES:
        cols = JOURNAL_PALETTES[name]
        return [cols[i % len(cols)] for i in range(max(1, n))]
    try:
        return sns.color_palette(name, max(1, n))
    except Exception:
        return sns.color_palette("Set2", max(1, n))


def apply_matplotlib_style(font_family: str, font_size: float):
    fallback_fonts = ["PingFang TC", "Heiti TC", "Arial Unicode MS", "DejaVu Sans"]
    font_list = [font_family] + [f for f in fallback_fonts if f != font_family]
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = font_list
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["font.size"] = font_size
    plt.rcParams["axes.titlesize"] = font_size * 1.15
    plt.rcParams["axes.labelsize"] = font_size
    plt.rcParams["xtick.labelsize"] = font_size * 0.88
    plt.rcParams["ytick.labelsize"] = font_size * 0.88
    plt.rcParams["legend.fontsize"] = font_size * 0.85
    plt.rcParams["svg.fonttype"] = "none"  # SVG 保留可編輯文字


def apply_axis_controls(ax, params: dict):
    x_min = params.get("x_min")
    x_max = params.get("x_max")
    y_min = params.get("y_min")
    y_max = params.get("y_max")
    x_step = params.get("x_tick_step")
    y_step = params.get("y_tick_step")
    x_rot = float(params.get("x_rotation", 0) or 0)

    if x_min is not None or x_max is not None:
        cur_xmin, cur_xmax = ax.get_xlim()
        ax.set_xlim(
            float(x_min) if x_min not in (None, "") else cur_xmin,
            float(x_max) if x_max not in (None, "") else cur_xmax,
        )
    if y_min is not None or y_max is not None:
        cur_ymin, cur_ymax = ax.get_ylim()
        ax.set_ylim(
            float(y_min) if y_min not in (None, "") else cur_ymin,
            float(y_max) if y_max not in (None, "") else cur_ymax,
        )

    if x_step not in (None, "") and float(x_step) > 0:
        ax.xaxis.set_major_locator(ticker.MultipleLocator(float(x_step)))
    if y_step not in (None, "") and float(y_step) > 0:
        ax.yaxis.set_major_locator(ticker.MultipleLocator(float(y_step)))

    if x_rot != 0:
        for lbl in ax.get_xticklabels():
            lbl.set_rotation(x_rot)
            lbl.set_ha("right" if 0 < x_rot < 90 else "center")

    if params.get("show_grid", True):
        ax.grid(True, linestyle="--", alpha=0.35, linewidth=0.7)
        ax.set_axisbelow(True)
    else:
        ax.grid(False)

    if params.get("despine", True):
        sns.despine(ax=ax)


def fig_to_outputs(fig, dpi: int = 300) -> dict:
    png_buf = io.BytesIO()
    fig.savefig(png_buf, format="png", dpi=dpi, bbox_inches="tight", facecolor="white")
    png_b64 = base64.b64encode(png_buf.getvalue()).decode("ascii")

    svg_buf = io.StringIO()
    fig.savefig(svg_buf, format="svg", bbox_inches="tight", facecolor="white")
    svg_text = svg_buf.getvalue()

    plt.close(fig)
    return {"png_base64": png_b64, "svg_text": svg_text}


# =============================================================================
# 1. Statistical Analysis Implementations
# =============================================================================
def run_descriptive_stats(df: pd.DataFrame, value_col: str, group_col: str | None = None):
    vals = to_numeric_series(df[value_col])
    work = df.copy()
    work["_val"] = vals

    def summarize(sub: pd.Series, name: str):
        total_n = int(len(sub))
        s = sub.dropna()
        n = int(len(s))
        missing = total_n - n
        if n == 0:
            return {"group": name, "n": 0, "missing": missing}
        arr = s.to_numpy(dtype=float)
        mean = float(np.mean(arr))
        sd = float(np.std(arr, ddof=1)) if n > 1 else None
        se = float(sd / math.sqrt(n)) if (sd is not None and n > 0) else None
        q1, med, q3 = [float(x) for x in np.percentile(arr, [25, 50, 75])]
        iqr = q3 - q1
        ci_low, ci_high = (None, None)
        if n > 1 and se is not None and se > 0:
            t_crit = float(stats.t.ppf(0.975, df=n - 1))
            ci_low = mean - t_crit * se
            ci_high = mean + t_crit * se
        skew = float(stats.skew(arr, bias=False)) if n > 2 else None
        kurt = float(stats.kurtosis(arr, bias=False)) if n > 3 else None
        sw_stat, sw_p = (None, None)
        if 3 <= n <= 5000 and sd and sd > 0:
            sw = stats.shapiro(arr)
            sw_stat, sw_p = float(sw.statistic), float(sw.pvalue)

        return {
            "group": name,
            "n": n,
            "missing": missing,
            "mean": mean,
            "sd": sd,
            "se": se,
            "ci95_low": ci_low,
            "ci95_high": ci_high,
            "median": med,
            "q1": q1,
            "q3": q3,
            "iqr": iqr,
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
            "skewness": skew,
            "kurtosis": kurt,
            "shapiro_w": sw_stat,
            "shapiro_p": sw_p,
        }

    rows = [summarize(work["_val"], "整體 (All)")]
    if group_col and group_col in work.columns:
        grp_series = work[group_col].fillna("未分類 (NA)").astype(str)
        for gname in sorted(grp_series.unique()):
            rows.append(summarize(work.loc[grp_series == gname, "_val"], gname))

    return {"value_col": value_col, "group_col": group_col, "rows": clean_val(rows)}


def run_statistical_test(payload: dict):
    df = pd.DataFrame(payload.get("rows", []))
    if df.empty:
        raise ValueError("資料集為空，無法進行統計檢定。")

    test_type = payload.get("test_type", "welch_t")
    val_col = payload.get("value_col")
    val2_col = payload.get("value2_col")
    group_col = payload.get("group_col")
    selected_groups = payload.get("selected_groups") or []

    if test_type == "one_sample":
        if not val_col:
            raise ValueError("請選擇數值變數進行單一樣本 t 檢定。")
        try:
            popmean = float(payload.get("popmean", 0))
        except (TypeError, ValueError) as exc:
            raise ValueError("比較基準值必須是有效數字。") from exc
        if not math.isfinite(popmean):
            raise ValueError("比較基準值必須是有限數字。")
        values = to_numeric_series(df[val_col]).dropna().to_numpy(dtype=float)
        if len(values) < 2:
            raise ValueError(f"有效樣本數僅 {len(values)} 筆，至少需要 2 筆。")
        sd = float(np.std(values, ddof=1))
        if sd == 0:
            raise ValueError("樣本變異數為 0，無法計算單一樣本 t 統計量。")
        result = stats.ttest_1samp(values, popmean, alternative="two-sided")
        dfree = len(values) - 1
        mean_diff = float(np.mean(values) - popmean)
        se = sd / math.sqrt(len(values))
        margin = float(stats.t.ppf(0.975, dfree) * se)
        return clean_val({
            "test_type": "one_sample",
            "value_col": val_col,
            "n": len(values),
            "popmean": popmean,
            "mean": float(np.mean(values)),
            "sd": sd,
            "t": float(result.statistic),
            "df": dfree,
            "p": float(result.pvalue),
            "mean_diff": mean_diff,
            "ci95_low": mean_diff - margin,
            "ci95_high": mean_diff + margin,
            "cohens_d": mean_diff / sd,
        })

    if test_type == "paired_t":
        if not val_col or not val2_col:
            raise ValueError("請選擇兩個數值欄位進行配對檢定。")
        if val_col == val2_col:
            raise ValueError("配對檢定必須使用兩個不同的數值欄位。")
        work = pd.DataFrame({
            "first": to_numeric_series(df[val_col]),
            "second": to_numeric_series(df[val2_col]),
        }).dropna()
        n = len(work)
        if n < 2:
            raise ValueError(f"完整配對樣本僅 {n} 對，至少需要 2 對。")
        differences = (work["first"] - work["second"]).to_numpy(dtype=float)
        sd_diff = float(np.std(differences, ddof=1))
        if sd_diff == 0:
            raise ValueError("配對差值沒有變異，無法計算配對 t 統計量。")
        t_result = stats.ttest_rel(work["first"], work["second"], alternative="two-sided")
        dfree = n - 1
        mean_diff = float(np.mean(differences))
        se = sd_diff / math.sqrt(n)
        margin = float(stats.t.ppf(0.975, dfree) * se)
        nonzero_differences = differences[differences != 0]
        if len(nonzero_differences) == 0:
            raise ValueError("所有配對差值皆為 0，無法計算 Wilcoxon 檢定。")
        wilcoxon = stats.wilcoxon(differences, alternative="two-sided")
        shapiro = stats.shapiro(differences) if 3 <= n <= 5000 else None
        return clean_val({
            "test_type": "paired_t",
            "var1": val_col,
            "var2": val2_col,
            "n": n,
            "mean_diff": mean_diff,
            "median_diff": float(np.median(differences)),
            "paired_t": {
                "t": float(t_result.statistic),
                "df": dfree,
                "p": float(t_result.pvalue),
                "ci95_low": mean_diff - margin,
                "ci95_high": mean_diff + margin,
                "cohens_dz": mean_diff / sd_diff,
            },
            "wilcoxon": {
                "statistic": float(wilcoxon.statistic),
                "p": float(wilcoxon.pvalue),
            },
            "shapiro_p": float(shapiro.pvalue) if shapiro is not None else None,
        })

    if test_type == "normality":
        if not val_col:
            raise ValueError("請選擇數值變數進行常態性檢定。")
        values = to_numeric_series(df[val_col]).dropna().to_numpy(dtype=float)
        n = len(values)
        has_variance = n > 1 and float(np.var(values, ddof=1)) > 0
        shapiro = stats.shapiro(values) if has_variance and 3 <= n <= 5000 else None
        normaltest = stats.normaltest(values) if has_variance and n >= 8 else None
        return clean_val({
            "test_type": "normality",
            "value_col": val_col,
            "n": n,
            "shapiro": {
                "statistic": float(shapiro.statistic),
                "p": float(shapiro.pvalue),
            } if shapiro is not None else None,
            "normaltest": {
                "statistic": float(normaltest.statistic),
                "p": float(normaltest.pvalue),
            } if normaltest is not None else None,
        })

    # -------------------------------------------------------------------------
    # A. Two-group comparison: Welch's t-test (+ Student t + Mann-Whitney U)
    # -------------------------------------------------------------------------
    if test_type in ("welch_t", "mann_whitney"):
        if not val_col or not group_col:
            raise ValueError("請選擇數值變數與分組變數。")
        work = pd.DataFrame({
            "val": to_numeric_series(df[val_col]),
            "grp": df[group_col].fillna("未分類 (NA)").astype(str),
        }).dropna(subset=["val"])

        counts = work["grp"].value_counts()
        if len(selected_groups) == 2:
            g1, g2 = selected_groups[0], selected_groups[1]
        else:
            top2 = list(counts.index[:2])
            if len(top2) < 2:
                raise ValueError(f"分組變數「{group_col}」有效組別少於 2 組。")
            g1, g2 = top2[0], top2[1]

        x1 = work.loc[work["grp"] == g1, "val"].to_numpy(dtype=float)
        x2 = work.loc[work["grp"] == g2, "val"].to_numpy(dtype=float)
        if len(x1) < 2 or len(x2) < 2:
            raise ValueError(f"組別樣本數不足（{g1}: n={len(x1)}, {g2}: n={len(x2)}），至少需各 2 筆。")

        # Welch's t-test (exact Welch-Satterthwaite df)
        welch_res = stats.ttest_ind(x1, x2, equal_var=False, alternative="two-sided")
        n1, n2 = len(x1), len(x2)
        m1, m2 = float(np.mean(x1)), float(np.mean(x2))
        v1, v2 = float(np.var(x1, ddof=1)), float(np.var(x2, ddof=1))
        se_diff = math.sqrt(v1 / n1 + v2 / n2)
        df_welch = ((v1 / n1 + v2 / n2) ** 2) / (
            ((v1 / n1) ** 2) / (n1 - 1) + ((v2 / n2) ** 2) / (n2 - 1)
        ) if se_diff > 0 else float(n1 + n2 - 2)
        diff = m1 - m2
        t_crit = float(stats.t.ppf(0.975, df=df_welch))
        ci_low, ci_high = diff - t_crit * se_diff, diff + t_crit * se_diff
        pooled_sd = math.sqrt(((n1 - 1) * v1 + (n2 - 1) * v2) / (n1 + n2 - 2))
        cohens_d = diff / pooled_sd if pooled_sd > 0 else None

        # Student's t-test
        stud_res = stats.ttest_ind(x1, x2, equal_var=True, alternative="two-sided")

        # Levene's test for equality of variances
        lev_stat, lev_p = stats.levene(x1, x2)

        # Mann-Whitney U (Non-parametric)
        mw_res = stats.mannwhitneyu(x1, x2, alternative="two-sided")
        # Rank-biserial correlation r = 1 - 2U/(n1*n2)
        r_rb = 1.0 - (2.0 * float(mw_res.statistic)) / (n1 * n2)

        # Normality checks
        sw1 = stats.shapiro(x1) if 3 <= n1 <= 5000 and v1 > 0 else None
        sw2 = stats.shapiro(x2) if 3 <= n2 <= 5000 and v2 > 0 else None

        return clean_val({
            "test_type": test_type,
            "groups": [
                {
                    "name": g1, "n": n1, "mean": m1, "sd": math.sqrt(v1),
                    "median": float(np.median(x1)),
                    "iqr": float(np.percentile(x1, 75) - np.percentile(x1, 25)),
                    "shapiro_w": float(sw1.statistic) if sw1 else None,
                    "shapiro_p": float(sw1.pvalue) if sw1 else None,
                },
                {
                    "name": g2, "n": n2, "mean": m2, "sd": math.sqrt(v2),
                    "median": float(np.median(x2)),
                    "iqr": float(np.percentile(x2, 75) - np.percentile(x2, 25)),
                    "shapiro_w": float(sw2.statistic) if sw2 else None,
                    "shapiro_p": float(sw2.pvalue) if sw2 else None,
                },
            ],
            "welch_t": {
                "t": float(welch_res.statistic),
                "df": float(df_welch),
                "p": float(welch_res.pvalue),
                "mean_diff": diff,
                "se_diff": se_diff,
                "ci95_low": ci_low,
                "ci95_high": ci_high,
                "cohens_d": cohens_d,
            },
            "student_t": {
                "t": float(stud_res.statistic),
                "df": float(n1 + n2 - 2),
                "p": float(stud_res.pvalue),
            },
            "mann_whitney": {
                "u": float(mw_res.statistic),
                "p": float(mw_res.pvalue),
                "rank_biserial_r": r_rb,
            },
            "levene": {"f": float(lev_stat), "p": float(lev_p)},
            "available_groups": [str(k) for k in counts.index],
        })

    # -------------------------------------------------------------------------
    # B. Multi-group comparison: One-way ANOVA + Welch ANOVA + Kruskal-Wallis
    # -------------------------------------------------------------------------
    if test_type in ("anova", "kruskal"):
        if not val_col or not group_col:
            raise ValueError("請選擇數值變數與分組變數。")
        work = pd.DataFrame({
            "val": to_numeric_series(df[val_col]),
            "grp": df[group_col].fillna("未分類 (NA)").astype(str),
        }).dropna(subset=["val"])

        if selected_groups:
            work = work[work["grp"].isin(selected_groups)]

        grp_names = sorted(work["grp"].unique())
        arrays = [work.loc[work["grp"] == g, "val"].to_numpy(dtype=float) for g in grp_names]
        valid_pairs = [(g, a) for g, a in zip(grp_names, arrays) if len(a) >= 1]
        if len(valid_pairs) < 2:
            raise ValueError("有效組別數量少於 2 組，無法執行 ANOVA / Kruskal-Wallis。")

        all_vals = work["val"].to_numpy(dtype=float)
        grand_mean = float(np.mean(all_vals))
        n_total = len(all_vals)
        k = len(valid_pairs)

        # Standard One-way ANOVA
        f_stat, anova_p = stats.f_oneway(*[a for _, a in valid_pairs])
        ss_between = sum(len(a) * ((float(np.mean(a)) - grand_mean) ** 2) for _, a in valid_pairs)
        ss_total = float(np.sum((all_vals - grand_mean) ** 2))
        ss_within = ss_total - ss_between
        df_between = k - 1
        df_within = n_total - k
        eta_sq = ss_between / ss_total if ss_total > 0 else None

        # Welch ANOVA (requires groups with n >= 2 and non-zero variance)
        welch_pairs = [(g, a) for g, a in valid_pairs if len(a) >= 2 and float(np.var(a, ddof=1)) > 0]
        excluded_small = [g for g, a in valid_pairs if len(a) < 2]
        welch_anova = None
        if len(welch_pairs) >= 2:
            w_vals = np.concatenate([a for _, a in welch_pairs])
            w_grps = np.concatenate([[g] * len(a) for g, a in welch_pairs])
            w_res = anova_oneway(w_vals, w_grps, use_var="unequal")
            welch_anova = {
                "f": float(w_res.statistic),
                "df_num": float(w_res.df_num),
                "df_denom": float(w_res.df_denom),
                "p": float(w_res.pvalue),
                "excluded_n1_groups": excluded_small,
            }

        # Kruskal-Wallis H test (Non-parametric)
        kw_h, kw_p = stats.kruskal(*[a for _, a in valid_pairs])
        eps_sq = (float(kw_h) - k + 1) / (n_total - k) if n_total > k else None

        # Levene's test (groups with n >= 2)
        lev_arrays = [a for _, a in valid_pairs if len(a) >= 2]
        lev_f, lev_p = stats.levene(*lev_arrays) if len(lev_arrays) >= 2 else (None, None)

        # Post-hoc: Tukey HSD + Pairwise Mann-Whitney (Bonferroni)
        tukey_rows = []
        if k >= 2 and n_total > k:
            tukey = pairwise_tukeyhsd(work["val"].to_numpy(dtype=float), work["grp"].to_numpy())
            tdata = tukey.summary().data
            for row in tdata[1:]:
                tukey_rows.append({
                    "group1": str(row[0]),
                    "group2": str(row[1]),
                    "meandiff": float(row[2]),
                    "p_adj": float(row[3]),
                    "lower": float(row[4]),
                    "upper": float(row[5]),
                    "reject": bool(row[6]),
                })

        # Pairwise Mann-Whitney (for non-parametric post-hoc, limit if too many pairs)
        mw_posthoc = []
        n_pairs = k * (k - 1) // 2
        if 2 <= k <= 10:
            for i in range(k):
                for j in range(i + 1, k):
                    g1, a1 = valid_pairs[i]
                    g2, a2 = valid_pairs[j]
                    u_res = stats.mannwhitneyu(a1, a2, alternative="two-sided")
                    p_raw = float(u_res.pvalue)
                    p_bonf = min(1.0, p_raw * n_pairs)
                    mw_posthoc.append({
                        "group1": g1,
                        "group2": g2,
                        "u": float(u_res.statistic),
                        "p_raw": p_raw,
                        "p_bonf": p_bonf,
                    })

        group_summaries = []
        for g, a in valid_pairs:
            group_summaries.append({
                "name": g,
                "n": len(a),
                "mean": float(np.mean(a)),
                "sd": float(np.std(a, ddof=1)) if len(a) > 1 else None,
                "median": float(np.median(a)),
                "iqr": float(np.percentile(a, 75) - np.percentile(a, 25)),
            })

        return clean_val({
            "test_type": test_type,
            "groups": group_summaries,
            "anova": {
                "f": float(f_stat),
                "df_between": df_between,
                "df_within": df_within,
                "p": float(anova_p),
                "ss_between": ss_between,
                "ss_within": ss_within,
                "eta_squared": eta_sq,
            },
            "welch_anova": welch_anova,
            "kruskal": {
                "h": float(kw_h),
                "df": df_between,
                "p": float(kw_p),
                "epsilon_squared": eps_sq,
            },
            "levene": {"f": float(lev_f) if lev_f is not None else None, "p": float(lev_p) if lev_p is not None else None},
            "tukey_hsd": tukey_rows,
            "mw_posthoc": mw_posthoc,
        })

    # -------------------------------------------------------------------------
    # C. Chi-square test of independence
    # -------------------------------------------------------------------------
    if test_type == "chi2":
        cat1 = payload.get("group_col")
        cat2 = payload.get("value2_col") or payload.get("group2_col")
        if not cat1 or not cat2:
            raise ValueError("請選擇兩個類別變數進行卡方檢定。")
        work = pd.DataFrame({
            "c1": df[cat1].fillna("未分類 (NA)").astype(str),
            "c2": df[cat2].fillna("未分類 (NA)").astype(str),
        })
        ct = pd.crosstab(work["c1"], work["c2"])
        if ct.shape[0] < 2 or ct.shape[1] < 2:
            raise ValueError("兩個類別變數至少各自需要 2 個以上的有效類別。")

        chi2_stat, p_val, dof, expected = stats.chi2_contingency(ct, correction=False)
        n_obs = int(ct.to_numpy().sum())
        min_dim = min(ct.shape[0] - 1, ct.shape[1] - 1)
        cramers_v = math.sqrt(chi2_stat / (n_obs * min_dim)) if (n_obs * min_dim) > 0 else None
        min_expected = float(expected.min())
        low_expected_cells = int((expected < 5).sum())
        total_cells = int(expected.size)

        fisher = None
        yates = None
        if ct.shape == (2, 2):
            odds_r, f_p = stats.fisher_exact(ct.to_numpy())
            fisher = {"odds_ratio": float(odds_r), "p": float(f_p)}
            y_stat, y_p, _, _ = stats.chi2_contingency(ct, correction=True)
            yates = {"chi2": float(y_stat), "p": float(y_p)}

        return clean_val({
            "test_type": "chi2",
            "var1": cat1,
            "var2": cat2,
            "n": n_obs,
            "chi2": float(chi2_stat),
            "df": int(dof),
            "p": float(p_val),
            "cramers_v": cramers_v,
            "min_expected": min_expected,
            "low_expected_cells": low_expected_cells,
            "total_cells": total_cells,
            "fisher_exact": fisher,
            "yates_corrected": yates,
            "row_labels": [str(x) for x in ct.index],
            "col_labels": [str(x) for x in ct.columns],
            "observed": ct.to_numpy().tolist(),
            "expected": np.round(expected, 2).tolist(),
        })

    # -------------------------------------------------------------------------
    # D. Correlation: Pearson r (+ Spearman rho)
    # -------------------------------------------------------------------------
    if test_type in ("pearson", "spearman"):
        if not val_col or not val2_col:
            raise ValueError("請選擇兩個數值變數進行相關分析。")
        work = pd.DataFrame({
            "x": to_numeric_series(df[val_col]),
            "y": to_numeric_series(df[val2_col]),
        }).dropna()
        n = len(work)
        if n < 3:
            raise ValueError(f"成對有效樣本僅 {n} 筆，至少需 3 筆以上。")
        x = work["x"].to_numpy(dtype=float)
        y = work["y"].to_numpy(dtype=float)
        if np.std(x) == 0 or np.std(y) == 0:
            raise ValueError("其中一個變數數值皆相同（變異數為 0），無法計算相關係數。")

        r_res = stats.pearsonr(x, y)
        r = float(r_res.statistic)
        p_pearson = float(r_res.pvalue)
        df_corr = n - 2
        t_corr = r * math.sqrt(df_corr / (1 - r * r)) if abs(r) < 1.0 else None
        # Fisher z 95% CI
        ci_low, ci_high = (None, None)
        if n > 3 and abs(r) < 1.0:
            z = 0.5 * math.log((1 + r) / (1 - r))
            se_z = 1.0 / math.sqrt(n - 3)
            ci_low = math.tanh(z - 1.95996398454 * se_z)
            ci_high = math.tanh(z + 1.95996398454 * se_z)

        sp_res = stats.spearmanr(x, y)

        return clean_val({
            "test_type": test_type,
            "var1": val_col,
            "var2": val2_col,
            "n": n,
            "pearson": {
                "r": r,
                "r_squared": r * r,
                "t": t_corr,
                "df": df_corr,
                "p": p_pearson,
                "ci95_low": ci_low,
                "ci95_high": ci_high,
            },
            "spearman": {
                "rho": float(sp_res.statistic),
                "p": float(sp_res.pvalue),
            },
        })

    raise ValueError(f"不支援的檢定類型：{test_type}")


def run_roc_analysis(payload: dict):
    df = pd.DataFrame(payload.get("rows", []))
    if df.empty:
        raise ValueError("資料集為空，無法進行 ROC 分析。")

    score_col = payload.get("score_col")
    outcome_col = payload.get("outcome_col")
    positive_value = payload.get("positive_value")
    if not score_col or not outcome_col:
        raise ValueError("請選擇預測分數變數與結果（Outcome）變數。")

    scores = to_numeric_series(df[score_col])
    outcome_raw = df[outcome_col]
    work = pd.DataFrame({"score": scores, "outcome": outcome_raw}).dropna(subset=["score", "outcome"])
    if len(work) < 3:
        raise ValueError(f"成對有效樣本僅 {len(work)} 筆，至少需 3 筆以上。")

    unique_outcomes = list(work["outcome"].dropna().astype(str).unique())
    if len(unique_outcomes) < 2:
        raise ValueError("結果變數必須至少包含兩個類別（陰性／陽性）。")

    if positive_value not in (None, ""):
        pos_text = str(positive_value).strip()
    else:
        numeric_outcome = pd.to_numeric(work["outcome"], errors="coerce")
        if numeric_outcome.notna().sum() == len(work) and set(numeric_outcome.unique()).issubset({0, 1, 0.0, 1.0}):
            pos_text = "1"
        else:
            pos_text = unique_outcomes[-1]

    y = work["outcome"].map(lambda v: 1 if str(v).strip().lower() == pos_text.lower() else 0).to_numpy(dtype=int)
    x = work["score"].to_numpy(dtype=float)
    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)
    if n_pos < 1 or n_neg < 1:
        raise ValueError(f"陽性或陰性樣本不足：陽性 {n_pos} 筆，陰性 {n_neg} 筆。")

    order = np.argsort(-x, kind="stable")
    sx = x[order]
    sy = y[order]
    thresholds = np.unique(sx)[::-1]

    fpr = [0.0]
    tpr = [0.0]
    threshold_list = [float("inf")]
    sensitivity = []
    specificity = []
    accuracy = []
    ppv = []
    npv = []
    y_index = 0

    for threshold in thresholds:
        while y_index < len(sx) and sx[y_index] >= threshold:
            y_index += 1
        tp = int(sy[:y_index].sum())
        fp = int(y_index - tp)
        tn = n_neg - fp
        fn = n_pos - tp
        sens = tp / n_pos
        spec = tn / n_neg
        acc = (tp + tn) / len(y)
        sens_t = sens
        spec_t = spec
        tpr.append(float(sens_t))
        fpr.append(float(fp / n_neg))
        threshold_list.append(float(threshold))
        sensitivity.append(float(sens_t))
        specificity.append(float(spec_t))
        accuracy.append(float(acc))
        ppv.append(float(tp / (tp + fp)) if (tp + fp) else 0.0)
        npv.append(float(tn / (tn + fn)) if (tn + fn) else 0.0)

    auc = float(np.trapezoid(np.array(tpr), np.array(fpr)) if hasattr(np, "trapezoid") else sum((np.array(fpr)[1:] - np.array(fpr[:-1])) * (np.array(tpr)[1:] + np.array(tpr[:-1])) / 2.0))

    j_scores = [s + sp - 1.0 for s, sp in zip(sensitivity, specificity)]
    best_idx = int(np.argmax(j_scores)) if j_scores else 0
    best_threshold = threshold_list[best_idx + 1] if len(threshold_list) > best_idx + 1 else float(thresholds[0])

    q1 = auc / (2.0 - auc) if auc < 2.0 else auc
    q2 = 2.0 * auc * auc / (1.0 + auc) if auc > -1.0 else auc
    se_auc = math.sqrt(
        (auc * (1.0 - auc) + (n_pos - 1) * (q1 - auc * auc) + (n_neg - 1) * (q2 - auc * auc))
        / (n_pos * n_neg)
    ) if n_pos * n_neg > 0 else 0.0
    ci_low = max(0.0, auc - 1.96 * se_auc)
    ci_high = min(1.0, auc + 1.96 * se_auc)

    font_family = payload.get("font_family", "Arial")
    font_size = float(payload.get("font_size", 11) or 11)
    dpi = int(payload.get("dpi", 300) or 300)

    with PLOT_LOCK:
        apply_matplotlib_style(font_family, font_size)
        fig, ax = plt.subplots(figsize=(7.2, 6.2))
        ax.plot(fpr, tpr, color="#4f46e5", linewidth=2.4, label=f"ROC (AUC = {auc:.3f})")
        ax.plot([0, 1], [0, 1], linestyle="--", color="#94a3b8", linewidth=1.2, label="Chance")
        if j_scores:
            ax.scatter(fpr[best_idx + 1], tpr[best_idx + 1], s=55, color="#dc2626", zorder=5,
                       label=f"Youden index (threshold={best_threshold:.3g})")
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.set_xlabel("False Positive Rate (1 - Specificity)", labelpad=8)
        ax.set_ylabel("True Positive Rate (Sensitivity)", labelpad=8)
        ax.set_title(f"ROC Curve — {outcome_col} (positive: {pos_text})", pad=12, fontweight="bold")
        ax.legend(frameon=False, loc="lower right")
        ax.grid(True, linestyle="--", alpha=0.35)
        sns.despine(ax=ax)
        fig.tight_layout()
        outs = fig_to_outputs(fig, dpi=dpi)

    best = {
        "threshold": float(best_threshold),
        "sensitivity": float(sensitivity[best_idx]) if sensitivity else 0.0,
        "specificity": float(specificity[best_idx]) if specificity else 0.0,
        "accuracy": float(accuracy[best_idx]) if accuracy else 0.0,
        "ppv": float(ppv[best_idx]) if ppv else 0.0,
        "npv": float(npv[best_idx]) if npv else 0.0,
        "youden_j": float(j_scores[best_idx]) if j_scores else 0.0,
    }

    return clean_val({
        **outs,
        "score_col": score_col,
        "outcome_col": outcome_col,
        "positive_value": pos_text,
        "n_total": int(len(work)),
        "n_positive": n_pos,
        "n_negative": n_neg,
        "auc": auc,
        "auc_ci95_low": ci_low,
        "auc_ci95_high": ci_high,
        "best": best,
        "roc_points": [{"fpr": fpr[i], "tpr": tpr[i], "threshold": threshold_list[i]}
                        for i in range(len(fpr))],
    })


# =============================================================================
# 2. Publication-grade Seaborn Plotting
# =============================================================================
def run_seaborn_plot(payload: dict):
    df = pd.DataFrame(payload.get("rows", []))
    if df.empty:
        raise ValueError("資料集為空，無法繪圖。")

    plot_type = payload.get("plot_type", "boxplot")
    x_col = payload.get("x_col")
    y_col = payload.get("y_col")
    hue_col = payload.get("hue_col") or None
    palette_name = payload.get("palette", "Nature (NPG)")
    font_family = payload.get("font_family", "Arial")
    font_size = float(payload.get("font_size", 11) or 11)
    width = float(payload.get("width", 7.5) or 7.5)
    height = float(payload.get("height", 5.2) or 5.2)
    dpi = int(payload.get("dpi", 300) or 300)

    with PLOT_LOCK:
        apply_matplotlib_style(font_family, font_size)
        fig, ax = plt.subplots(figsize=(max(3.5, min(width, 16)), max(3.0, min(height, 12))))

        stat_note = ""
        if plot_type == "boxplot":
            if not x_col or not y_col:
                raise ValueError("盒鬚圖需要 X 軸（類別）與 Y 軸（數值）欄位。")
            work = pd.DataFrame({
                x_col: df[x_col].fillna("NA").astype(str),
                y_col: to_numeric_series(df[y_col]),
            })
            if hue_col and hue_col in df.columns and hue_col not in (x_col, y_col):
                work[hue_col] = df[hue_col].fillna("NA").astype(str)
            work = work.dropna(subset=[y_col])

            order = work.groupby(x_col)[y_col].median().sort_values(ascending=False).index.tolist()
            n_cats = len(order) if not hue_col else work[hue_col].nunique()
            pal = get_palette(palette_name, n_cats)

            sns.boxplot(
                data=work, x=x_col, y=y_col, hue=hue_col if (hue_col and hue_col in work.columns) else x_col,
                order=order, palette=pal, width=0.58, linewidth=1.3,
                fliersize=0 if payload.get("show_points", True) else 4,
                legend=bool(hue_col and hue_col in work.columns),
                ax=ax,
            )
            if payload.get("show_points", True):
                sns.stripplot(
                    data=work, x=x_col, y=y_col, hue=hue_col if (hue_col and hue_col in work.columns) else None,
                    order=order, dodge=bool(hue_col and hue_col in work.columns),
                    color="#1e293b" if not (hue_col and hue_col in work.columns) else None,
                    alpha=0.45, size=3.5, jitter=0.22, legend=False, ax=ax,
                )

            if payload.get("show_pvalue", True) and len(order) >= 2:
                groups = [work.loc[work[x_col] == g, y_col].to_numpy() for g in order]
                if len(groups) == 2 and len(groups[0]) >= 2 and len(groups[1]) >= 2:
                    t_res = stats.ttest_ind(groups[0], groups[1], equal_var=False)
                    mw_res = stats.mannwhitneyu(groups[0], groups[1])
                    stat_note = f"Welch t p = {t_res.pvalue:.4g} | Mann-Whitney p = {mw_res.pvalue:.4g}"
                elif len(groups) > 2:
                    f_res = stats.f_oneway(*groups)
                    kw_res = stats.kruskal(*groups)
                    stat_note = f"ANOVA p = {f_res.pvalue:.4g} | Kruskal-Wallis p = {kw_res.pvalue:.4g}"

        elif plot_type == "scatterplot":
            if not x_col or not y_col:
                raise ValueError("散佈圖需要 X 軸（數值）與 Y 軸（數值）欄位。")
            work = pd.DataFrame({
                x_col: to_numeric_series(df[x_col]),
                y_col: to_numeric_series(df[y_col]),
            })
            if hue_col and hue_col in df.columns:
                work[hue_col] = df[hue_col].fillna("NA").astype(str)
            work = work.dropna(subset=[x_col, y_col])

            if hue_col and hue_col in work.columns:
                pal = get_palette(palette_name, work[hue_col].nunique())
                sns.scatterplot(data=work, x=x_col, y=y_col, hue=hue_col, palette=pal, s=52, alpha=0.82, edgecolor="white", linewidth=0.5, ax=ax)
                ax.legend(title=hue_col, frameon=False)
            else:
                pal = get_palette(palette_name, 3)
                sns.scatterplot(data=work, x=x_col, y=y_col, color=pal[0], s=52, alpha=0.82, edgecolor="white", linewidth=0.5, ax=ax)

            if payload.get("show_regline", True) and len(work) >= 3:
                sns.regplot(data=work, x=x_col, y=y_col, scatter=False, color="#0f172a", line_kws={"linewidth": 1.8, "linestyle": "--"}, ax=ax)

            if payload.get("show_pvalue", True) and len(work) >= 3:
                xv = work[x_col].to_numpy()
                yv = work[y_col].to_numpy()
                if np.std(xv) > 0 and np.std(yv) > 0:
                    pr = stats.pearsonr(xv, yv)
                    sr = stats.spearmanr(xv, yv)
                    stat_note = f"Pearson r = {pr.statistic:.3f} (p = {pr.pvalue:.4g}) | Spearman ρ = {sr.statistic:.3f} (p = {sr.pvalue:.4g})"

        elif plot_type == "barplot":
            if not x_col or not y_col:
                raise ValueError("長條圖需要 X 軸（類別）與 Y 軸（數值）欄位。")
            work = pd.DataFrame({
                x_col: df[x_col].fillna("NA").astype(str),
                y_col: to_numeric_series(df[y_col]),
            })
            if hue_col and hue_col in df.columns and hue_col not in (x_col, y_col):
                work[hue_col] = df[hue_col].fillna("NA").astype(str)
            work = work.dropna(subset=[y_col])

            order = work.groupby(x_col)[y_col].mean().sort_values(ascending=False).index.tolist()
            err_mode = payload.get("errorbar", "ci95")
            eb = ("ci", 95) if err_mode == "ci95" else (err_mode if err_mode in ("sd", "se") else None)
            n_cats = len(order) if not hue_col else work[hue_col].nunique()
            pal = get_palette(palette_name, n_cats)

            sns.barplot(
                data=work, x=x_col, y=y_col, hue=hue_col if (hue_col and hue_col in work.columns) else x_col,
                order=order, palette=pal, errorbar=eb, capsize=0.14, err_kws={"linewidth": 1.3},
                legend=bool(hue_col and hue_col in work.columns),
                ax=ax,
            )

            if payload.get("show_pvalue", True) and len(order) >= 2:
                groups = [work.loc[work[x_col] == g, y_col].to_numpy() for g in order]
                if len(groups) == 2 and len(groups[0]) >= 2 and len(groups[1]) >= 2:
                    t_res = stats.ttest_ind(groups[0], groups[1], equal_var=False)
                    stat_note = f"Welch t-test p = {t_res.pvalue:.4g}"
                elif len(groups) > 2:
                    f_res = stats.f_oneway(*groups)
                    stat_note = f"One-way ANOVA p = {f_res.pvalue:.4g}"
        else:
            raise ValueError(f"不支援的 Seaborn 圖表類型：{plot_type}")

        title = payload.get("title") or f"{y_col} by {x_col}"
        x_label = payload.get("x_label") or x_col
        y_label = payload.get("y_label") or y_col

        ax.set_title(title, pad=14, fontweight="bold")
        ax.set_xlabel(x_label, labelpad=8)
        ax.set_ylabel(y_label, labelpad=8)

        if stat_note:
            ax.text(
                0.5, 1.01, stat_note,
                transform=ax.transAxes, ha="center", va="bottom",
                fontsize=font_size * 0.82, color="#334155",
            )

        apply_axis_controls(ax, payload)
        fig.tight_layout()
        outs = fig_to_outputs(fig, dpi=dpi)
        return {**outs, "stat_note": stat_note}


# =============================================================================
# 3. Survival Analysis: Kaplan-Meier & Cox PH Regression
# =============================================================================
def run_km_analysis(payload: dict):
    df = pd.DataFrame(payload.get("rows", []))
    if df.empty:
        raise ValueError("資料集為空。")

    dur_col = payload.get("duration_col")
    evt_col = payload.get("event_col")
    grp_col = payload.get("group_col") or None
    if not dur_col or not evt_col:
        raise ValueError("請指定存活時間欄位與事件狀態欄位。")

    dur = to_numeric_series(df[dur_col])
    evt, evt_fmt = parse_event_series(df[evt_col])

    work = pd.DataFrame({"T": dur, "E": evt})
    if grp_col and grp_col in df.columns:
        work["G"] = df[grp_col].fillna("未分類 (NA)").astype(str)
    else:
        work["G"] = "All Patients"

    work = work.dropna(subset=["T", "E"])
    work = work[work["T"] >= 0]
    if work.empty:
        raise ValueError("沒有有效的存活時間與事件資料。")

    font_family = payload.get("font_family", "Arial")
    font_size = float(payload.get("font_size", 11) or 11)
    palette_name = payload.get("palette", "Nature (NPG)")
    dpi = int(payload.get("dpi", 300) or 300)
    show_ci = bool(payload.get("show_ci", True))
    show_censors = bool(payload.get("show_censors", True))
    show_risk_table = bool(payload.get("show_risk_table", True))

    groups = sorted(work["G"].unique())
    pal = get_palette(palette_name, len(groups))

    group_stats = []
    kmfs = []

    with PLOT_LOCK:
        apply_matplotlib_style(font_family, font_size)
        width = float(payload.get("width", 8.2) or 8.2)
        fig, ax = plt.subplots(figsize=(max(4.0, min(width, 14.0)), 5.8))

        for idx, g in enumerate(groups):
            sub = work[work["G"] == g]
            kmf = KaplanMeierFitter()
            kmf.fit(sub["T"], event_observed=sub["E"], label=f"{g} (n={len(sub)})")
            kmfs.append(kmf)

            kmf.plot_survival_function(
                ax=ax,
                ci_show=show_ci,
                show_censors=show_censors,
                censor_styles={"marker": "+", "ms": 6, "mew": 1.2},
                color=pal[idx],
                linewidth=2.2,
            )

            med = kmf.median_survival_time_
            med_ci = median_survival_times(kmf.confidence_interval_)
            ci_l = float(med_ci.iloc[0, 0]) if not med_ci.empty else None
            ci_u = float(med_ci.iloc[0, 1]) if not med_ci.empty else None

            # Survival rates at 12, 36, 60 time units
            def surv_at(t):
                if t > float(sub["T"].max()):
                    return None
                return float(kmf.predict(t))

            group_stats.append({
                "group": g,
                "n": int(len(sub)),
                "events": int(sub["E"].sum()),
                "censored": int(len(sub) - sub["E"].sum()),
                "median_survival": None if (med is None or math.isinf(med)) else float(med),
                "median_ci_low": None if (ci_l is None or math.isinf(ci_l)) else ci_l,
                "median_ci_high": None if (ci_u is None or math.isinf(ci_u)) else ci_u,
                "surv_12": surv_at(12),
                "surv_36": surv_at(36),
                "surv_60": surv_at(60),
            })

        logrank_res = None
        pairwise_rows = []
        if len(groups) == 2:
            s1 = work[work["G"] == groups[0]]
            s2 = work[work["G"] == groups[1]]
            lr = logrank_test(s1["T"], s2["T"], event_observed_A=s1["E"], event_observed_B=s2["E"])
            logrank_res = {"chi2": float(lr.test_statistic), "df": 1, "p": float(lr.p_value)}
        elif len(groups) > 2:
            mlr = multivariate_logrank_test(work["T"], work["G"], work["E"])
            logrank_res = {"chi2": float(mlr.test_statistic), "df": int(mlr.degrees_of_freedom), "p": float(mlr.p_value)}
            if len(groups) <= 8:
                pw = pairwise_logrank_test(work["T"], work["G"], work["E"])
                pw_df = pw.summary
                for idx_tuple, r in pw_df.iterrows():
                    pairwise_rows.append({
                        "group1": str(idx_tuple[0]),
                        "group2": str(idx_tuple[1]),
                        "chi2": float(r["test_statistic"]),
                        "p": float(r["p"]),
                    })

        title = payload.get("title") or f"Kaplan-Meier Survival Curve ({grp_col or 'Overall'})"
        ax.set_title(title, pad=12, fontweight="bold")
        ax.set_xlabel(payload.get("x_label") or dur_col, labelpad=8)
        ax.set_ylabel(payload.get("y_label") or "Survival Probability", labelpad=8)
        ax.set_ylim(-0.02, 1.04)
        ax.legend(frameon=False, loc="best")

        if logrank_res:
            p_txt = f"Log-rank p = {logrank_res['p']:.4g}" if logrank_res["p"] >= 0.0001 else f"Log-rank p = {logrank_res['p']:.2e}"
            ax.text(
                0.03, 0.08, f"{p_txt}\nχ² = {logrank_res['chi2']:.3f}, df = {logrank_res['df']}",
                transform=ax.transAxes,
                fontsize=font_size * 0.88,
                bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#cbd5e1", alpha=0.9),
            )

        apply_axis_controls(ax, {**payload, "y_min": payload.get("y_min", -0.02), "y_max": payload.get("y_max", 1.04)})

        if show_risk_table and len(kmfs) <= 8:
            add_at_risk_counts(*kmfs, ax=ax, rows_to_show=["At risk"])

        fig.tight_layout()
        outs = fig_to_outputs(fig, dpi=dpi)

    return clean_val({
        **outs,
        "n_total": int(len(work)),
        "events_total": int(work["E"].sum()),
        "event_format": evt_fmt,
        "group_stats": group_stats,
        "logrank": logrank_res,
        "pairwise_logrank": pairwise_rows,
    })


def run_cox_analysis(payload: dict):
    df = pd.DataFrame(payload.get("rows", []))
    if df.empty:
        raise ValueError("資料集為空。")

    dur_col = payload.get("duration_col")
    evt_col = payload.get("event_col")
    covariates = payload.get("covariates") or []
    if not dur_col or not evt_col or not covariates:
        raise ValueError("請指定存活時間、事件狀態與至少一個協變數（Covariates）。")

    dur = to_numeric_series(df[dur_col])
    evt, _ = parse_event_series(df[evt_col])

    cov_df = pd.DataFrame({"_T": dur, "_E": evt})
    cat_cols = []
    for c in covariates:
        if c not in df.columns or c in (dur_col, evt_col):
            continue
        num_try = to_numeric_series(df[c])
        non_null_orig = df[c].dropna()
        if len(non_null_orig) > 0 and (num_try.notna().sum() / len(non_null_orig)) >= 0.8:
            cov_df[c] = num_try
        else:
            cov_df[c] = df[c].astype("object")
            cat_cols.append(c)

    cov_df = cov_df.dropna()
    cov_df = cov_df[cov_df["_T"] >= 0]
    if len(cov_df) < 10:
        raise ValueError(f"移除缺失值後僅剩 {len(cov_df)} 筆樣本，不足以進行穩健的 Cox 迴歸。")

    if cat_cols:
        cov_df = pd.get_dummies(cov_df, columns=cat_cols, drop_first=True, dtype=float)

    # Remove zero-variance columns
    keep_cols = ["_T", "_E"]
    for c in cov_df.columns:
        if c in ("_T", "_E"):
            continue
        if cov_df[c].nunique(dropna=True) > 1 and float(cov_df[c].std()) > 1e-10:
            keep_cols.append(c)
    cov_df = cov_df[keep_cols]

    if len(cov_df.columns) <= 2:
        raise ValueError("所有選定協變數皆為常數或單一類別，無法擬合 Cox 模型。")

    penalizer = float(payload.get("penalizer", 0.0) or 0.0)
    auto_penalized = False
    cph = CoxPHFitter(penalizer=penalizer)
    try:
        cph.fit(cov_df, duration_col="_T", event_col="_E")
        # Check for complete separation (infinite or extreme CI bounds)
        s_check = cph.summary
        has_inf = (
            not np.all(np.isfinite(s_check["exp(coef)"].to_numpy()))
            or not np.all(np.isfinite(s_check["exp(coef) upper 95%"].to_numpy()))
            or (s_check["exp(coef) upper 95%"].max() > 1e5)
        )
        if has_inf and penalizer == 0.0:
            penalizer = 0.05
            auto_penalized = True
            cph = CoxPHFitter(penalizer=penalizer)
            cph.fit(cov_df, duration_col="_T", event_col="_E")
    except Exception:
        penalizer = 0.05
        auto_penalized = True
        cph = CoxPHFitter(penalizer=penalizer)
        cph.fit(cov_df, duration_col="_T", event_col="_E")

    summary_df = cph.summary
    llr = cph.log_likelihood_ratio_test()

    coef_rows = []
    for cov_name, row in summary_df.iterrows():
        hr_v = float(row["exp(coef)"])
        lo_v = float(row["exp(coef) lower 95%"])
        hi_v = float(row["exp(coef) upper 95%"])
        coef_rows.append({
            "covariate": str(cov_name),
            "coef": float(row["coef"]),
            "hr": hr_v,
            "se": float(row["se(coef)"]),
            "ci95_low": lo_v,
            "ci95_high": hi_v,
            "z": float(row["z"]),
            "p": float(row["p"]),
        })

    # Forest Plot
    font_family = payload.get("font_family", "Arial")
    font_size = float(payload.get("font_size", 11) or 11)
    dpi = int(payload.get("dpi", 300) or 300)

    with PLOT_LOCK:
        apply_matplotlib_style(font_family, font_size)
        fig_h = max(3.6, 1.4 + 0.52 * len(coef_rows))
        width = float(payload.get("width", 8.4) or 8.4)
        fig, ax = plt.subplots(figsize=(max(4.0, min(width, 14.0)), fig_h))

        y_pos = np.arange(len(coef_rows))[::-1]
        finite_hrs = [r["hr"] for r in coef_rows if math.isfinite(r["hr"]) and r["hr"] > 0]
        finite_his = [r["ci95_high"] for r in coef_rows if math.isfinite(r["ci95_high"]) and r["ci95_high"] > 0]
        finite_los = [r["ci95_low"] for r in coef_rows if math.isfinite(r["ci95_low"]) and r["ci95_low"] > 0]
        max_hi = max(finite_his or finite_hrs or [5.0])
        min_lo = min(finite_los or finite_hrs or [0.2])

        ax.axvline(1.0, color="#64748b", linestyle="--", linewidth=1.2, zorder=1)
        for i, yp in enumerate(y_pos):
            r = coef_rows[i]
            hr_val = r["hr"] if math.isfinite(r["hr"]) and r["hr"] > 0 else 1.0
            lo_val = r["ci95_low"] if math.isfinite(r["ci95_low"]) and r["ci95_low"] > 0 else hr_val
            hi_val = r["ci95_high"] if math.isfinite(r["ci95_high"]) and r["ci95_high"] > 0 else min(max_hi, hr_val * 2.0)
            color = "#dc2626" if (r["p"] < 0.05 and hr_val > 1) else ("#0284c7" if r["p"] < 0.05 else "#475569")

            ax.errorbar(
                hr_val, yp,
                xerr=[[max(0.0, hr_val - lo_val)], [max(0.0, hi_val - hr_val)]],
                fmt="s", color=color, ecolor=color,
                elinewidth=1.8, capsize=4, markersize=7, zorder=3,
            )
            p_str = f"p={r['p']:.3g}"
            ci_str = f"{lo_val:.2f}-{r['ci95_high']:.2f}" if math.isfinite(r["ci95_high"]) else f"{lo_val:.2f}-Inf"
            ax.text(
                hi_val * 1.05, yp,
                f"HR={hr_val:.2f} ({ci_str}), {p_str}",
                va="center", fontsize=font_size * 0.82, color="#1e293b",
            )

        ax.set_yticks(y_pos)
        ax.set_yticklabels([r["covariate"] for r in coef_rows])
        ax.set_xscale("log")
        ax.set_xlabel("Hazard Ratio (95% CI, log scale)", labelpad=8)
        cox_title = payload.get("title") or f"Cox Proportional Hazards Forest Plot (C-index = {cph.concordance_index_:.3f})"
        ax.set_title(cox_title, pad=12, fontweight="bold")

        ax.set_xlim(max(0.02, min_lo * 0.7), max(2.5, max_hi * 4.2))
        ax.grid(True, axis="x", linestyle="--", alpha=0.35)
        sns.despine(ax=ax)
        fig.tight_layout()
        outs = fig_to_outputs(fig, dpi=dpi)

    return clean_val({
        **outs,
        "model_summary": {
            "n_obs": int(len(cov_df)),
            "n_events": int(cov_df["_E"].sum()),
            "concordance_index": float(cph.concordance_index_),
            "llr_chi2": float(llr.test_statistic),
            "llr_df": int(getattr(llr, "degrees_freedom", getattr(llr, "degrees_of_freedom", len(coef_rows)))),
            "llr_p": float(llr.p_value),
            "aic_partial": float(cph.AIC_partial_),
            "penalizer": penalizer,
            "auto_penalized": auto_penalized,
        },
        "coefficients": coef_rows,
    })


def run_api_request(endpoint: str, payload: dict) -> dict:
    if endpoint == "/api/stats/descriptive":
        df = pd.DataFrame(payload.get("rows", []))
        result = run_descriptive_stats(
            df, payload.get("value_col"), payload.get("group_col") or None
        )
    elif endpoint == "/api/stats/compare":
        result = run_statistical_test(payload)
    elif endpoint == "/api/stats/roc":
        result = run_roc_analysis(payload)
    elif endpoint == "/api/plot/seaborn":
        result = run_seaborn_plot(payload)
    elif endpoint == "/api/survival/km":
        result = run_km_analysis(payload)
    elif endpoint == "/api/survival/cox":
        result = run_cox_analysis(payload)
    else:
        raise ValueError(f"Unknown endpoint: {endpoint}")
    return {"ok": True, **result}


# =============================================================================
# 4. HTTP Handler
# =============================================================================
class BiostatHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=BASE_DIR, **kwargs)

    def _send_json(self, status: int, data: dict):
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.end_headers()

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/api/health":
            self._send_json(200, {
                "ok": True,
                "packages": ["scipy", "statsmodels", "seaborn", "matplotlib", "lifelines", "pandas"],
            })
            return
        if parsed.path == "/":
            self.path = "/index.html"
        super().do_GET()

    def do_POST(self):
        parsed = urlparse(self.path)
        try:
            if parsed.path not in {
                "/api/stats/descriptive",
                "/api/stats/compare",
                "/api/stats/roc",
                "/api/plot/seaborn",
                "/api/survival/km",
                "/api/survival/cox",
            }:
                self._send_json(404, {"ok": False, "error": f"Unknown endpoint: {parsed.path}"})
                return
            length = int(self.headers.get("Content-Length", 0))
            raw = self.rfile.read(length)
            payload = json.loads(raw.decode("utf-8")) if raw else {}
            self._send_json(200, run_api_request(parsed.path, payload))
        except Exception as exc:
            self._send_json(400, {"ok": False, "error": str(exc)})

    def log_message(self, format, *args):
        # Keep console clean
        pass


def main():
    port = int(os.environ.get("PORT", 8765))
    host = os.environ.get("HOST", "127.0.0.1")
    server = None
    if "PORT" in os.environ:
        server = ThreadingHTTPServer((host, port), BiostatHandler)
    else:
        for p in range(port, port + 10):
            try:
                server = ThreadingHTTPServer((host, p), BiostatHandler)
                port = p
                break
            except OSError:
                continue
    if server is None:
        raise RuntimeError("無法綁定可用連接埠 (8765-8774)。")

    url = f"http://127.0.0.1:{port}/"
    print(f"生統統計與繪圖網站已啟動：{url}")
    print("按 Ctrl+C 可停止伺服器。")
    if os.environ.get("NO_BROWSER") != "1" and host in ("127.0.0.1", "localhost"):
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n伺服器已關閉。")
        server.server_close()


if __name__ == "__main__":
    main()
