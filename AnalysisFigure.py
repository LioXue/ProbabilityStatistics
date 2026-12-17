from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import DataBuild as db

try:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
except ImportError as exc:
    raise ImportError(
        "AnalysisFigure.py 需要 matplotlib，请先安装"
    ) from exc


MM_PER_INCH = 25.4
NATURE_SINGLE_COLUMN_MM = 89.0
NATURE_DOUBLE_COLUMN_MM = 183.0
MAX_FIGURE_HEIGHT_MM = 247.0

COLOR_SAMPLE = "#0072B2"
COLOR_THEORY = "#E69F00"
COLOR_ERROR = "#D55E00"
COLOR_BOUND = "#000000"
COLOR_BOX_FACE = "#E6F0F7"
COLOR_TEXT = "#000000"
CURVE_COLORS = [
    "#0072B2",
    "#E69F00",
    "#009E73",
    "#D55E00",
    "#CC79A7",
    "#56B4E9",
]

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 6.0,
        "axes.labelsize": 6.0,
        "axes.titlesize": 5.5,
        "xtick.labelsize": 5.0,
        "ytick.labelsize": 5.0,
        "legend.fontsize": 5.0,
        "legend.frameon": False,
        "axes.linewidth": 0.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.minor.width": 0.25,
        "ytick.minor.width": 0.25,
        "xtick.major.size": 2.0,
        "ytick.major.size": 2.0,
        "xtick.minor.size": 1.0,
        "ytick.minor.size": 1.0,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.dpi": 1200,
        "figure.dpi": 300,
    }
)

# 0. 通用函数

def _save_or_return(fig, path, dpi):
    """保存并关闭图，path 为单路径或路径列表，None 时返回 Figure。"""
    if path is None:
        return fig
    if isinstance(path, (str, Path)):
        paths = [Path(path)]
    else:
        paths = [Path(p) for p in path]
    for p in paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=dpi)
    plt.close(fig)
    return paths[0] if len(paths) == 1 else paths


def _subplot_grid(
    n,
    fig_width_mm=NATURE_DOUBLE_COLUMN_MM,
    *,
    cell_aspect=0.85,
    min_cell_height_mm=11.0,
    max_cell_height_mm=48.0,
):
    """ 为 n 个组合创建接近方形的子图网格 """
    if n <= 0:
        raise ValueError("没有可绘制的组合")

    ncols = max(1, math.ceil(math.sqrt(n)))
    nrows = max(1, math.ceil(n / ncols))
    width_mm = float(fig_width_mm)
    cell_width_mm = width_mm / ncols
    cell_height_mm = min(
        max(min_cell_height_mm, cell_width_mm * cell_aspect),
        max_cell_height_mm,
    )
    height_mm = nrows * cell_height_mm
    if height_mm > MAX_FIGURE_HEIGHT_MM:
        cell_height_mm = MAX_FIGURE_HEIGHT_MM / nrows
        height_mm = MAX_FIGURE_HEIGHT_MM

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(width_mm / MM_PER_INCH, height_mm / MM_PER_INCH),
        squeeze=False,
    )
    flat = axes.ravel()
    for ax in flat[n:]:
        ax.axis("off")
    return fig, flat, nrows, ncols


def _adjust_grid(
    fig,
    *,
    top_mm=7.0,
    bottom_mm=2.0,
    left_mm=5.0,
    right_mm=1.5,
    hspace=0.45,
    wspace=0.28,
):
    """按毫米留出标题和标签空间的子图间距设置。"""
    width_mm = fig.get_figwidth() * MM_PER_INCH
    height_mm = fig.get_figheight() * MM_PER_INCH
    fig.subplots_adjust(
        left=min(0.30, left_mm / width_mm),
        right=1.0 - min(0.15, right_mm / width_mm),
        top=1.0 - min(0.35, top_mm / height_mm),
        bottom=min(0.25, bottom_mm / height_mm),
        hspace=hspace,
        wspace=wspace,
    )


def _add_header(fig, title=None, handles=None, *, top_mm=7.0, legend_loc=None):
    """在顶部留白区域放图题和图例。"""
    height_mm = fig.get_figheight() * MM_PER_INCH
    if title:
        fig.suptitle(
            title,
            x=0.005,
            y=1.0 - 1.2 / height_mm,
            ha="left",
            va="top",
            fontsize=7,
        )
    if handles:
        if legend_loc is None:
            legend_loc = "upper right" if title else "upper center"
        if legend_loc == "upper right":
            anchor = (0.995, 1.0 - 0.2 / height_mm)
        else:
            anchor = (0.5, 1.0 - 0.2 / height_mm)
        fig.legend(
            handles=handles,
            loc=legend_loc,
            bbox_to_anchor=anchor,
            ncol=len(handles),
            frameon=False,
            fontsize=5,
            handlelength=1.5,
            columnspacing=1.0,
        )
    return top_mm


def _filter_combos(available, counts, combos, min_count):
    """按 combos 或 min_count 筛选需要绘图的组合。"""
    if combos is None:
        return [c for c in sorted(available) if counts.get(c, 0) >= min_count]
    return [c for c in combos if c in available and counts.get(c, 0) >= min_count]


# 1. 箱线图

def plot_combo_boxplots(
    seqs,
    labels,
    pos,
    path=None,
    *,
    title=None,
    combos=None,
    min_count=1,
    fig_width_mm=NATURE_DOUBLE_COLUMN_MM,
    dpi=1200,
):
    """
    绘制每个氨基酸组合的标签箱线图
    每个组合一个子图；箱体为四分位数，叠加全部样本点，并绘制样本均值 ± 样本标准差红线
    """
    groups = db._combo_groups(seqs, pos, labels)
    counts = {combo: len(ys) for combo, ys in groups.items()}
    selected = _filter_combos(groups, counts, combos, min_count)
    if not selected:
        raise ValueError("没有符合条件的组合可用于箱线图")

    fig, axes, nrows, ncols = _subplot_grid(
        len(selected),
        fig_width_mm,
        cell_aspect=0.80,
        min_cell_height_mm=10.5,
    )
    rng = np.random.default_rng(2026)
    for i, combo in enumerate(selected):
        ax = axes[i]
        values = np.asarray(groups[combo], dtype=float)
        values = values[np.isfinite(values)]
        if values.size == 0:
            ax.set_title(f"{combo} (n=0)", fontsize=5, pad=1.5)
            ax.axis("off")
            continue

        ax.boxplot(
            [values],
            widths=0.45,
            patch_artist=True,
            showmeans=False,
            showfliers=False,
            boxprops=dict(
                facecolor=COLOR_BOX_FACE,
                edgecolor=COLOR_SAMPLE,
                linewidth=0.5,
            ),
            medianprops=dict(color=COLOR_TEXT, linewidth=0.5),
            whiskerprops=dict(color=COLOR_TEXT, linewidth=0.5),
            capprops=dict(color=COLOR_TEXT, linewidth=0.5),
        )

        jitter = rng.uniform(-0.16, 0.16, size=values.size)
        ax.scatter(
            1.0 + jitter,
            values,
            s=1.2,
            color=COLOR_SAMPLE,
            alpha=0.35,
            linewidths=0,
            zorder=2.5,
        )
        mean = float(values.mean())
        if values.size >= 2:
            sd = float(values.std(ddof=1))
            ax.errorbar(
                [1],
                [mean],
                yerr=[sd],
                fmt="o",
                color=COLOR_ERROR,
                ecolor=COLOR_ERROR,
                elinewidth=0.5,
                capsize=1.2,
                capthick=0.5,
                markersize=1.5,
                markeredgewidth=0,
                zorder=3,
            )
        else:
            ax.plot(
                [1],
                [mean],
                marker="o",
                color=COLOR_ERROR,
                markersize=1.5,
                linestyle="none",
                zorder=3,
            )

        ax.set_title(f"{combo} (n={values.size})", fontsize=5, pad=1.5)
        ax.set_xticks([])
        ax.tick_params(axis="y", labelsize=5)
        if i % ncols == 0:
            ax.set_ylabel("Label value", fontsize=6)

    handles = [
        Patch(
            facecolor=COLOR_BOX_FACE,
            edgecolor=COLOR_SAMPLE,
            linewidth=0.5,
            label="Box",
        ),
        Line2D(
            [0],
            [0],
            color=COLOR_SAMPLE,
            marker="o",
            markersize=1.5,
            linewidth=0,
            label="Sample points",
        ),
        Line2D(
            [0],
            [0],
            color=COLOR_ERROR,
            marker="o",
            markersize=1.5,
            linewidth=0.5,
            label="Mean ± s.d.",
        ),
    ]
    _add_header(fig, title=title, handles=handles, top_mm=7.0)
    _adjust_grid(
        fig,
        top_mm=7.0,
        bottom_mm=2.0,
        left_mm=10.0,
        right_mm=2.0,
        hspace=0.42,
        wspace=0.30,
    )
    return _save_or_return(fig, path, dpi)



# 2. 样本/理论均值与方差对比柱状图

def plot_combo_mean_variance(
    seqs,
    labels,
    theoretical,
    pos,
    path=None,
    *,
    title=None,
    combos=None,
    min_count=1,
    fig_width_mm=NATURE_DOUBLE_COLUMN_MM,
    dpi=1200,
):
    """
    绘制每个组合的均值、方差对比柱状图
    每个组合一个子图：x 轴分为 Mean 和 Var 两组，
    每组中蓝色柱为样本统计量，橙色柱为理论统计量，均值使用左侧 y 轴，方差使用右侧 y 轴
    """
    rows = db.compare_combo_stats(seqs, labels, theoretical, pos)
    counts = {combo: row["n"] for combo, row in rows.items()}
    selected = _filter_combos(rows, counts, combos, min_count)
    if not selected:
        raise ValueError("没有符合条件的组合可用于均值/方差对比")

    fig, axes, nrows, ncols = _subplot_grid(
        len(selected),
        fig_width_mm,
        cell_aspect=0.95,
        min_cell_height_mm=13.0,
    )
    for i, combo in enumerate(selected):
        row = rows[combo]
        ax = axes[i]
        ax2 = ax.twinx()

        ax.bar(
            [0, 1],
            [row["empirical_mean"], row["theoretical_mean"]],
            width=0.55,
            color=[COLOR_SAMPLE, COLOR_THEORY],
            linewidth=0,
        )
        ax.axhline(0.0, color=COLOR_TEXT, linewidth=0.4)

        empirical_var = row["empirical_variance"]
        if np.isfinite(empirical_var):
            ax2.bar(
                [3],
                [empirical_var],
                width=0.55,
                color=COLOR_SAMPLE,
                linewidth=0,
            )
        ax2.bar(
            [4],
            [row["theoretical_variance"]],
            width=0.55,
            color=COLOR_THEORY,
            linewidth=0,
        )
        ax2.set_ylim(bottom=0.0)

        ax.set_xlim(-0.6, 4.6)
        ax.set_xticks([0.5, 3.5])
        ax.set_xticklabels(["Mean", "Variance"], fontsize=5)
        ax.axvline(2.0, color="#B0B0B0", linewidth=0.25, linestyle=":")

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax2.spines["top"].set_visible(False)
        ax2.spines["left"].set_visible(False)
        ax2.spines["bottom"].set_visible(False)
        ax2.spines["right"].set_visible(True)

        ax.tick_params(axis="y", labelsize=5)
        ax2.tick_params(axis="y", labelsize=5, pad=1)
        ax.set_title(f"{combo} (n={row['n']})", fontsize=5, pad=1.5)
        if i % ncols == 0:
            ax.set_ylabel("Mean", fontsize=6)
        if i % ncols == ncols - 1:
            ax2.set_ylabel("Variance", fontsize=6)

    handles = [
        Patch(facecolor=COLOR_SAMPLE, edgecolor="none", label="Sample"),
        Patch(facecolor=COLOR_THEORY, edgecolor="none", label="Theoretical"),
    ]
    _add_header(fig, title=title, handles=handles, top_mm=7.0)
    _adjust_grid(
        fig,
        top_mm=7.0,
        bottom_mm=3.0,
        left_mm=9.0,
        right_mm=10.0,
        hspace=0.60,
        wspace=0.45,
    )
    return _save_or_return(fig, path, dpi)


# 3. Chebyshev 曲线

def plot_chebyshev_curves(
    seqs,
    labels,
    theoretical,
    pos,
    path=None,
    *,
    kmin=2,
    kmax=12,
    title=None,
    combos=None,
    min_count=1,
    fig_width_mm=NATURE_DOUBLE_COLUMN_MM,
    dpi=1200,
):
    """
    绘制每个组合的经验概率 P(|X-mu| >= k*sd) 与 1/k^2 曲线
    默认只绘制 k 在 kmin 和 kmax 之间的部分
    蓝色实线为经验概率，黑色虚线为 Chebyshev 上界 1/k^2
    """
    assert 2 <= kmin <= kmax, "kmin/kmax 必须满足 2 <= kmin <= kmax"
    cheb = db.verify_chebyshev(
        seqs, labels, theoretical, pos, kmax=kmax - 1
    )
    per_combo = cheb["per_combo"]
    if not per_combo:
        raise ValueError("verify_chebyshev 没有返回可绘制的组合")

    first_row = next(iter(per_combo.values()))
    ks = [k for k in sorted(first_row) if kmin <= k <= kmax]
    counts = {
        combo: next(iter(row.values()))["n"] for combo, row in per_combo.items()
    }
    selected = _filter_combos(per_combo, counts, combos, min_count)
    if not selected:
        raise ValueError("没有符合条件的组合可用于 Chebyshev 曲线")

    all_probs = []
    for combo in selected:
        row = per_combo[combo]
        for k in ks:
            all_probs.append(row[k]["rate"])
            all_probs.append(row[k]["bound"])
    y_max = max(all_probs) * 1.05 if all_probs else 1.0
    y_min = 0.0
    smooth_k = np.linspace(ks[0], ks[-1], 300)
    smooth_bound = 1.0 / (smooth_k ** 2)

    fig, axes, nrows, ncols = _subplot_grid(
        len(selected),
        fig_width_mm,
        cell_aspect=0.80,
        min_cell_height_mm=10.5,
    )
    for i, combo in enumerate(selected):
        ax = axes[i]
        row = per_combo[combo]
        rates = [row[k]["rate"] for k in ks]
        ax.plot(
            ks,
            rates,
            color=COLOR_SAMPLE,
            linewidth=0.7,
            marker="o",
            markersize=2.0,
            clip_on=False,
            zorder=5,
        )
        ax.plot(
            smooth_k,
            smooth_bound,
            color=COLOR_BOUND,
            linewidth=0.7,
            linestyle="--",
        )
        ax.set_title(f"{combo} (n={row[ks[0]]['n']})", fontsize=5, pad=1.5)
        ax.set_xlim(ks[0], ks[-1])
        ax.set_ylim(y_min, y_max)
        if len(ks) <= 10:
            ax.set_xticks(ks)
        ax.tick_params(labelsize=5)

        if i % ncols == 0:
            ax.set_ylabel("Probability", fontsize=6)
        if i // ncols == nrows - 1:
            ax.set_xlabel("k", fontsize=6)

    handles = [
        Line2D([0], [0], color=COLOR_SAMPLE, linewidth=0.7, label="Empirical"),
        Line2D(
            [0],
            [0],
            color=COLOR_BOUND,
            linewidth=0.7,
            linestyle="--",
            label="1/k² bound",
        ),
    ]
    _add_header(fig, title=title, handles=handles, top_mm=7.0)
    _adjust_grid(
        fig,
        top_mm=7.0,
        bottom_mm=3.5,
        left_mm=10.0,
        right_mm=2.0,
        hspace=0.42,
        wspace=0.28,
    )
    return _save_or_return(fig, path, dpi)


# 4. 大数定律曲线

def plot_lln_curves(
    lln_results,
    path=None,
    *,
    title=None,
    xscale="log",
    dpi=1200,
    fig_width_mm=NATURE_DOUBLE_COLUMN_MM,
    fig_height_mm=75.0,
):
    """
    根据 verify_lln 的结果绘制 max_abs_error 和 mean_abs_error 随 n 的曲线。

    参数 lln_results 可以是：
    1. 单次 verify_lln 的返回值；
    2. {标签名: verify_lln 返回值} 的字典，此时在同一张图的两张子图中叠加多条曲线。
    左图 max_abs_error，右图 mean_abs_error
    """
    if isinstance(lln_results, dict) and "overall" in lln_results:
        result_mapping = {"Result": lln_results}
    else:
        result_mapping = dict(lln_results)

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(fig_width_mm / MM_PER_INCH, fig_height_mm / MM_PER_INCH),
    )
    has_data = False
    all_ns = set()
    handles = []
    for idx, (name, result) in enumerate(result_mapping.items()):
        overall = result.get("overall", {})
        if not overall:
            continue
        ns = sorted(overall)
        all_ns.update(ns)
        color = CURVE_COLORS[idx % len(CURVE_COLORS)]
        max_errors = [overall[n]["max_abs_error"] for n in ns]
        mean_errors = [overall[n]["mean_abs_error"] for n in ns]
        axes[0].plot(
            ns,
            max_errors,
            color=color,
            marker="o",
            markersize=2.0,
            linewidth=0.8,
            label=name,
            clip_on=False,
            zorder=5,
        )
        axes[1].plot(
            ns,
            mean_errors,
            color=color,
            marker="o",
            markersize=2.0,
            linewidth=0.8,
            label=name,
            clip_on=False,
            zorder=5,
        )
        handles.append(
            Line2D(
                [0],
                [0],
                color=color,
                marker="o",
                markersize=2.0,
                linewidth=0.8,
                label=name,
            )
        )
        has_data = True

    axes[0].set_title("Max absolute error", fontsize=6)
    axes[0].set_xlabel("n")
    axes[0].set_ylabel("max_abs_error")
    axes[1].set_title("Mean absolute error", fontsize=6)
    axes[1].set_xlabel("n")
    axes[1].set_ylabel("mean_abs_error")

    all_ns = sorted(all_ns)
    for ax in axes:
        if xscale:
            ax.set_xscale(xscale)
        if 0 < len(all_ns) <= 20:
            ax.set_xticks(all_ns)
            ax.set_xticklabels([str(n) for n in all_ns], fontsize=5)
        ax.set_ylim(bottom=0.0)
        ax.tick_params(labelsize=5)

    for idx, ax in enumerate(axes):
        ax.text(
            -0.13,
            1.04,
            "ab"[idx],
            transform=ax.transAxes,
            fontsize=7,
            fontweight="bold",
            va="bottom",
            ha="left",
        )

    if not has_data:
        axes[0].text(
            0.5,
            0.5,
            "verify_lln overall is empty",
            transform=axes[0].transAxes,
            ha="center",
            va="center",
        )

    _add_header(
        fig,
        title=title,
        handles=handles if handles else None,
        top_mm=7.0,
        legend_loc="upper right",
    )
    _adjust_grid(
        fig,
        top_mm=7.0,
        bottom_mm=8.0,
        left_mm=12.0,
        right_mm=3.0,
        wspace=0.28,
    )
    return _save_or_return(fig, path, dpi)
