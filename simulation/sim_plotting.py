import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, TwoSlopeNorm
from matplotlib.gridspec import GridSpecFromSubplotSpec

from brian2 import defaultclock, ms, mV, nS

import plotting


_COND_COLORS = {
    "L4 Stellate": "tab:green",
    "Basket": "tab:red",
    "L5 IT": "tab:purple",
    "ChC": "tab:brown",
}


def _hide_axis(ax):
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def _draw_l_scale_bar(ax, x0, y0, x1, y1, color, lw=2.0):
    ax.plot(
        [x0, x1],
        [y0, y0],
        color=color,
        lw=lw,
        solid_capstyle="butt",
        clip_on=False,
        transform=ax.transAxes,
    )
    ax.plot(
        [x0, x0],
        [y0, y1],
        color=color,
        lw=lw,
        solid_capstyle="butt",
        clip_on=False,
        transform=ax.transAxes,
    )


def _prepare_voltage_traces(trace, sts):
    vmax = 10 * mV
    trace_clipped = np.clip(trace.copy(), a_min=-80 * mV, a_max=vmax)
    for st in sts:
        i = int(st / defaultclock.dt)
        trace_clipped[i] = vmax
    return trace_clipped


def plot_voltage_traces(
    ax,
    t,
    vtraces,
    st_dict,
    colors,
    show_scale_bars=True,
    scale_time_ms=20,
    scale_voltage_mv=20,
    trace_shift=0,
):
    trace_names = list(vtraces.keys())
    cum_trace_shift = 0
    ymin = -80
    for i in range(len(trace_names)):
        vtrace = vtraces[trace_names[i]]
        vtrace_plot = _prepare_voltage_traces(vtrace, st_dict[trace_names[i]])
        color = colors.get(trace_names[i], "#333333")
        shifted_trace = vtrace_plot / mV + cum_trace_shift
        ax.plot(t, shifted_trace, color=color, label=trace_names[i])
        cum_trace_shift -= trace_shift
        ymin = min(ymin, np.min(shifted_trace))

    ax.set_xlim(t[0], 50)
    ax.set_ylim(ymin - 5, 10)
    _hide_axis(ax)

    if show_scale_bars:
        bar_color = "#333333"
        sx0, sy0 = -0.06, -0.12
        sx1, sy1 = 0.22, 0.10
        _draw_l_scale_bar(ax, sx0, sy0, sx1, sy1, bar_color, lw=2.0)
        ax.text(
            (sx0 + sx1) * 0.5,
            sy0 - 0.04,
            f"{scale_time_ms} ms",
            color=bar_color,
            ha="center",
            va="top",
            transform=ax.transAxes,
        )
        ax.text(
            sx0 - 0.02,
            (sy0 + sy1) * 0.5,
            f"{scale_voltage_mv} mV",
            color=bar_color,
            rotation=90,
            ha="right",
            va="center",
            transform=ax.transAxes,
        )


def plot_scenario(
    ax,
    trace,
    spikes,
    t_del,
    plot_conductances=True,
    plot_vs=False,
    show_scale_bars=False,
    scale_time_ms=20,
    scale_voltage_mv=20,
    scale_cond_ns=20,
    conductance_ylim=None,
    show_cond_legend=False,
    show_cond_scale_bar=False,
    legend_ax=None,
):
    t = (trace.t - t_del) / ms
    vtraces = {"va": trace.va}
    colors = {"va": "#333333"}
    if plot_vs:
        vtraces["vs"] = trace.vs
        colors["vs"] = "#666666"

    plot_voltage_traces(
        ax,
        t,
        vtraces=vtraces,
        st_dict={"vs": spikes.t, "va": spikes.t},
        colors=colors,
        show_scale_bars=show_scale_bars,
        scale_time_ms=scale_time_ms,
        scale_voltage_mv=scale_voltage_mv,
    )

    if plot_conductances:
        conductances = {
            "L4 Stellate": trace.gL4_t,
            "Basket": trace.gBas_t,
            "L5 IT": trace.gL5_t,
            "ChC": trace.gChC_t,
        }
        ax2 = ax.twinx()

        for name, vals in conductances.items():
            color = _COND_COLORS.get(name, "tab:gray")
            ax2.fill_between(
                t,
                0,
                vals / nS,
                alpha=0.2,
                color=color,
                label=name,
                rasterized=True,
            )
        ax2.set_ylabel("Conductances (nS)")
        if conductance_ylim is not None:
            ax2.set_ylim(*conductance_ylim)
        lines2, labels2 = ax2.get_legend_handles_labels()
        if show_cond_legend and labels2:
            (legend_ax if legend_ax is not None else ax).legend(
                lines2,
                labels2,
                loc="center",
                title="Conductance",
                frameon=False,
            )

        _hide_axis(ax2)

        cond_color = "#333333"
        if show_cond_scale_bar:
            rx0, ry0 = 1.03, 0.66
            ry1 = 0.35
            _draw_l_scale_bar(ax2, rx0, ry0, rx0, ry1, cond_color, lw=2.0)
            ax2.text(
                rx0 + 0.02,
                (ry0 + ry1) * 0.5,
                f"{scale_cond_ns} nS",
                color=cond_color,
                rotation=90,
                ha="left",
                va="center",
                transform=ax2.transAxes,
            )


def plot_heatmap(
    data_map,
    col_vec,
    row_vec,
    xlabel,
    ylabel,
    title=None,
    cbar_label=None,
    cmap="jet",
    vmin=None,
    vmax=None,
    contour_level=None,
    markers=None,
    dark_bg=False,
    ax=None,
    cbar_ticks=None,
    cbar_ticklabels=None,
    discrete_values=None,
    diverging_center=None,
    clims=None,
    show_cbar=True,
    legend_ax=None,
):
    created_fig = ax is None
    if created_fig:
        fig, ax = plotting.create_figure(1, 1, figsize=(2.0, 1.3))
    else:
        fig = ax.get_figure()

    if dark_bg:
        ax.set_facecolor((0.2, 0.2, 0.2))

    masked = np.ma.masked_invalid(data_map)
    extent = [col_vec[0], col_vec[-1], row_vec[0], row_vec[-1]]
    imshow_kwargs = dict(origin="lower", aspect="auto", extent=extent)
    if discrete_values is not None:
        vals = np.sort(np.unique(np.asarray(discrete_values, dtype=float)))
        if clims is not None:
            vals = vals[(vals >= clims[0]) & (vals <= clims[1])]
        if vals.size == 0:
            raise ValueError("clims excludes all discrete_values")
        if vals.size == 1:
            boundaries = np.array([vals[0] - 0.5, vals[0] + 0.5], dtype=float)
        else:
            steps = np.diff(vals)
            mids = vals[:-1] + 0.5 * steps
            boundaries = np.concatenate(
                ([vals[0] - 0.5 * steps[0]], mids, [vals[-1] + 0.5 * steps[-1]])
            )
        base_cmap = plt.get_cmap(cmap)
        if vals.size == 1:
            sample_points = np.array([0.5])
        else:
            edge_margin = 1.0 / (2 * vals.size + 2)
            sample_points = np.linspace(0, 1.0 - edge_margin, vals.size)
        cmap_colors = base_cmap(sample_points)
        cmap_obj = plt.matplotlib.colors.ListedColormap(cmap_colors)
        imshow_kwargs.update(
            cmap=cmap_obj,
            norm=BoundaryNorm(boundaries, cmap_obj.N, clip=True),
        )
    elif diverging_center is not None:
        finite_data = data_map[np.isfinite(data_map)]
        dmin = clims[0] if clims is not None else np.nanmin(finite_data)
        dmax = clims[1] if clims is not None else np.nanmax(finite_data)
        norm = TwoSlopeNorm(vmin=dmin, vcenter=diverging_center, vmax=dmax)
        imshow_kwargs.update(cmap=cmap, norm=norm)
    else:
        imshow_kwargs.update(
            cmap=cmap,
            vmin=clims[0] if clims is not None else vmin,
            vmax=clims[1] if clims is not None else vmax,
        )
    im = ax.imshow(masked, **imshow_kwargs)

    if dark_bg:
        im.set_alpha((~np.isnan(data_map)).astype(float))

    if show_cbar:
        if legend_ax is None:
            cbar = fig.colorbar(im, ax=ax, shrink=0.7, aspect=5, pad=0.05)
        else:
            cax = legend_ax if hasattr(legend_ax, "set_ylabel") else fig.add_subplot(legend_ax)
            cbar = fig.colorbar(im, cax=cax, shrink=0.7, aspect=5, pad=0.05)

        cbar.set_label("")
        if cbar_label is not None:
            cbar.ax.set_title(cbar_label, pad=4)

        if discrete_values is not None and cbar_ticks is None:
            cbar_ticks = vals
        if cbar_ticks is not None:
            cbar.set_ticks(cbar_ticks)
            cbar.ax.tick_params(length=3, width=1)
            cbar.ax.minorticks_off()
        if cbar_ticklabels is not None:
            cbar.set_ticklabels(cbar_ticklabels)

    if contour_level is not None and np.isfinite(data_map).any():
        finite_max = np.nanmax(data_map[np.isfinite(data_map)])
        ax.contour(
            col_vec,
            row_vec,
            np.nan_to_num(data_map, nan=finite_max),
            levels=[contour_level],
            colors="white",
            linestyles="--",
            linewidths=2.5,
        )

    if markers is not None:
        for mx, my in markers:
            ax.plot(
                mx,
                my,
                marker="*",
                linestyle="None",
                color="#333333",
                markersize=6,
                markeredgewidth=1.5,
            )

    if title is not None:
        ax.set_title(title)

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    return fig, ax


def create_stacked_scenario_axes(
    fig,
    subplot_spec,
    cond_order=None,
    cond_height=0.5,
    voltage_height=1.0,
    hspace=0.12,
):
    if cond_order is None:
        cond_order = ["L4 Stellate", "Basket", "L5 IT", "ChC"]

    n_cond = len(cond_order)
    height_ratios = [cond_height] * n_cond + [voltage_height]
    gs = GridSpecFromSubplotSpec(
        n_cond + 1,
        1,
        subplot_spec=subplot_spec,
        height_ratios=height_ratios,
        hspace=hspace,
    )

    cond_axes = []
    first_ax = None
    for i in range(n_cond):
        ax_i = fig.add_subplot(gs[i, 0], sharex=first_ax)
        if first_ax is None:
            first_ax = ax_i
        cond_axes.append(ax_i)

    voltage_ax = fig.add_subplot(gs[-1, 0], sharex=first_ax)
    return {"cond_axes": cond_axes, "voltage_ax": voltage_ax, "cond_order": cond_order}


def _hide_all_spines(ax):
    for spine in ax.spines.values():
        spine.set_visible(False)


def _style_compact_cond_axis(ax, show_ylabel=False, ylabel="", label_color="#333333"):
    _hide_all_spines(ax)
    ax.tick_params(axis="x", bottom=False, labelbottom=False)
    ax.tick_params(axis="y", left=False, right=False, labelleft=False, labelright=False)
    ax.set_yticks([])
    ax.set_yticklabels([])
    if show_ylabel:
        ax.set_ylabel(
            ylabel,
            rotation=0,
            ha="right",
            va="center",
            labelpad=10,
            fontsize=plotting.default_fontsize,
            fontfamily="Arial",
            color=label_color,
        )
    else:
        ax.set_ylabel("")


def _draw_scale_bar_with_label(
    ax,
    x0,
    y0,
    scale_value,
    axis_orient,
    label_text,
    label_offset=0.03,
    color="#333333",
    lw=2.0,
    label_side="left",
):
    if axis_orient == "h":
        lim = ax.get_xlim()
        bar_length_norm = scale_value / (lim[1] - lim[0])
        x1 = x0 + bar_length_norm
        y1 = y0
        _draw_l_scale_bar(ax, x0, y0, x1, y1, color, lw=lw)
        ax.text(
            (x0 + x1) * 0.5,
            y0 - label_offset,
            label_text,
            color=color,
            ha="center",
            va="top",
            transform=ax.transAxes,
        )
    else:
        lim = ax.get_ylim()
        bar_length_norm = scale_value / (lim[1] - lim[0])
        x1 = x0
        y1 = y0 + bar_length_norm
        _draw_l_scale_bar(ax, x0, y0, x1, y1, color, lw=lw)
        if label_side == "right":
            ax.text(
                x0 + label_offset,
                (y0 + y1) * 0.5,
                label_text,
                color=color,
                rotation=90,
                ha="left",
                va="center",
                transform=ax.transAxes,
            )
        else:
            ax.text(
                x0 - label_offset,
                (y0 + y1) * 0.5,
                label_text,
                color=color,
                rotation=90,
                ha="right",
                va="center",
                transform=ax.transAxes,
            )


def plot_compact_conductances(
    cond_axes,
    trace,
    t_del,
    conductance_ylim=(0, 200),
    cond_order=None,
    show_cond_labels=False,
    show_cond_scale_bar=False,
    cond_scale_ns=100,
    cond_scale_axis_index=-1,
    cond_alpha=0.25,
    cond_lw=0.9,
):
    if cond_order is None:
        cond_order = ["L4 Stellate", "Basket", "L5 IT", "ChC"]

    conductances = {
        "L4 Stellate": trace.gL4_t,
        "Basket": trace.gBas_t,
        "L5 IT": trace.gL5_t,
        "ChC": trace.gChC_t,
    }

    t = (trace.t - t_del) / ms
    cond_handles = []
    cond_labels = []

    for ax_c, name in zip(cond_axes, cond_order):
        vals = conductances[name] / nS
        color = _COND_COLORS.get(name, "tab:gray")
        ax_c.fill_between(t, 0, vals, color=color, alpha=cond_alpha, rasterized=True)
        h, = ax_c.plot(t, vals, color=color, lw=cond_lw)
        cond_handles.append(h)
        cond_labels.append(name)

        if conductance_ylim is not None:
            ax_c.set_ylim(*conductance_ylim)

        _style_compact_cond_axis(
            ax_c,
            show_ylabel=show_cond_labels,
            ylabel=name,
            label_color=color,
        )

    if show_cond_scale_bar and len(cond_axes) > 0:
        sb_ax = cond_axes[cond_scale_axis_index]
        bar_color = "#333333"
        _draw_scale_bar_with_label(
            sb_ax,
            1.03,
            0.08,
            cond_scale_ns,
            "v",
            f"{cond_scale_ns} nS",
            label_offset=0.03,
            color=bar_color,
            lw=2.0,
            label_side="right",
        )

    return cond_handles, cond_labels


def plot_scenario_stacked(
    cond_axes,
    voltage_ax,
    trace,
    spikes,
    t_del,
    plot_vs=False,
    conductance_ylim=(0, 200),
    voltage_ylim=(-80, 10),
    show_cond_labels=False,
    show_scale_bars=False,
    scale_time_ms=20,
    scale_voltage_mv=20,
    show_cond_legend=False,
    legend_ax=None,
    show_cond_scale_bar=False,
    cond_scale_ns=100,
    cond_scale_axis_index=-1,
    cond_order=None,
    cond_alpha=0.25,
    cond_lw=0.9,
    voltage_color="#333333",
    soma_color="#666666",
):
    if cond_order is None:
        cond_order = ["L4 Stellate", "Basket", "L5 IT", "ChC"]

    cond_handles, cond_labels = plot_compact_conductances(
        cond_axes,
        trace,
        t_del=t_del,
        conductance_ylim=conductance_ylim,
        cond_order=cond_order,
        show_cond_labels=show_cond_labels,
        show_cond_scale_bar=show_cond_scale_bar,
        cond_scale_ns=cond_scale_ns,
        cond_scale_axis_index=cond_scale_axis_index,
        cond_alpha=cond_alpha,
        cond_lw=cond_lw,
    )

    va_plot = _prepare_voltage_traces(trace.va, spikes.t)
    t = (trace.t - t_del) / ms
    if plot_vs:
        vs_plot = _prepare_voltage_traces(trace.vs, spikes.t)
        voltage_ax.plot(t, vs_plot / mV, color=soma_color)
    voltage_ax.plot(t, va_plot / mV, color=voltage_color)
    voltage_ax.set_ylim(*voltage_ylim)

    x_min = -t_del / ms
    x_max = 40
    voltage_ax.set_xlim(x_min, x_max)

    _hide_all_spines(voltage_ax)
    voltage_ax.set_xlabel("")
    voltage_ax.set_ylabel("")
    voltage_ax.set_xticks([])
    voltage_ax.set_yticks([])

    if show_cond_legend and len(cond_handles) > 0:
        (legend_ax if legend_ax is not None else cond_axes[0]).legend(
            cond_handles,
            cond_labels,
            loc="center",
            title="Conductance",
            frameon=False,
        )

    if show_scale_bars:
        bar_color = "#333333"
        sx0, sy0 = -0.06, -0.12
        _draw_scale_bar_with_label(
            voltage_ax,
            sx0,
            sy0,
            scale_time_ms,
            "h",
            f"{scale_time_ms} ms",
            label_offset=0.04,
            color=bar_color,
            lw=2.0,
        )
        _draw_scale_bar_with_label(
            voltage_ax,
            sx0,
            sy0,
            scale_voltage_mv,
            "v",
            f"{scale_voltage_mv} mV",
            label_offset=0.02,
            color=bar_color,
            lw=2.0,
            label_side="left",
        )


def plot_scenario_stacked_in_slot(fig, subplot_spec, trace, spikes, t_del, cond_order=None, **kwargs):
    layout = create_stacked_scenario_axes(fig, subplot_spec, cond_order=cond_order)
    plot_scenario_stacked(
        layout["cond_axes"],
        layout["voltage_ax"],
        trace,
        spikes,
        t_del=t_del,
        cond_order=cond_order,
        **kwargs,
    )
    return layout
