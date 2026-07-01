import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.ndimage import gaussian_filter1d

import bursts
import psth_utils

default_fontsize = 8
default_fontfamily = 'Arial'

# Configure matplotlib style for cleaner plots
def configure_plot_style():
    """
    Configure matplotlib and seaborn for clean, publication-ready plots.
    Removes spines, adds proper spacing, and prevents lines extending beyond ticks.
    """
    # Reset to defaults first
    plt.rcdefaults()
    
    # Set seaborn whitegrid style (removes top/right spines, adds subtle gridlines)
    sns.set_style("whitegrid")
    
    # Configure matplotlib parameters for better aesthetics
    plt.rcParams.update({
        # Remove top and right spines
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.spines.left': True,
        'axes.spines.bottom': True,
        
        # Spine properties
        'axes.linewidth': 0.8,
        'axes.edgecolor': 'black',
        
        # Grid (disabled for cleaner look)
        'axes.grid': False,
        
        # Margins - prevent lines from extending beyond extreme ticks
        'axes.xmargin': 0.05,
        'axes.ymargin': 0.05,
        
        # Remove padding between axes and labels
        'axes.labelpad': 4,
        
        # Tick properties
        'xtick.bottom': True,
        'xtick.top': False,
        'ytick.left': True,
        'ytick.right': False,
        'xtick.major.size': 4,
        'xtick.minor.size': 2,
        'ytick.major.size': 4,
        'ytick.minor.size': 2,
        'xtick.major.pad': 4,
        'ytick.major.pad': 4,
        
        # Font - set explicitly after seaborn style
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
        'font.size': default_fontsize,
    })

# Apply style at module import
configure_plot_style()


def apply_axis_style(ax, remove_spines=['top', 'right'], offset=5):
    """
    Apply consistent styling to a matplotlib axis.
    
    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axis to style
    remove_spines : list
        Which spines to remove ('top', 'bottom', 'left', 'right')
    offset : float
        Offset distance for axis spines (creates space between ax and axis)
    """
    # Remove specified spines
    for spine in remove_spines:
        ax.spines[spine].set_visible(False)
    
    # Offset remaining spines
    for spine in ['left', 'bottom']:
        if spine not in remove_spines:
            ax.spines[spine].set_position(('outward', offset))
    
    return ax


def apply_bounded_axis_style(ax, remove_spines=['top', 'right'], offset=5, x_bounds=None, y_bounds=None):
    """
    Apply axis styling with bounded spines (useful for categorical plots).
    Restricts spine extent to exact bounds between ticks.
    
    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axis to style
    remove_spines : list
        Which spines to remove ('top', 'bottom', 'left', 'right')
    offset : float
        Offset distance for axis spines
    x_bounds : tuple, optional
        (xmin, xmax) bounds for bottom spine. For 2 categories: (-0.5, 1.5)
    y_bounds : tuple, optional
        (ymin, ymax) bounds for left spine. If None, spans full data range.
    
    Example
    -------
    >>> # For 2 categorical x-values
    >>> ax.scatter([0, 1], y_data)
    >>> apply_bounded_axis_style(ax, x_bounds=(-0.5, 1.5))
    """
    # Remove specified spines
    for spine in remove_spines:
        ax.spines[spine].set_visible(False)
    
    # Offset remaining spines
    for spine in ['left', 'bottom']:
        if spine not in remove_spines:
            ax.spines[spine].set_position(('outward', offset))
    
    # Set bounds for spines if specified
    if x_bounds is not None and 'bottom' not in remove_spines:
        ax.spines['bottom'].set_bounds(*x_bounds)
    if y_bounds is not None and 'left' not in remove_spines:
        ax.spines['left'].set_bounds(*y_bounds)
    
    return ax


def create_figure(nrows=1, ncols=1, figsize=None, **kwargs):
    """
    Create a figure with default styling applied.
    
    Parameters
    ----------
    nrows : int
        Number of rows of subplots
    ncols : int
        Number of columns of subplots
    figsize : tuple, optional
        Figure size (width, height)
    **kwargs
        Additional arguments passed to plt.subplots()
    
    Returns
    -------
    fig : matplotlib.figure.Figure
        Figure object
    ax(es) : matplotlib.axes.Axes or array of Axes
        Axes object(s)
    """
    if figsize is None:
        figsize = (4 * ncols, 3.5 * nrows)
    
    fig, ax = plt.subplots(nrows, ncols, figsize=figsize, **kwargs)
    
    # Apply styling to all axes
    if nrows == 1 and ncols == 1:
        apply_axis_style(ax)
    else:
        axes_flat = np.atleast_1d(ax).ravel()
        for a in axes_flat:
            apply_axis_style(a)
    
    return fig, ax


def plot_fr(data, ts, ax, title, ylabel):
    im = ax.imshow(data, aspect='auto', 
            extent=[ts[0], ts[-1], 
                    1, data.shape[0]], origin='lower', cmap='viridis')
    ax.set_xlabel('Time (s)')
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    return im

def plot_raster(data, ts, ax, title, ylabel, stim_duration=0.25, color='#333333', scale_trials=10):
    n_trials = data.shape[0]
    vline_overlap = -0.1
    vline_range = 0.5 + vline_overlap
    ax.axvspan(0, stim_duration, color="#cccccc", alpha=1.0, zorder=0)

    for trial in range(n_trials):
        spike_times = ts[data[trial] > 0]
        ax.vlines(spike_times, trial - vline_range, trial + vline_range, color=color, linewidth=0.5)

    ax.set_ylim(-0.5, n_trials - 0.5)

    apply_axis_style(ax, offset=4, remove_spines=['top', 'right', 'left'])
    ax.set_xlabel('Time (s)', fontsize=default_fontsize)
    
    # Hide y-axis ticks and label, replace with vertical scale bar
    ax.set_yticks([])
    ax.set_yticklabels([])
    
    # Draw vertical scale bar for trials (replicating _draw_l_scale_bar logic from sim_plotting.py)
    if scale_trials > 0:
        scale_bar_trials = min(scale_trials, n_trials)
        scale_bar_height = scale_bar_trials / n_trials
        
        # Position scale bar to the left of plot (in normalized axes coordinates)
        x0 = -0.08  # x position (left of plot)
        y0 = 0.1    # y start position (bottom of scale bar)
        y1 = y0 + scale_bar_height  # y end position (scaled to correspond to y-axis scale)
        
        # Draw vertical line
        ax.plot(
            [x0, x0],
            [y0, y1],
            color='#333333ff',
            lw=1.0,
            solid_capstyle="butt",
            clip_on=False,
            transform=ax.transAxes,
        )
        
        # Add label
        ax.text(
            x0 - 0.02,
            (y0 + y1) / 2,
            f'{scale_bar_trials} trials',
            color='#333333ff',
            ha='right',
            va='center',
            fontsize=default_fontsize,
            rotation=90,
            transform=ax.transAxes,
        )
    
    ax.set_title(title, fontsize=default_fontsize)

    return ax

def plot_unit_raster_from_st(ax, ax_title, u_st, u_st_trial, ntrials, 
                           dt=0.001, xlims=[-0.1, 0.4], ylims=[], raster_color='#333333', scale_trials=10):
    time_before_stim = 0.3
    window_dur = time_before_stim + 0.2 + 0.5
    plotted_unit_id = list(u_st.keys())[0]
    upostomission_psth, post_time = psth_utils.psth_from_event_spikes(
        [plotted_unit_id], u_st, u_st_trial, 
        time_before_stim, window_dur, [ntrials], bin_size=dt)

    postomission_trial_raster = upostomission_psth[0,:,:ntrials] * dt
    ax = plot_raster(postomission_trial_raster.T, post_time, ax, ax_title, 'Stim index', color=raster_color, scale_trials=scale_trials)
    ax.set_xlim(xlims)
    if len(ylims) > 0:
        ax.set_ylim(ylims)

def plot_unit_raster(plotted_unit_id, ax, ax_title, st, st_trial, ntrials, 
                    dt=0.001, xlims=[-0.1, 0.4], ylims=[], scale_trials=10):
    u_st = {plotted_unit_id: st[plotted_unit_id]}
    #ntrials = max(ntrials, np.max(st_trial[plotted_unit_id], initial=0))
    u_st_trial = {plotted_unit_id: st_trial[plotted_unit_id]}
    plot_unit_raster_from_st(ax, ax_title, u_st, u_st_trial, ntrials, 
                        dt=dt, xlims=xlims, ylims=ylims, raster_color='#333333', scale_trials=scale_trials)


def plot_raster_with_burst(plotted_unit_id, ax, ax_title, st, st_trial, ntrials, 
                           dt=0.001, xlims=[-0.1, 0.4], ylims=[], scale_trials=10):
    u_st = {plotted_unit_id: st[plotted_unit_id]}
    u_st_trial = {plotted_unit_id: st_trial[plotted_unit_id]}
    plot_unit_raster_from_st(ax, ax_title, u_st, u_st_trial, ntrials, 
                        dt=dt, xlims=xlims, ylims=ylims, raster_color='#333333', scale_trials=scale_trials)

    uburst = bursts.detect_bursts((st[plotted_unit_id ] + st_trial[plotted_unit_id]))
    if len(uburst) > 0:
        burst_spike_idx = np.concatenate(uburst)
        uburst_st = {plotted_unit_id: st[plotted_unit_id][burst_spike_idx]}
        uburst_st_trial = {plotted_unit_id: st_trial[plotted_unit_id][burst_spike_idx]}
        plot_unit_raster_from_st(ax, ax_title, uburst_st, uburst_st_trial, ntrials, 
                        dt=dt, xlims=xlims, ylims=ylims, 
                        #raster_color='#bf2d37ff', 
                        raster_color='#e7541cff',
                        #raster_color='#baa965ff',
                        #raster_color='#7a00f0ff',
                        #raster_color='#ff00ffff', 
                        scale_trials=scale_trials)
   


def plot_smoothed_x(ts, x, sigma_samples, ax, stim_duration=0.25, color=None):
    y = gaussian_filter1d(x, sigma=sigma_samples)
    ax.axvspan(0, stim_duration, color="gray", alpha=0.2, zorder=0)
    if color is not None:
        ax.plot(ts, y, color=color, linewidth=1)
    else:
        ax.plot(ts, y, linewidth=1)
    apply_axis_style(ax, offset=4)
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Firing rate (Hz)')
    return ax


def gscatter_per_layer(df, xvar, yvar, xlab, ylab, 
                       abline_slopes=[1], lims=[], layers = [2, 4, 5, 6]):
    n_layers = len(layers)
    nrows = int(np.ceil(n_layers / 4))
    fig_scatter, axes_scatter = plt.subplots(
        nrows, min(n_layers, 4),
        figsize=(n_layers * 2.5, nrows * 2.5),
        sharex="col",
        sharey="row",
    )

    # flatten axes for easy indexing
    axes_flat_scatter = axes_scatter.ravel()

    for i, layer in enumerate(layers):
        g = df[df.cortical_layer == layer]
        #vals = g[xvar] - g[yvar]

        # Scatterplot
        ax = axes_flat_scatter[i]
        apply_axis_style(ax, offset=4)
        ax.scatter(g[xvar].values, g[yvar].values,
                    s=9, alpha=0.3)

        # Plot ablines
        xlim = ax.get_xlim()
        x = np.array(xlim)
        for abline_slope in abline_slopes:
            if abline_slope > 10:
                ax.axvline(x=0, color='gray', linestyle='--', linewidth=0.8)
            else:
                ax.plot(x, abline_slope * x, color='gray', linestyle='--', linewidth=0.8)
        ax.set_title(f"Layer {layer}")
        ax.set_xlabel(xlab)
        ax.set_ylabel(ylab)
        if len(lims) > 0:
            ax.set_xlim(lims)
            ax.set_ylim(lims)

    fig_scatter.tight_layout()
    return fig_scatter

def get_pval_star(pval):
    """Convert p-value to significance star."""
    if pval < 0.001:
        return '***'
    elif pval < 0.01:
        return '**'
    elif pval < 0.05:
        return '*'
    else:
        return 'n.s.'


def ghist_per_layer(df, xvar, yvar=None, xlab="", layers = [2, 4, 5, 6], nbins=10, range=(-1, 1), 
                    plot_median=False, pval_dict=None):
    n_layers = len(layers)
    nrows = 1
    show_ci = pval_dict is not None
    if show_ci:
        nrows = nrows * 2
    fig_hist, axes_hist = create_figure(nrows=nrows, ncols=min(n_layers, 4), 
                                        figsize=(n_layers * 2.0, 1.6 + show_ci * 0.24),
                                        #sharex="col", sharey="row", 
                                        height_ratios=[0.9, 0.15] if show_ci else None)
    # flatten axes for easy indexing
    axes = axes_hist.ravel()

    for i, layer in enumerate(layers):
        g = df[df.cortical_layer == layer]
        if yvar is not None:
            vals = g[xvar] - g[yvar]
        else:
            vals = g[xvar]

        # Scatterplot
        ax = axes[i]
        apply_axis_style(ax, offset=4)
        #ax.axvline(x=0, color='gray', linestyle='--', linewidth=0.8)
        vals_clipped = np.clip(vals.values, range[0], range[1])
        ax.hist(vals_clipped, bins=nbins, range=range, edgecolor='#e7541cff', facecolor='white')
        
        # Plot median line if requested
        if plot_median and not show_ci:
            median_val = np.nanmedian(vals.values)
            ax.axvline(x=median_val, color='red', linestyle='-', linewidth=1, label=f'Median: {median_val:.3f}')
            #ax.legend()
        
        ax.set_title(f"L{layer}")
        ax.set_ylabel("# Cell")
        if not show_ci:
            ax.set_xlabel(f"{xlab}")
    
    if show_ci:
        # ci_ax_lims = np.array([np.inf, -np.inf])
        # for i, layer in enumerate(layers):
        #     pval = pval_dict[layer]
        #     ci_ax_lims[0] = min(ci_ax_lims[0], pval["ci_lower"])
        #     ci_ax_lims[1] = max(ci_ax_lims[1], pval["ci_upper"])
        # ci_abs_max = np.max(np.abs(ci_ax_lims))
        # ci_ax_lims = [ci_abs_max * -1.5, ci_abs_max * 1.5]
        for i, layer in enumerate(layers):
            ax = axes[i + len(layers)]
            # Hide y-axis
            ax.spines['left'].set_visible(False)
            ax.set_yticks([])
            ax.set_ylabel('')

            ax.axvline(x=0, color='gray', linestyle='--', linewidth=0.8)
            pval = pval_dict[layer]
            ax.plot([pval["ci_lower"], pval["ci_upper"]], [0, 0], color='#333333ff', linewidth=2)
            ax.plot(pval["estimate"], 0, marker='o', color='#333333ff', markersize=6)
            # Add p-value significance label above the marker
            ax.text(pval["estimate"], 0.01, get_pval_star(pval["p_value"]), 
                   ha='center', va='bottom', fontsize=10)
            ci_abs_max = np.max(np.abs([pval["ci_lower"], pval["ci_upper"]]))
            ci_ax_lims = [ci_abs_max * -1.5, ci_abs_max * 1.5]
            ax.set_xlim(ci_ax_lims)
            ax.set_xlabel(f"{xlab}")

    fig_hist.tight_layout()
    return fig_hist


def gecdf_per_layer(df, xvar, yvar=None, xlab="", layers=[2, 4, 5, 6], plot_median=True, xlim=[]):
    """
    Plot empirical cumulative distribution function (ECDF) per layer.
    
    Parameters
    ----------
    df : DataFrame
        Data frame containing the variables
    xvar : str
        Column name for x variable
    yvar : str, optional
        Column name for y variable. If provided, val = xvar - yvar. Otherwise val = xvar
    xlab : str
        Label for x-axis
    layers : list
        List of layers to plot
    plot_median : bool
        Whether to plot the median with a vertical line
    xlim : list, optional
        X-axis limits
    """
    n_layers = len(layers)
    nrows = int(np.ceil(n_layers / 4))
    fig_ecdf, axes_ecdf = plt.subplots(
        nrows, min(n_layers, 4),
        figsize=(n_layers * 2.9, nrows * 2.1),
    )

    # flatten axes for easy indexing
    axes = axes_ecdf.ravel()

    for i, layer in enumerate(layers):
        g = df[df.cortical_layer == layer]
        if yvar is not None:
            vals = g[xvar] - g[yvar]
        else:
            vals = g[xvar]

        ax = axes[i]
        apply_axis_style(ax, offset=4)
        
        # Compute ECDF
        sorted_vals = np.sort(vals.values)
        ecdf = np.arange(1, len(sorted_vals) + 1) / len(sorted_vals)
        
        # Plot ECDF with proper line styling
        ax.plot(sorted_vals, ecdf, color='steelblue', linewidth=1.5)
        
        # Mark median if requested
        if plot_median:
            median_val = np.nanmedian(vals.values)
            ax.axvline(x=median_val, color='red', linestyle='-', linewidth=1, 
                      label=f'Median: {median_val:.3f}')
            #ax.legend(fontsize=8)
        
        ax.set_title(f"L{layer}")
        ax.set_ylabel("Cumulative\nprobability")
        ax.set_xlabel(f"{xlab}")
        #ax.grid(True, alpha=0.3)
        if len(xlim) > 0:
            ax.set_xlim(xlim)
    fig_ecdf.tight_layout()
    return fig_ecdf

def plot_scatter_clipped(ax, x, y, xrange=[], yrange=[], s=9, alpha=0.3, color='blue', label=None):
    """
    Plot clipped x, y data as scatter on existing axes.
    
    Parameters:
    -----------
    ax : matplotlib axes object
        Axes to plot on
    x, y : 1D arrays
        Data to plot (will be raveled and NaN-masked)
    vmin, vmax : float
        Clipping range
    s : int
        Scatter point size
    alpha : float
        Alpha transparency
    color : str
        Point color
    label : str
        Legend label
    """
    x_flat = x.ravel()
    y_flat = y.ravel()
    valid = ~np.isnan(x_flat) & ~np.isnan(y_flat)
    x_valid = x_flat[valid]
    y_valid = y_flat[valid]
    
    x_clip = x_valid
    y_clip = y_valid
    if len(xrange) > 0:
        x_clip = np.clip(x_valid, xrange[0], xrange[1])
    if len(yrange) > 0:
        y_clip = np.clip(y_valid, yrange[0], yrange[1])
    
    ax.scatter(x_clip, y_clip, s=s, alpha=alpha, color=color, label=label, rasterized=True)


def plot_density_clipped(ax, x, y, xrange=[], yrange=[], bw=0.8):
    x_flat = x.ravel()
    y_flat = y.ravel()
    valid = ~np.isnan(x_flat) & ~np.isnan(y_flat)
    x_valid = x_flat[valid]
    y_valid = y_flat[valid]
    
    x_clip = x_valid
    y_clip = y_valid
    if len(xrange) > 0:
        x_clip = np.clip(x_valid, xrange[0], xrange[1])
    if len(yrange) > 0:
        y_clip = np.clip(y_valid, yrange[0], yrange[1])

    # 2D density plot with Gaussian smoothing
    sns.kdeplot(
        x=x_clip,
        y=y_clip,
        fill=True,          # filled contours
        levels=50,          # smoothness / number of contours
        cmap="viridis",
        bw_adjust=bw,      # bandwidth scaling (increase = smoother)
        ax=ax
    )


def plot_isi_comparison(ax, spike_dict1, spike_dict2, unit_id, label1, label2, 
                       log_scale=True, bin_size=0.001, max_isi=0.1, n_bins=20,
                       colours=['steelblue', 'coral']):
    """
    Plot ISI distribution comparison for a unit across two conditions.
    
    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes to plot on
    spike_dict1 : dict
        Dictionary with unit IDs as keys and spike times (in seconds) as values
    spike_dict2 : dict
        Dictionary with unit IDs as keys and spike times (in seconds) as values
    unit_id : int
        Unit ID to plot
    label1 : str
        Label for first histogram
    label2 : str
        Label for second histogram
    log_scale : bool
        Whether to use log scale on x-axis and logarithmic bins (default: True)
    bin_size : float
        Minimum bin size in seconds (default: 0.001 = 1 ms)
    max_isi : float
        Maximum ISI in seconds (default: 0.1 = 100 ms)
    n_bins : int
        Number of bins (default: 20)
    """
    # Get spike times for this unit in ms
    sts1 = spike_dict1[unit_id] 
    sts2 = spike_dict2[unit_id] 
    sts1 = (sts1 - sts1[0]) * 1000  # convert to ms
    sts2 = (sts2 - sts2[0]) * 1000  # convert to ms
    max_isi_ms = max_isi * 1000
    bin_size_ms = bin_size * 1000
    
    import spiking_utils
    # Compute isi distributions with bin sizes matching the axis scale
    bin_centers_ms, counts1, edges_ms = spiking_utils.compute_isi_distribution(
        sts1, bin_size=bin_size_ms, max_isi=max_isi_ms, n_bins=n_bins, log_bins=log_scale)
    bin_centers_ms2, counts2, edges_ms2 = spiking_utils.compute_isi_distribution(
        sts2, bin_size=bin_size_ms, max_isi=max_isi_ms, n_bins=n_bins, log_bins=log_scale)
    # Normalize counts to highest bin 
    counts1_norm = counts1 / counts1.sum()
    counts2_norm = counts2 / counts2.sum()
    
    plot_hist_comparison(ax, counts1_norm, counts2_norm, bin_centers_ms, edges_ms, 
                         label1, label2, log_scale, colours)
    ax.set_xlim([1, max_isi_ms])
    ax.set_ylabel('Normalized\nspike count')
    

def plot_hist_comparison(ax, counts1, counts2, bin_centers, edges, 
                         label1, label2, 
                         log_scale=True,
                         colours=['steelblue', 'coral'],
                         alpha=0.5):

    # Compute bin widths (which match the axis scale)
    bin_widths = np.diff(edges)
    
    # Apply styling
    apply_axis_style(ax, offset=4)
    
    # Plot both with variable bin widths and transparency for overlay
    ax.bar(bin_centers, counts1, width=bin_widths, align='center', 
           edgecolor='black', linewidth=0.5, alpha=alpha, label=label1, color=colours[0])
    ax.bar(bin_centers, counts2, width=bin_widths, align='center', 
           edgecolor='black', linewidth=0.5, alpha=alpha, label=label2, color=colours[1])
    
    # Set scale and formatting
    if log_scale:
        ax.set_xscale('log')
        # Format x-axis to show integer values (1, 10, 100) instead of 10^x
        from matplotlib.ticker import FuncFormatter
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, p: f'{int(x)}'))
    
    ax.set_xlabel('Interspike interval (ms)')
    #ax.set_ylim([0, 1.05])
    ax.legend(loc='lower left', fontsize=8)

