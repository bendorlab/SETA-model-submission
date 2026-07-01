import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

import bursts
import psth_utils
import stat_utils
import spiking_utils


def filter_st_by_behav(units, st_dict, st_trial_dict, 
                      behav_df, stim_ids_dict, behav_col_filter = "is_running"):
    filtered_st_dict = {}
    filtered_st_trial_dict = {}
    filtered_stim_ids_dict = {}
    for u in units.index:
        sess_id = units.loc[u].ecephys_session_id   

        ust_trial = st_trial_dict[u].astype(int)        
        sess_stim_id = np.array(stim_ids_dict[sess_id])
        
        # Filter stim ids
        stim_id_keys = [(x, sess_id) for x in sess_stim_id]
        is_stim_kept = behav_df.loc[stim_id_keys, behav_col_filter].values
        filtered_stim_ids_dict[sess_id] = sess_stim_id[is_stim_kept]

        # Filter st trial
        ust_stim_id = sess_stim_id[ust_trial]
        behav_stim_id_keys = [(x, sess_id) for x in ust_stim_id]
        is_st_kept = behav_df.loc[behav_stim_id_keys, behav_col_filter]
        filtered_ust_trial = ust_trial[is_st_kept]
        # Map trial index to new index in filtered stim_ids
        st_trial_mapping = np.cumsum(is_stim_kept) - 1
        filtered_st_trial_dict[u] = st_trial_mapping[filtered_ust_trial]

        # Filter spike times
        ust = np.array(st_dict[u])
        filtered_st_dict[u] = ust[is_st_kept]
    
    return filtered_st_dict, filtered_st_trial_dict, filtered_stim_ids_dict


def reindex_st_trial(units, st_trial_dict, stim_ids_dict):
    reindexed_st_trial_dict = {}

    for u in units.index:
        sess_id = units.loc[u].ecephys_session_id   
        
        # Translate trial to stim id                
        sess_stim_id = np.array(stim_ids_dict[sess_id])
        new_ordinal_map = {x:i for i, x in enumerate(sess_stim_id)}
        ust_trial = st_trial_dict[u]
        reindexed_st_trial_dict[u] = new_ordinal_map[ust_trial]
    return reindexed_st_trial_dict


def read_units(input_dir, unit_areas):    
    unit_fpaths = [f for f in input_dir.glob("unit*.pkl")]
    all_units = pd.concat([pd.read_pickle(p) for p in unit_fpaths])
    return all_units[all_units['structure_acronym'].isin(unit_areas)]

def merge_unit_dicts(dicts, units=None):
    merge = {}
    for d in dicts:
        if units is not None:
            d_sub = {k: v for k, v in d.items() if k in units.index}
        else:
            d_sub = d
        for k in d_sub.keys():
            if k in merge:
                merge[k] = np.concatenate([merge[k], d_sub[k]])
            else:
                merge[k] = d_sub[k]
        #merge = merge | d_sub
    return merge


def filter_exp_spiking(units, aligned_st_dict, aligned_trial_dict, exp_name):
    exp_st_dict = merge_unit_dicts([d[exp_name] for d in aligned_st_dict], units)
    exp_st_trial_dict = merge_unit_dicts([d[exp_name] for d in aligned_trial_dict], units)
    return exp_st_dict, exp_st_trial_dict

def fsb_from_spikes(spike_times, spiking_units):
        burst_dict = {u: bursts.detect_bursts(spike_times[u]) for u in spiking_units.index}
        return {u: bursts.calculate_fsb(spike_times[u], burst_dict[u]) for u in spiking_units.index}


def get_spike_latency_per_trial(st, trial_no, ntrials):
    if len(st) == 0:
        return np.array([])
    trial_no = np.asarray(trial_no).astype(int) - 1  # make zero indexed
    trial_latency = np.zeros(ntrials) + np.nan
    for first_spike_latency, first_spike_trial in zip(st, trial_no):
        if first_spike_trial < 0:
            continue
        this_latency = trial_latency[first_spike_trial]
        if np.isnan(this_latency) or first_spike_latency < this_latency:
            trial_latency[first_spike_trial] = first_spike_latency
    return trial_latency


def fsb_and_latency_from_spikes(spike_times, spike_trial, units, unit_ntrials, latency_quantile=0.25):
    fsb = {}
    latency = {}
    pct_trials_with_burst = {}

    for i, u in enumerate(units.index):
        st = np.array(spike_times[u])
        st_trial = np.array(spike_trial[u]).astype(int)

        if len(st) == 0:
            fsb[u] = 0
            latency[u] = np.nan
            continue

        # Add trial no to spike time to avoid cross-trial bursts)
        bursts_u = bursts.detect_bursts(st + st_trial)

        fsb[u] = bursts.calculate_fsb(st, bursts_u)
        latency[u] = np.nan
        pct_trials_with_burst[u] = np.nan

        b_snd_idx = [b[1] for b in bursts_u]
        b_snd_ts = st[b_snd_idx]
        b_trials = st_trial[b_snd_idx]
    
        ntrials = unit_ntrials[i]
        if (ntrials == 0) or (len(b_snd_ts) == 0):
            continue

        trial_latency = get_spike_latency_per_trial(b_snd_ts, b_trials, ntrials)

        #latency[u] = np.nanmean(trial_latency)
        latency[u] = stat_utils.calc_latency_quartile(trial_latency, quartile=latency_quantile, fill_value=10)
        pct_trials_with_burst[u] = np.mean(~np.isnan(trial_latency)) * 100

    return fsb, latency, pct_trials_with_burst


def add_burstiness_metrics(units, spiking_df, rep_st, rep_st_trial, metric_infix, 
                           unit_ntrials,
                           filter_spikes=True, 
                           window_start=0.0, stim_duration=0.25):
    if filter_spikes:
        filtered_st, filtered_st_trial = psth_utils.filter_spike_time_window(
            rep_st, rep_st_trial, window_start=window_start, window_end=stim_duration+window_start)
    else:
        filtered_st = rep_st
        filtered_st_trial = rep_st_trial
    fsb_dict, latency_dict, pct_with_burst_dict = fsb_and_latency_from_spikes(
        filtered_st, filtered_st_trial, units, unit_ntrials)
    fr_dict = spiking_utils.calc_fr(units, filtered_st, filtered_st_trial, stim_duration)
    spiking_df[f"FR_{metric_infix}"] = spiking_df.index.map(fr_dict)
    spiking_df[f"FSB_{metric_infix}"] = spiking_df.index.map(fsb_dict)
    spiking_df[f"burst_latency_{metric_infix}_25q"] = spiking_df.index.map(latency_dict)
    spiking_df[f"pct_{metric_infix}_with_burst"] = spiking_df.index.map(pct_with_burst_dict)
    return spiking_df
    


def analyse_units(units,  unit_ntrials,
                  omission_st, omission_st_trial,
                  postomission_st, postomission_st_trial,
                  preomission_st, preomission_st_trial):

    time_before_stim = 0.3
    time_post_stim = 0.5
    stim_duration = 0.25
    window_dur = time_before_stim + time_post_stim + stim_duration
    postomission_psth, post_time = psth_utils.psth_from_event_spikes(
        units.index, postomission_st, postomission_st_trial, time_before_stim, window_dur, unit_ntrials)

    resp_window_dur = 0.25
    pre_resp_window = (post_time <= 0) & (post_time > - resp_window_dur)
    is_resp_window = (post_time > 0) & (post_time <= resp_window_dur)

    postomission_pvalues, mresp_hz, mpre_hz = stat_utils.wilcox_comp_spikes(
        postomission_psth, pre_resp_window, is_resp_window)
    postomission_pvalues = pd.Series(postomission_pvalues, index=units.index, name="wilcoxon_p")
    mdiff = mresp_hz - mpre_hz

    resp_spikes = postomission_psth[:,is_resp_window,:].sum(axis=1)
    pct_stim_with_spike = 100 * np.sum(resp_spikes > 0, axis=1) / np.sum(~np.isnan(resp_spikes), axis=1)

    is_stim_responsive = [pval < 0.05 and d > 0 and trial_pct > 20 
                        for pval, d, trial_pct in zip(postomission_pvalues.values, mdiff, pct_stim_with_spike)]

    unit_metrics = units.copy()
    unit_metrics["is_stim_responsive"] = unit_metrics.index.map(
        pd.Series(is_stim_responsive, index=units.index, name="is_stim_responsive")
    )
    unit_metrics["stim_response_hz"] = mresp_hz


    filtered_after_omission_st, filtered_after_omission_st_trial = psth_utils.filter_spike_time_window(
        postomission_st, postomission_st_trial, stim_duration)

    filtered_omission_st, filtered_omission_st_trial = psth_utils.filter_spike_time_window(
        omission_st, omission_st_trial, stim_duration)

    filtered_preomission_st, filtered_preomission_st_trial = psth_utils.filter_spike_time_window(
        preomission_st, preomission_st_trial, stim_duration)
    unit_metrics = add_burstiness_metrics(units, unit_metrics, 
                                          filtered_preomission_st, 
                                          filtered_preomission_st_trial, 
                                          "preomission_stim", 
                                          unit_ntrials,
                                          filter_spikes=False)
    unit_metrics = add_burstiness_metrics(units, unit_metrics, 
                                          filtered_after_omission_st, 
                                          filtered_after_omission_st_trial, 
                                          "postomission_stim", 
                                          unit_ntrials,
                                          filter_spikes=False)
    unit_metrics = add_burstiness_metrics(units, unit_metrics, 
                                          filtered_omission_st, 
                                          filtered_omission_st_trial, 
                                          "omission", 
                                          unit_ntrials,
                                          filter_spikes=False)
    unit_metrics = add_burstiness_metrics(units, unit_metrics, 
                                          omission_st, 
                                          omission_st_trial, 
                                          "shifted_omission", 
                                          unit_ntrials,
                                          window_start=0.3,
                                          filter_spikes=True)

    return unit_metrics


def plot_burstiness_comparison(unit_metrics):
    xvar = "FSB_postomission_stim"
    #xvar = "FSB_spont"
    yvar = "FSB_omission"
    # %%
    layers = unit_metrics["cortical_layer"].unique()
    n_layers = len(layers)

    fig, axes = plt.subplots(
        n_layers, 2,
        figsize=(8, 3 * n_layers),
        sharex="col",
        sharey="row"
    )

    for i, layer in enumerate(layers):
        g = unit_metrics[(unit_metrics["cortical_layer"] == layer) 
                                & (unit_metrics["cell_type"] == "PYR")]

        axes[i, 0].hist(g[xvar].dropna(), bins=10, range=(0, 1))
        axes[i, 0].set_title(f"{layer} – {xvar}")
        axes[i, 0].set_ylabel("Count")

        axes[i, 1].hist(g[yvar].dropna(), bins=10, range=(0, 1))
        axes[i, 1].set_title(f"{layer} – {yvar}")

    axes[-1, 0].set_xlabel(xvar)
    axes[-1, 1].set_xlabel(yvar)

    plt.tight_layout()
    plt.show()

    # %%
    # Change in burstiness
    layers = unit_metrics[unit_metrics.cortical_layer > 1]["cortical_layer"].unique()
    layers = sorted(layers)
    n_layers = len(layers)

    fig_scatter, axes_scatter = plt.subplots(
        int(np.ceil(n_layers / 4)), 4,
        figsize=(8, 2.5),
        sharex="col",
        sharey="row",
    )

    fig_hist, axes_hist = plt.subplots(
        int(np.ceil(n_layers / 4)), 4,
        figsize=(8,  2),
        sharex="col",
        sharey="row",
    )

    # flatten axes for easy indexing
    axes_flat_scatter = axes_scatter.ravel()
    axes_flat_hist = axes_hist.ravel()

    for i, layer in enumerate(layers):
        g = unit_metrics[(unit_metrics["cortical_layer"] == layer) 
                                & (unit_metrics["cell_type"] == "PYR")]
        vals = g[xvar] - g[yvar]

        # Scatterplot
        ax = axes_flat_scatter[i]
        ax.scatter(g[xvar].values, g[yvar].values,
                    s=9, alpha=0.4)
        # identity line (slope = 1)
        ax.plot([0, 1], [0, 1], color='gray', linestyle='--')
        ax.set_title(f"Layer {layer}")
        ax.set_xlabel(xvar)
        ax.set_ylabel(yvar)
        ax.set_xlim([0,1])
        ax.set_ylim([0,1])

        # Histogram
        ax = axes_flat_hist[i]
        ax.axvline(x=0, color='gray', linestyle='--')
        ax.hist(vals.values, bins=10, range=(-1, 1))
        ax.set_title(f"Layer {layer}")
        ax.set_ylabel("#Cell")
        ax.set_xlabel(f"{xvar} - {yvar}")

    fig_scatter.tight_layout()
    fig_scatter.show()

    fig_hist.tight_layout()
    fig_hist.show()


def fsb_plot_for_units(ax, df_burstiness, plotted_unit_ids, fsb_cols, 
                       xlabel="Repetition", ylabel="FSB", ylim=[], col_labels={}):
    """
    Plot FSB values across repetitions for one or more units.
    
    Parameters
    ----------
    df_burstiness : pd.DataFrame
        DataFrame with units as index and FSB columns
    plotted_unit_ids : int or list
        Unit ID(s) to plot. Can be a single int or a list of unit IDs
    fsb_cols : list
        List of FSB column names (e.g., ['FSB_rep1', 'FSB_rep2', ...])
    xlabel : str
        Label for x-axis
    ylabel : str
        Label for y-axis
    ylim : list
        Y-axis limits [min, max]
    col_labels : dict
        Mapping of column names to display labels
    """
    # Ensure plotted_unit_ids is a list
    if not isinstance(plotted_unit_ids, list):
        plotted_unit_ids = [plotted_unit_ids]
    
    col_rename_f = lambda x : x.replace("FSB_", "").replace("rep", "").replace("FR_", " ").replace("_norm", " ")

    
    # Generate colors for different units
    color = '#666666'
    alpha = 1
    linewidth = 2
    if len(plotted_unit_ids) > 1:
        alpha = 0.3
        linewidth = 1
    
    # Plot each unit
    rep_labels = None
    for idx, unit_id in enumerate(plotted_unit_ids):
        if unit_id not in df_burstiness.index:
            print(f"Unit {unit_id} not found in dataframe")
            continue
        
        unit_row = df_burstiness.loc[unit_id]
        unit_layer = unit_row['cortical_layer']
        
        # Extract FSB values for this unit
        fsb_values = [unit_row[col] for col in fsb_cols]
        
        if rep_labels is None:
            rep_labels = [col_rename_f(col) for col in fsb_cols]
        
        # Plot FSB values as line with markers
        x_pos = np.arange(len(fsb_values))
        ax.plot(x_pos, fsb_values, '-', color=color, linewidth=linewidth, alpha=alpha,
                label=f"L{unit_layer} (Unit {unit_id})")
    
    # Set labels and formatting
    ax.set_xticks(x_pos)
    ax.set_xticklabels(rep_labels, rotation=0)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    
    if len(ylim) == 2:
        ax.set_ylim(ylim)
    
    #if len(plotted_unit_ids) > 1:
    #    ax.legend(fontsize='small')
    
    import plotting
    plotting.apply_axis_style(ax, offset=4)
    plotting.apply_bounded_axis_style(ax, x_bounds=(0.0, len(rep_labels)-1))


def fsb_plot_for_cols(plotted_df_burstiness, cols, xticks_rotation=0, 
                      xlabel="", ylabel="FSB", ylim=[], col_labels={}, 
                      layers = [2, 5], sharey=True):
    col_rename_f = lambda x : x.replace("FSB_", "").replace("rep", "").replace("FR_", " ").replace("_norm", " ")
    
    # Create label mapping: use col_labels if provided, otherwise use default transformation
    label_map = {col: col_labels.get(col, col_rename_f(col)) for col in cols}
    
    # Create mapping from transformed column names to desired labels
    label_by_transformed = {col_rename_f(col): label_map[col] for col in cols}
    
    df_long = (
        plotted_df_burstiness
        .loc[plotted_df_burstiness.cortical_layer.isin(layers), cols + ["cortical_layer"]]
        .rename(
            columns=col_rename_f
        )
        .melt(
            id_vars="cortical_layer",
            value_vars=[col_rename_f(x) for x in cols],
            var_name="Repetition",
            value_name="value"
        )
    )

    import plotting
    fig, axes = plotting.create_figure(1, len(layers), figsize=(len(layers) * 1.7, 1.6), sharey=sharey)
    if len(layers) == 1:
        axes = [axes]
    for ax, layer in zip(axes, layers):
        df_layer = df_long[df_long.cortical_layer == layer].copy()
        df_layer_clipped = df_layer
        yvar = "value"
        if len(ylim) == 2:
            df_layer_clipped["value_clipped"] = df_layer_clipped["value"].clip(ylim[0], ylim[1])
            yvar = "value_clipped"
        # Individual points
        sns.boxplot(
            data=df_layer_clipped,
            x="Repetition",
            y=yvar,
            color="#999999",
            width=0.6,
            linewidth=1.5,
            showfliers=False,
            boxprops=dict(edgecolor="white", linewidth=0),
            medianprops=dict(color="#333333", linewidth=2.5, zorder=10),
            ax=ax
        )

        ax.set_title(f"L{layer}")
        ax.set_xlabel(xlabel)
        ax.tick_params(axis="x", labelrotation=xticks_rotation)
        # Set custom x-tick labels if provided
        if col_labels:
            new_labels = [label_by_transformed.get(tick.get_text(), tick.get_text()) 
                          for tick in ax.get_xticklabels()]
            ax.set_xticklabels(new_labels)
        plotting.apply_axis_style(ax, offset=4)
        #plotting.apply_bounded_axis_style(ax, remove_spines=["bottom"])
        plotting.apply_bounded_axis_style(ax, x_bounds=(0.0, len(ax.get_xticklabels())-1))
        
        if len(ylim) == 2:
            ax.set_ylim(ylim)
        if not sharey:
            ax.set_ylabel('')

    axes[0].set_ylabel(ylabel)
    fig.tight_layout()


def show_fsb_stats(plotted_df_burstiness, layers=[2, 5]):
    def show_wilcox_fsb_comp(df):
        stat, p1, n1, mdiff1 = stat_utils.wilcox_compare_df_col(df, "FSB_preomission_stim", "FSB_postomission_stim")
        print(f"\tFSB preomission - postomission pval={p1:.3f}, n={n1}, mdiff={mdiff1:.3f}")

        stat, p2, n2, mdiff2 = stat_utils.wilcox_compare_df_col(df, "FSB_postomission_stim", "FSB_spont")
        print(f"\tFSB postomission - spont pval={p2:.3f}, n={n2}, mdiff={mdiff2:.3f}")
        
        stat, p3, n3, mdiff3 = stat_utils.wilcox_compare_df_col(df, "FSB_spont", "FSB_omission")
        print(f"\tFSB spont - omission pval={p3:.3f}, n={n3}, mdiff={mdiff3:.3f}")

    for layer in layers:
        print(f"L{layer}")
        show_wilcox_fsb_comp(plotted_df_burstiness[plotted_df_burstiness.cortical_layer==layer])
    

def show_lmer_stats_metric_pair(df, metric1, metric2=None, layers=[2, 5], 
                                group_col="cortical_layer", random_effect_col="ecephys_session_id",
                                plot_diagnostics=False, transform='sqrt'):
    """
    Test and display LMM statistics for the difference between two metrics.
    
    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe containing the metrics and grouping column
    metric1 : str
        First metric column name
    metric2 : str
        Second metric column name
    layers : list
        Values of group_col to test separately (default: [2, 5])
    group_col : str
        Column name for grouping (default: 'cortical_layer')
    random_effect_col : str
        Column name for random effects grouping (default: 'ecephys_session_id')
    plot_diagnostics : bool
        Whether to show diagnostic plots (default: False)
    transform : str or None
        Transformation to apply: None, 'boxcox', or 'sqrt' (default: 'boxcox')
    """
    df = df.copy()
    if metric2 is not None:
        diff_col = f"{metric1}_minus_{metric2}"
        df[diff_col] = df[metric1] - df[metric2]
    else:
        diff_col = metric1
    res_dict = {}

    for layer in layers:
        print(f"\n{'='*60}")
        print(f"{group_col.upper()} = {layer}".center(60))
        print(f"{'='*60}")
        layer_df = df[(df[group_col]==layer) & ~np.isnan(df[diff_col])]
        res = stat_utils.lmm_test_metric_vs_zero(
            layer_df, 
            f"{diff_col} ~ 1", 
            random_effect_col=random_effect_col, 
            plot_diagnostics=plot_diagnostics, 
            transform=transform)
        print(f"\tdiff_col:")
        print(f"\tt({res['df_resid']}) = {res['t_value']:.1f}, p = {res['p_value']:.3e},"+
               f" CI = [{res['ci_lower']:.3f}, {res['ci_upper']:.3f}]," + 
               f" n = {res['n_samples']} samples from n = {res['n_groups']} recordings," + 
               f" estimate = {res['estimate']:.3f}")
        res_dict[layer] = res
    return res_dict


def show_perm_stats_metric_pair(df, metric1, metric2, layers=[2, 5], 
                            group_col="cortical_layer", random_effect_col="ecephys_session_id"):
    df = df.copy()
    diff_col = f"{metric1}_minus_{metric2}"
    df[diff_col] = df[metric1] - df[metric2]
    
    for layer in layers:
        print(f"\n{'='*60}")
        print(f"{group_col.upper()} = {layer}".center(60))
        print(f"{'='*60}")
        layer_df = df[(df[group_col]==layer) & ~np.isnan(df[diff_col])]
        #res = stat_utils.test_metric_vs_zero_permutation(
        #    layer_df, 
        #    diff_col, 
        #    random_effect_col=random_effect_col)
        estimate, p_value, n_samples = stat_utils.paired_permutation_test(layer_df[metric2], layer_df[metric1], n_perm=10_000)
        print(f"\t{metric1} - {metric2}:")
        #print(f"\tp-value={res['p_value']:.3e}, n={res['n_samples']}, estimate={res['estimate']:.3f}")
        print(f"\tp-value={p_value:.3e}, n={n_samples}, estimate={estimate:.3f}")


