import numpy as np

from scipy.stats import zscore

def mod_idx(x,y):
    denom = (x+y)
    res = (x-y) / denom
    res.iloc[np.where(denom==0)[0]] = 0
    return res

def apply_units_filter(units, spike_times_all):
    filtered_units = units[
        (units.isi_violations<0.5) 
        & (units.amplitude_cutoff<0.1) 
        & (units.quality == "good")
        & (units.presence_ratio>0.9)
        & (units.snr > 1) 
        & (units.firing_rate>0.2)]
    return filtered_units[filtered_units.index.isin(spike_times_all.keys())]


def classify_cell_type(gunits):
    gunits["cell_type"] = np.nan
    is_pyr = (
        #(gunits["firing_rate"] < 10) &
        (gunits["waveform_duration"] >= 0.4)
    )
    gunits.loc[is_pyr, "cell_type"] = "PYR"
    gunits.loc[~is_pyr, "cell_type"] = "INT"
    return gunits


def calc_fr(units, st, st_trial, stim_duration):
    fr = {}
    for u in units.index:
        ust = st[u]
        nspikes = len(ust)
        if nspikes == 0:
            fr[u] = 0
            continue
        utrial = st_trial.get(u, [])
        if len(utrial) == 0:
            approxim_dur = (ust[-1] - [ust[0]])
            fr[u] = nspikes / approxim_dur[0]
        else:
            ntrials = max(utrial[-1], 1)
            fr[u] = nspikes / (ntrials * stim_duration)
    return fr


def calc_spont_fr(units, st, behav_df):    
    # Calculate session duration of spontaneous periods
    spont_behav_df = behav_df[behav_df.stimulus_name == 'spontaneous']
    spont_behav_df.reset_index(inplace=True)
    spont_behav_df["duration"] = spont_behav_df["end_time"] - spont_behav_df["start_time"] 
    sess_spont_duration = spont_behav_df.groupby('sess_id').agg({'duration': 'sum'})

    fr = {}
    for u in units.index:
        ust = st[u]
        nspikes = len(ust)
        if nspikes == 0:
            fr[u] = 0
            continue
        this_duration = sess_spont_duration.loc[units.loc[u, 'ecephys_session_id'], 'duration']
        fr[u] = nspikes / this_duration
    return fr


def zscore_3d(arr):
    # z-score of array of size (nunits, nbins, ntrial) across nbins and ntrials
    mean = np.nanmean(arr, axis=(1, 2), keepdims=True)
    std = np.nanstd(arr, axis=(1, 2), keepdims=True)

    # Z-score
    std[std < 1e-5] = np.inf # avoid division by zero
    return (arr - mean) / std


# For each recording calculate strength of the population firing in a given time bin as normalised by max.
def calc_trial_population_activity(zscore_psth, activity_window, units, 
                                   min_spiking_neurons=10, filtered_layer=-1,
                                   zscore_clipping=[-3,3]):
    "Returns mean activity session x cell_type x trial"
    ucell_types = units.cell_type.unique()
    usession = units.ecephys_session_id.unique()
    nts = zscore_psth.shape[1]
    ntrials = zscore_psth.shape[2]
    zscore_psth_clipped = np.clip(zscore_psth, a_min=zscore_clipping[0], a_max=zscore_clipping[1])
    pop_activity = np.zeros((len(usession), len(ucell_types), nts, ntrials), dtype=float) * np.nan
    for sess_i, sess_id in enumerate(usession):
        is_sess_unit = units.ecephys_session_id == sess_id
        if filtered_layer > 0:
            is_sess_unit = is_sess_unit & (units.cortical_layer == filtered_layer)

        for c_i, c in enumerate(ucell_types):
            is_unit_idx = is_sess_unit & (units.cell_type == c)
            ncell_type = np.sum(is_unit_idx)
            if ncell_type >= min_spiking_neurons:
                # Check if slice has valid data before computing mean
                data_slice = zscore_psth[is_unit_idx,:,:]
                if data_slice.size > 0 and np.any(~np.isnan(data_slice)):
                    cell_type_pop_activity = np.nanmean(data_slice, axis=0)
                else:
                    cell_type_pop_activity = np.zeros(data_slice.shape[1:]) * np.nan
                pop_activity[sess_i, c_i, :, :] = cell_type_pop_activity
            else:
                #print(f"Skipping population mean for sess {sess_id} {c}: {ncell_type} units")
                pass

    mpop_activity = np.zeros((len(usession), len(ucell_types), ntrials), dtype=float)
    for sess_i, sess_id in enumerate(usession):
        for c_i, c in enumerate(ucell_types):
            data_slice = pop_activity[sess_i, c_i, activity_window, :]
            # Check if slice is empty or all NaNs before computing mean
            if data_slice.size > 0 and np.any(~np.isnan(data_slice)):
                x = np.nanmean(data_slice, axis=0)
            else:
                x = np.zeros(data_slice.shape[1:]) * np.nan
            #x = np.nanmean(pop_activity[sess_i, c_i, activity_window, :], axis=0)
            #mpop_activity[sess_i, c_i, :] = zscore(x, nan_policy="omit")
            mpop_activity[sess_i, c_i, :] = x

    return mpop_activity

def calc_trial_pop_mean(unit_trial_vals, units, unit_ntrials,
                        min_spiking_neurons=10, filtered_layer=-1):
    "Returns mean activity session x cell_type x trial"
    ucell_types = units.cell_type.unique()
    usession = units.ecephys_session_id.unique()
    max_trials = np.max(unit_ntrials)
    trial_pop_mean = np.zeros((len(usession), len(ucell_types), max_trials), dtype=float) * np.nan
    for sess_i, sess_id in enumerate(usession):
        is_sess_unit = units.ecephys_session_id == sess_id
        if filtered_layer > 0:
            is_sess_unit = is_sess_unit & (units.cortical_layer == filtered_layer)

        for c_i, c in enumerate(ucell_types):
            is_unit_idx = is_sess_unit & (units.cell_type == c)
            ncell_type = np.sum(is_unit_idx)
            if ncell_type < min_spiking_neurons:
                continue
            
            avg_units = units.index[is_unit_idx].values
            uidxs = [units.index.get_loc(u) for u in avg_units]
            ntrials = unit_ntrials[uidxs].max()
            unit_trial_vals_subset = unit_trial_vals[is_unit_idx, :ntrials]
            cell_type_pop_activity = np.nanmean(unit_trial_vals_subset, axis=0)
            trial_pop_mean[sess_i, c_i, :ntrials] = cell_type_pop_activity
    return trial_pop_mean

def compute_isi_distribution(spike_times, bin_size=0.001, max_isi=0.1, n_bins=50, log_bins=False):
    """
    Compute ISIs distribution from spike times.
    
    Parameters
    ----------
    spike_times : array-like
        Spike times in seconds
    bin_size : float
        Minimum bin size in seconds (default: 0.001 = 1 ms)
    max_isi : float
        Maximum inter-spike interval in seconds (default: 0.1 = 100 ms)
    n_bins : int
        Number of bins (default: 50)
    log_bins : bool
        If True, use logarithmically-spaced bins. If False, use linear bins.
    
    Returns
    -------
    bin_centers : ndarray
        Bin centers in milliseconds
    counts : ndarray
        Spike count in each bin
    edges : ndarray
        Bin edges in milliseconds
    """
    spike_times = np.array(spike_times)
    
    spike_diffs = np.diff(spike_times)
    return compute_histogram(spike_diffs, bin_size, max_isi, n_bins, log_bins)


def compute_histogram(vals, bin_size=0.001, max_isi=0.1, n_bins=50, log_bins=False):
    
    # Create histogram with appropriate bin spacing
    if log_bins:
        # Log-spaced edges ensure bin widths increase exponentially/logarithmically
        bins = np.logspace(np.log10(bin_size), np.log10(max_isi), n_bins + 1)
        # Compute bin centers using geometric mean (appropriate for log-scale data)
        bin_centers = np.sqrt(bins[:-1] * bins[1:])
    else:
        # Linear-spaced edges for linear scale
        bins = np.linspace(bin_size, max_isi, n_bins + 1)
        # Compute bin centers using arithmetic mean
        bin_centers = (bins[:-1] + bins[1:]) / 2
    
    counts, edges = np.histogram(vals, bins=bins)
    
    # Convert to milliseconds
    bin_centers_ms = bin_centers
    edges_ms = edges
    
    return bin_centers_ms, counts, edges_ms

