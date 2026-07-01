import numpy as np


def detect_bursts(spike_times, isi_threshold=0.010, min_spikes=2):
    """
    Detects bursts when inter-spike interval lower than isi_threshold (in s) and at least min_spikes in the burst.
    Returns a list of arrays, each array containing the spike index of a detected burst.
    """
    res = []
    if len(spike_times) < min_spikes:
        return res

    isis = np.diff(spike_times)
    
    # Boolean mask: True where the interval is within the burst threshold
    is_burst_interval = (isis <= isi_threshold) & (isis > 0)
    
    if not np.any(is_burst_interval):
        return res

    # Identify indices where a burst starts or ends
    # We find transitions in the boolean mask
    diff_mask = np.diff(is_burst_interval.astype(int))
    starts = np.where(diff_mask == 1)[0] + 1
    ends = np.where(diff_mask == -1)[0] + 1

    # Handle edge cases (if the trace starts or ends inside a burst)
    if is_burst_interval[0]:
        starts = np.insert(starts, 0, 0)
    if is_burst_interval[-1]:
        ends = np.append(ends, len(isis))

    # Filter by min_spikes and extract spike times
    res = [range(s,e+1) for s, e in zip(starts, ends) if (e - s + 1) >= min_spikes]
    
    return res


def get_preburst_isi(spike_times, burst_array, shift=-1):
    """
    Returns an array of ISIs for spikes that preceed the detected bursts
    """
    isis_before_burst = []
    for burst in burst_array:
        first_spike_idx = burst[0]
        if (first_spike_idx + shift) > 0:  # Ensure there's a spike before the shifted spike
            isi = spike_times[first_spike_idx + shift + 1] - spike_times[first_spike_idx + shift]
            if (isi > 0) and (isi < 0.75): # ignore ISIs across trials 
                isis_before_burst.append(isi)
    if len(isis_before_burst) == 0:
        isis_before_burst = [np.nan]

    return np.array(isis_before_burst)


def calculate_fsb(spike_times, burst_array):
    """
    Calculates the Fraction of Spikes in Bursts (FSB).
    Formula: (Total spikes within bursts) / (Total spikes recorded)
    """
    total_spikes = len(spike_times)
    if total_spikes == 0:
        return 0.0
    
    # Sum the number of spikes in each burst array
    burst_spike_count = sum([len(b) for b in burst_array])
    
    return burst_spike_count / total_spikes


import psth_utils
def calc_unit_trial_fsb(aligned_st, aligned_st_trial, units, unit_ntrials,
                   window_start=0.0, window_end=0.25):
    filtered_st, filtered_st_trial = psth_utils.filter_spike_time_window(
        aligned_st, aligned_st_trial, window_start=window_start, window_end=window_end)
    max_trials = np.max(unit_ntrials)
    nunit = len(units.index)
    unit_trial_fsb = np.zeros((nunit, max_trials), dtype=float) * np.nan
    for u in units.index:
        uidx = units.index.get_loc(u)
        untrials = unit_ntrials[uidx]
        if u not in filtered_st:
            continue
        
        utrial_st = filtered_st[u]
        ust_trial = np.array(filtered_st_trial[u]).astype(int)
        
        for i in range(untrials):
            left_spk_idx = np.searchsorted(ust_trial, i, side='left')
            right_spk_idx = np.searchsorted(ust_trial, i, side='right')
            spikes_in_window = utrial_st[left_spk_idx:right_spk_idx]
            if len(spikes_in_window) > 0:
                burst_array = detect_bursts(spikes_in_window)
                unit_trial_fsb[uidx, i] = calculate_fsb(spikes_in_window, burst_array)
    return unit_trial_fsb
