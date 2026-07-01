import numpy as np
from scipy.stats import ks_2samp
from scipy.stats import wilcoxon

def calculate_drift_corrected_cusum(spikes, bins, expected_per_bin):
    """
    Calculates deviation from expected spikes in the given bins
    """
    # Count spikes in bins
    counts, _ = np.histogram(spikes, bins=bins)
    # Subtract expected baseline and integrate
    return np.cumsum(counts - expected_per_bin)


def analyze_multitrial_cusum(spike_times, spike_trials, 
                             n_shuffles=500, dt_sec=0.001,
                             t_start = -0.3, t_end = 0.5):
    """
    
    """
    time_bins = np.arange(t_start, t_end + dt_sec, dt_sec)
    n_bins = len(time_bins) - 1
    
    # 1. Identify Trial Edges and Split
    change_indices = np.where(np.diff(spike_trials) != 0)[0] + 1
    spikes_by_trial = np.split(spike_times, change_indices)
    n_trials = spike_trials[-1]
    
    # 2. Global Baseline Parameters
    total_duration = n_trials * (t_end - t_start)
    global_rate = len(spike_times) / total_duration
    expected_per_bin = global_rate * dt_sec

    # 3. Extract ISI within trials 
    all_isis = np.concatenate([np.diff(s) for s in spikes_by_trial if len(s) > 1])
    
    # 4. Bootstrap to generate CUSUM for shuffled spikes that preserve ISI
    shuffled_cusums = np.zeros((n_shuffles, n_bins))
    for i in range(n_shuffles):
        # Generate surrogate spikes via ISI shuffling
        # take 2x ISIs to generate more spikes than neededm hisgoram will clip them
        sh_times = np.cumsum(np.random.choice(all_isis, size=int(global_rate * 2))) + t_start
        shuffled_cusums[i, :] = calculate_drift_corrected_cusum(sh_times, time_bins, expected_per_bin)
    
    lower_ci = np.percentile(shuffled_cusums, 5, axis=0)

    # 5. Find supression per trial
    trial_data = []
    for t_spikes in spikes_by_trial:
        cusum = calculate_drift_corrected_cusum(t_spikes, time_bins, expected_per_bin)
        
        # Determine suppression significance and timing
        is_suppressed = cusum < lower_ci
        onset = time_bins[np.where(is_suppressed)[0][0]] if np.any(is_suppressed) else None
        # Offset is the 'nadir' (maximum suppression)
        offset = time_bins[np.argmin(cusum)] if np.any(is_suppressed) else None
        
        trial_data.append({'cusum': cusum, 'onset': onset, 'offset': offset})
            
    return trial_data, time_bins[:-1], lower_ci


def get_spikes_in_range(spikes, t_start, t_end):
    """Helper to return spikes within a specific time window."""
    return spikes[(spikes >= t_start) & (spikes < t_end)]


def is_spike_in_range(spikes, t_start, t_end):
    return (spikes >= t_start) & (spikes < t_end)


def analyze_isi_shift_pooled(spike_times, spike_trials, 
                             t_start=-0.2, t_zero=0.0, t_end=0.2, t_posttrial_end=0.4,
                             max_isi=0.1, min_isis=5):
    """
    Quantifies suppression by pooling ISIs from all trials.
    
    Returns:
        (p_value, median_shift)
    """
    # 1. Identify Trial Edges and Split
    change_indices = np.where(np.diff(spike_trials) != 0)[0] + 1
    spikes_by_trial = np.split(spike_times, change_indices)
    
    baseline_isis = []
    test_isis = []

    if len(spike_times) < min_isis:
        return 1.0, None, test_isis, baseline_isis
        
    # 2. Collect Pooled ISIs using Helper
    ntrials = int(spike_trials[-1]) + 1
    baseline_spikes = np.zeros(ntrials, dtype=int)
    trial_spikes = np.zeros(ntrials, dtype=int)
    for t_i, t_spikes in enumerate(spikes_by_trial):
        if len(t_spikes) < 2:
            continue

        trial_isi = np.diff(t_spikes)
        isi_centre = t_spikes[:-1] + (trial_isi / 2)
        # Extract spikes for both windows
        is_baseline_isi = is_spike_in_range(isi_centre, t_start, t_zero)
        is_trial_isi = is_spike_in_range(isi_centre, t_zero, t_end)
        is_posttrial_isi = is_spike_in_range(isi_centre, t_end, t_posttrial_end)

        baseline_dur = (t_posttrial_end - t_end) + (t_zero - t_start)
        baseline_spikes[t_i] = (sum(is_baseline_isi) + sum(is_posttrial_isi)) / baseline_dur
        trial_spikes[t_i] = sum(is_trial_isi) / (t_end - t_zero)

        # Collect intervals
        if sum(is_baseline_isi) > 0:
            baseline_isis.extend(trial_isi[is_baseline_isi])
        if sum(is_posttrial_isi) > 0:
            baseline_isis.extend(trial_isi[is_posttrial_isi])
        if sum(is_trial_isi) > 0:
            test_isis.extend(trial_isi[is_trial_isi])

    baseline_isis = np.array(baseline_isis)
    baseline_isis = np.sort(baseline_isis[baseline_isis <= max_isi])
    test_isis = np.array(test_isis)
    test_isis = np.sort(test_isis[test_isis <= max_isi])
    
    # 3. Global Statistical Test
    if len(baseline_isis) < min_isis:
        p_value = 1.0
        median_shift = 1.0
    # If test pool is empty but baseline had activity, it's maximum suppression
    elif len(test_isis) < min_isis:
        p_value = 1.0
        #_, p_value = wilcoxon(baseline_spikes, trial_spikes)
        median_shift = max_isi
    else:
        _, p_value = ks_2samp(test_isis, baseline_isis, alternative='greater')
        median_shift = np.median(test_isis) - np.median(baseline_isis)

    return p_value, median_shift, test_isis, baseline_isis
