import numpy as np


def makePSTH(spikes, startTimes, windowDur, binSize):
    '''
    Convenience function to compute a peri-stimulus-time histogram
    (see section 7.2.2 here: https://neuronaldynamics.epfl.ch/online/Ch7.S2.html)
    INPUTS:
        spikes: spike times in seconds for one unit
        startTimes: trial start times in seconds; the first spike count 
            bin will be aligned to these times
        windowDur: trial duration in seconds
        binSize: size of spike count bins in seconds
    OUTPUTS:
        Tuple of (PSTH, bins), where:
            PSTH gives the trial-averaged spike rate for 
                each time bin aligned to the start times;
            bins are the bin edges as defined by numpy histogram
    '''
    bins = np.arange(0,windowDur+binSize,binSize)
    counts = np.zeros(bins.size-1)
    for start in startTimes:
        startInd = np.searchsorted(spikes, start)
        endInd = np.searchsorted(spikes, start+windowDur)
        counts = counts + np.histogram(spikes[startInd:endInd]-start, bins)[0]
    
    counts = counts/len(startTimes)
    return counts/binSize, bins[:-1]


def psth_from_event_spikes(ordered_unit_ids, aligned_spike_times, spike_time_trial, 
                           time_before, trial_duration, unit_ntrials = [],
                           bin_size=0.02, min_trials=1):
    nunits = len(ordered_unit_ids)
    if len(unit_ntrials) == 0:
        ntrial = int(np.max(
            [np.max(spike_time_trial[u], initial=min_trials) for u in spike_time_trial.keys()])) + 1
        unit_ntrials = [ntrial] * nunits
    else:
        ntrial = int(np.max(unit_ntrials))
    nbins = int(np.ceil(trial_duration/bin_size))

    window_spike_times, window_spike_trials = filter_spike_time_window(
        aligned_spike_times, spike_time_trial,
        window_end=trial_duration-time_before, window_start=-time_before)
    unit_array = np.zeros((nunits, nbins, ntrial), dtype=float) + np.nan

    # Loop through units and trials and store spike counts for every time bin
    for u_counter, u in enumerate(ordered_unit_ids):
        if u not in window_spike_times:
            continue

        unit_spike_times = np.array(window_spike_times[u])
        unit_spike_trial = np.array(window_spike_trials[u], dtype=int)
        
        spike_bin = np.int32((unit_spike_times + time_before) / bin_size)
        C = np.zeros((nbins, ntrial), dtype=float)
        np.add.at(C, (spike_bin, unit_spike_trial - 1), 1)
        untrial = unit_ntrials[u_counter]
        if untrial < ntrial:
            C[:, untrial:] = np.nan  # zero out trials beyond recorded number
        unit_array[u_counter, :, :] = C

    time_vector = np.arange(nbins)*bin_size - time_before
    return unit_array / bin_size, time_vector


def make_neuron_time_trials_array(units, spike_times, stim_table, 
                                   time_before, trial_duration,
                                   bin_size=0.02):
    '''
    Function to make a 3D array with dimensions [neurons, time bins, trials] to store
    the spike counts for stimulus presentation trials. 
    INPUTS:
        units: dataframe with unit info (same form as session.units table)
        stim_table: dataframe whose indices are trial ids and containing a
            'start_time' column indicating when each trial began
        time_before: seconds to take before each start_time in the stim_table
        trial_duration: total time in seconds to take for each trial
        bin_size: bin_size in seconds used to bin spike counts 
    OUTPUTS:
        unit_array: 3D array storing spike counts. The value in [i,j,k] 
            is the spike count for neuron i at time bin j in the kth trial.
        time_vector: vector storing the trial timestamps for the time bins
    '''
    # Get dimensions of output array
    neuron_number = len(units)
    trial_number = len(stim_table)
    num_time_bins = int(trial_duration/bin_size)
    
    # Initialize array
    unit_array = np.zeros((neuron_number, num_time_bins, trial_number))
    
    # Loop through units and trials and store spike counts for every time bin
    for u_counter, (iu, unit) in enumerate(units.iterrows()):
        
        # grab spike times for this unit
        unit_spike_times = spike_times[iu]
        
        # now loop through trials and make a PSTH for this unit for every trial
        for t_counter, (it, trial) in enumerate(stim_table.iterrows()):
            trial_start = trial.start_time - time_before
            unit_array[u_counter, :, t_counter] = makePSTH(unit_spike_times, 
                                                            [trial_start], 
                                                            trial_duration, 
                                                            binSize=bin_size)[0]
    
    # Make the time vector that will label the time axis
    time_vector = np.arange(num_time_bins)*bin_size - time_before
    
    return unit_array, time_vector


def find_trial_spike_latency(unit_array, time_vector, event_time = 0):
    nunits = unit_array.shape[0]
    ntrials = unit_array.shape[2]
    trial_latency = np.empty((nunits, ntrials))
    trial_latency[:] = np.nan
    event0_idx = np.where(time_vector > event_time)[0][0]
    for i in range(nunits):
        for j in range(ntrials):
            spikes = np.where(unit_array[i, time_vector > event_time, j] > 0)[0]
            if len(spikes) > 0:
                latency = time_vector[spikes[0] + event0_idx]
                trial_latency[i, j] = latency

    return trial_latency


def align_unit_spike_times_to_event(unit_spike_times, event_times, window_dur):
    aligned_spike_times = np.zeros_like(unit_spike_times) - 1
    event_index = np.zeros_like(unit_spike_times) - 1
    for ei, et in enumerate(event_times):
        start_ind = np.searchsorted(unit_spike_times, et)
        end_ind = np.searchsorted(unit_spike_times, et + window_dur)
        aligned_spike_times[start_ind:end_ind] = unit_spike_times[start_ind:end_ind] - et
        event_index[start_ind:end_ind] = [ei] * (end_ind - start_ind)
    return aligned_spike_times, event_index


def get_unit_event_spike_times(unit_spike_times, event_times, window_dur):
    event_spike_times, event_index = align_unit_spike_times_to_event(
        unit_spike_times, event_times, window_dur)
    is_event_spike = event_spike_times >= 0
    return event_spike_times[is_event_spike], event_index[is_event_spike]

def get_event_spike_times(spike_times, event_times, time_before_stim, window_dur):
    event_st = {}
    event_st_trial = {}
    for u in spike_times.keys():
        (st, trial_no) = get_unit_event_spike_times(
                spike_times[u], 
                event_times - time_before_stim, 
                window_dur)
        event_st[u] = st - time_before_stim
        event_st_trial[u] = trial_no
    return event_st, event_st_trial


def filter_spike_time_window(spike_times, spike_time_trial, window_end, window_start=0):
    filtered_st = {}
    filtered_st_trial = {}
    for u in spike_times.keys():
        ust_trial = spike_time_trial.get(u, [])
        if len(ust_trial) == 0:
            ust_trial = np.zeros(len(spike_times[u]), dtype=int)
        assert len(spike_times[u]) == len(ust_trial), \
            f"Length mismatch for unit {u}"

        is_included = [(x >= window_start) and (x < window_end) for x in spike_times[u]] 
        st = [x for x, keep in zip(spike_times[u], is_included) if keep] 
        st_trial = [x for x, keep in zip(ust_trial, is_included) if keep] 
        filtered_st[u] = st
        filtered_st_trial[u] = st_trial

    return filtered_st, filtered_st_trial

def filter_spike_time_window2(spike_times, window_end, window_start=0):
    return {u: [x for x in spike_times[u] if x >= window_start and x <= window_end] 
            for u in spike_times.keys()}

