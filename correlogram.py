import numpy as np


def calc_acg(spike_times, max_lag_s=0.2, bin_size_s=0.002):
    spike_times = np.asarray(spike_times)
    bins = np.arange(-max_lag_s, max_lag_s + bin_size_s, bin_size_s)
    counts = np.zeros(len(bins) - 1)

    for i, t in enumerate(spike_times):
        dt = spike_times[i + 1:] - t
        dt = dt[dt <= max_lag_s]

        counts[len(counts)//2:] += np.histogram(
            dt,
            bins=bins[len(bins)//2:]
        )[0]

    # Mirror positive lags to negative
    counts = counts + counts[::-1]
    lags = (bins[:-1] + bins[1:]) / 2
    return counts, lags



def calc_acg_power(acg, bin_size_s, freq_band=(30, 80)):
    """
    Compute gamma-band power from an autocorrelogram.

    Parameters
    ----------
    lags : ndarray
        Lag values (seconds).
    acg : ndarray
        Autocorrelogram counts.
    gamma_band : tuple
        (low_freq, high_freq) in Hz.

    Returns
    -------
    gamma_power : float
        Integrated gamma-band power.
    freqs : ndarray
        Frequency axis.
    power : ndarray
        Power spectrum of the ACG.
    """
    # Bin size from lags

    # Zero zero-lag bin
    acg = acg / np.nansum(acg)  # normalize
    acg[len(acg) // 2] = 0

    # FFT
    fft_vals = np.fft.rfft(acg - np.mean(acg))
    power = np.abs(fft_vals) ** 2

    # Frequency axis
    freqs = np.fft.rfftfreq(len(acg), d=bin_size_s)

    # Gamma band mask
    gamma_mask = (freqs >= freq_band[0]) & (freqs <= freq_band[1])

    # Integrate gamma power
    total_freq_power = np.trapz(power[gamma_mask], freqs[gamma_mask])

    return freqs, power, total_freq_power, 


def calc_acg_power2(acg, bin_size_s, freq_band=(30, 90)):
    # 3. Detect Gamma via FFT of the ACG
    # We remove the 0-lag bin and normalize
    acg_centered = acg - np.mean(acg)
    fft_vals = np.abs(np.fft.rfft(acg_centered))
    freqs = np.fft.rfftfreq(len(acg_centered), d=bin_size_s)
    
    # Filter for freq band (30-90 Hz)
    gamma_idx = (freqs >= freq_band[0]) & (freqs <= freq_band[1])
    gamma_power = np.max(fft_vals[gamma_idx]) if np.any(gamma_idx) else 0

    return freqs, fft_vals, gamma_power


def calc_correlogram(spike_times, spike_unit_indices, window_size, bin_size):
    """
    A very well optimized algorithm for the cross-correlation of
    spike trains, copied from the Phy package, written by Cyrille Rossant.

    Parameters
    ----------
    spike_times : np.ndarray
        An array of spike times (in samples, not seconds).
        This contains spikes from all units.
    spike_unit_indices : np.ndarray
        An array of labels indicating the unit of the corresponding
        spike in `spike_times`.
    window_size : int
        The window size over which to perform the cross-correlation, in samples
    bin_size : int
        The size of which to bin lags, in samples.

    Returns
    -------
    correlograms : np.array
        A (num_units, num_units, num_bins) array of correlograms
        between all units at each lag time bin.

    Notes
    -----
    For all spikes, time difference between this spike and
    every other spike within the window is directly computed
    and stored as a count in the relevant lag time bin.

    Initially, the spike_times array is shifted by 1 position, and the difference
    computed. This gives the time differences between the closest spikes
    (skipping the zero-lag case). Next, the differences between
    spikes times in samples are converted into units relative to
    bin_size ('binarized'). Spikes in which the binarized difference to
    their closest neighbouring spike is greater than half the bin-size are
    masked.

    Finally, the indices of the (num_units, num_units, num_bins) correlogram
    that need incrementing are done so with `ravel_multi_index()`. This repeats
    for all shifts along the spike_train until no spikes have a corresponding
    match within the window size.
    """
    num_bins, num_half_bins = _compute_num_bins(window_size, bin_size)
    num_units = len(np.unique(spike_unit_indices))

    correlograms = np.zeros((num_units, num_units, num_bins), dtype="int64")

    # At a given shift, the mask precises which spikes have matching spikes
    # within the correlogram time window.
    mask = np.ones_like(spike_times, dtype="bool")

    # The loop continues as long as there is at least one
    # spike with a matching spike.
    shift = 1
    while mask[:-shift].any():
        # Number of time samples between spike i and spike i+shift.
        spike_diff = spike_times[shift:] - spike_times[:-shift]

        for sign in (-1, 1):
            # Binarize the delays between spike i and spike i+shift for negative and positive
            # the operator // is np.floor_divide
            spike_diff_b = (spike_diff * sign) // bin_size

            # Spikes with no matching spikes are masked.
            if sign == -1:
                mask[:-shift][spike_diff_b < -num_half_bins] = False
            else:
                mask[:-shift][spike_diff_b >= num_half_bins] = False

            m = mask[:-shift]

            # Find the indices in the raveled correlograms array that need
            # to be incremented, taking into account the spike unit labels.
            if sign == 1:
                indices = np.ravel_multi_index(
                    (spike_unit_indices[+shift:][m], spike_unit_indices[:-shift][m], spike_diff_b[m] + num_half_bins),
                    correlograms.shape,
                )
            else:
                indices = np.ravel_multi_index(
                    (spike_unit_indices[:-shift][m], spike_unit_indices[+shift:][m], spike_diff_b[m] + num_half_bins),
                    correlograms.shape,
                )

            # Increment the matching spikes in the correlograms array.
            bbins = np.bincount(indices)
            correlograms.ravel()[: len(bbins)] += bbins

            if sign == 1:
                # For positive sign, the end bin is < num_half_bins (e.g.
                # bin = 29, num_half_bins = 30, will go to index 59 (i.e. the
                # last bin). For negative sign, the first bin is == num_half_bins
                # e.g. bin = -30, with num_half_bins = 30 will go to bin 0. Therefore
                # sign == 1 must mask spike_diff_b <= num_half_bins but sign == -1
                # must count all (possibly repeating across units) cases of
                # spike_diff_b == num_half_bins. So we turn it back on here
                # for the next loop that starts with the -1 case.
                mask[:-shift][spike_diff_b == num_half_bins] = True

        shift += 1

    return correlograms


def _compute_num_bins(window_size, bin_size):
    """
    Internal function to compute number of bins, expects
    window_size and bin_size are already divisible. These are
    typically generated in `_make_bins()`.

    Returns
    -------
    num_bins : int
        The total number of bins to span the window, in samples
    half_num_bins : int
        Half the number of bins. The bins are an equal number
        of bins that look forward and backwards from zero, e.g.
        [..., -10 to -5, -5 to 0, 0 to 5, 5 to 10, ...]

    """
    num_half_bins = int(window_size // bin_size)
    num_bins = int(2 * num_half_bins)

    return num_bins, num_half_bins