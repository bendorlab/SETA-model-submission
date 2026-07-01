import numpy as np
import matplotlib.pyplot as plt

import psth_utils


def find_optotagged_units(spiking_v1_units, spike_times_all, opto_table,plot_fig=False):
    '''
    Function to identify optotagged units based on their responses to laser stimulation.
    INPUTS:
        spiking_v1_units: DataFrame of units in V1 that have spike times
        spike_times_all: Dictionary of spike times for all units
        opto_table: DataFrame containing optotagging trial information
    OUTPUTS:
        cre_pos_unit_ids: DataFrame of units identified as optotagged
    '''

    time_before_laser = 0.1
    trial_duration = time_before_laser + 0.1
    bin_size = 0.001

    opto_array, time_array = psth_utils.make_neuron_time_trials_array(
        spiking_v1_units, spike_times_all, opto_table, 
        time_before_laser, trial_duration, bin_size)

    #Grab the short pulse + high power trials
    duration = opto_table.duration.min()
    level = opto_table.level.max()

    #Find the indicies of trials with this duration and level
    sel_trials=((opto_table['duration']==duration)&(opto_table['level']==level)).values

    #Average over these selected trials
    mean_opto_responses=np.nanmean(opto_array[:,:,sel_trials],2)

    # slice our data array to take the baseline period (before the laser turns on)
    baseline_time_idx = (time_array>=-0.010)&(time_array<-0.002)

    # then average over this time window in the mean_opto_responses to get the baseline rate for each unit
    baseline_rate = np.mean(mean_opto_responses[:,baseline_time_idx],1)
    baseline_std = np.std(mean_opto_responses[:,baseline_time_idx],1)

    # do the same for the period when the laser was on to get the evoked rate for each unit
    # hint: between 1ms and 9ms after the onset of the laser

    evoked_rate_idx = (time_array>=0.001)&(time_array<0.009)
    evoked_rate = np.mean(mean_opto_responses[:,evoked_rate_idx],1)
    evoked_zscore = (evoked_rate - baseline_rate) / baseline_std

    # set optotagging criteria
    increase_in_FR = 5 # multiple increase over baseline rate
    min_evoked_rate = 50 # Hz
    min_evoked_zscore = 2

    if plot_fig:
        fig,ax=plt.subplots(1,1,figsize=(5,5))

        ax.scatter(baseline_rate, evoked_rate, s=3)

        axis_limit = 250
        ax.plot([0,axis_limit],[0,axis_limit], ':k')
        ax.plot([0,axis_limit],[0,axis_limit*increase_in_FR], ':r')
        ax.axhline(min_evoked_rate,color='b',linestyle=':')
        ax.set_xlim([0,axis_limit])
        ax.set_ylim([0,axis_limit])

        ax.set_xlabel('Baseline rate (Hz)')
        ax.set_ylabel('Evoked rate (Hz)')

        fig.tight_layout()
    


    #cre_pos_idx = (evoked_rate > min_evoked_rate) & ((evoked_rate / (baseline_rate + 1)) > increase_in_FR) 
    cre_pos_idx = (evoked_rate > min_evoked_rate) & (evoked_zscore > min_evoked_zscore) 
    # add 1 to prevent divide-by-zero errors
    cre_pos_unit_ids = spiking_v1_units[cre_pos_idx==True].index
    return cre_pos_unit_ids


def add_opto_celltype(spiking_v1_units, ecephys_session):
    opto_table = ecephys_session.optotagging_table
    opto_celltype = np.nan
    if 'Vip' in ecephys_session.metadata['full_genotype']:
        opto_celltype = 'Vip'
    elif 'Sst' in ecephys_session.metadata['full_genotype']:
        opto_celltype = 'Sst'
    elif 'Pvalb' in ecephys_session.metadata['full_genotype']:
        opto_celltype = 'Pv'

    cre_pos_unit_ids = find_optotagged_units(spiking_v1_units, ecephys_session.spike_times, 
                                             opto_table, plot_fig=False)
    spiking_v1_units.loc[cre_pos_unit_ids, "cell_type"] = opto_celltype
    return spiking_v1_units
