# %%
import allensdk
from allensdk.brain_observatory.behavior.behavior_project_cache import VisualBehaviorNeuropixelsProjectCache

import gc
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pathlib import Path

import optotag
import psth_utils
import spiking_utils
import ccf_laminar_info

# %%
v1_acronym = "VIS"
#v1_acronym = "VISp"
#v1_acronym = "VISam"

experience_level = 'All'
#experience_level = 'Novel'
#experience_level = 'Familiar'

filter_active = False
# %%
cache_dir = Path("D:\\Prez\\dandi")
#output_dir = Path("D:\\Prez\\dandi") / experience_level / v1_acronym
cache = VisualBehaviorNeuropixelsProjectCache.from_s3_cache(cache_dir=cache_dir)


if not filter_active:
    output_dir = Path("D:\\Prez\\dandi") / "all" / experience_level / v1_acronym
else:
    output_dir = Path("D:\\Prez\\dandi") / "active" / experience_level / v1_acronym

output_dir.mkdir(parents=True, exist_ok=True)

# %%
ecephys_sessions_table = cache.get_ecephys_session_table()
if experience_level != 'All':
    familiar_sessions = ecephys_sessions_table[ecephys_sessions_table["experience_level"] == experience_level]
else:
    familiar_sessions = ecephys_sessions_table
familiar_sessions.index
familiar_sessions.head()


# %%
def load_session_data(ecephys_session):
    spike_times_all = ecephys_session.spike_times
    units = cache.get_unit_table()
    gunits = spiking_utils.apply_units_filter(units, spike_times_all)
    gunits = spiking_utils.classify_cell_type(gunits)

    spiking_v1_units = gunits[gunits["structure_acronym"].str.startswith(v1_acronym, na=False)]
    optotag.add_opto_celltype(spiking_v1_units, ecephys_session)
    spiking_v1_units_lamina = ccf_laminar_info.add_lamina_from_ccf(spiking_v1_units)

    # Keep only entries for units present in spiking_v1_units
    v1_spike_times = {k: v for k, v in spike_times_all.items() if k in spiking_v1_units.index}
    return spiking_v1_units_lamina, v1_spike_times


def check_is_same_image(active_stim, offset_stim_no, offset):
    return [
        (x < len(active_stim)) and 
        (active_stim['image_name'].values[x] == active_stim['image_name'].values[x - offset]) and
        (not active_stim['omitted'].values[x])
        for x in offset_stim_no
    ]


def key_stim_ids(sess_id, stim_ids):
    return [(x, sess_id) for x in stim_ids]


def align_st(ecephys_session, spike_times):
    sess_id = ecephys_session.metadata["ecephys_session_id"]
    stimulus_presentations = ecephys_session.stimulus_presentations
    active_stim = stimulus_presentations[stimulus_presentations.image_name.notna()]
    if filter_active:
        active_stim = stimulus_presentations[stimulus_presentations['active']]
    active_ommitted_stim = active_stim[active_stim.omitted]
    before_ommitted = active_stim[active_stim.index.isin(active_ommitted_stim.index - 1)]
    after_ommitted = active_stim[active_stim.index.isin(active_ommitted_stim.index + 1)]

    time_before_stim = 0.3
    time_post_stim = 0.5
    stim_duration = 0.25
    window_dur = time_before_stim + time_post_stim + stim_duration

    aligned_st = {}
    aligned_st_trial = {}
    aligned_stim_id = {}
    if active_stim.shape[0] < 1:
        return aligned_st, aligned_st_trial, aligned_stim_id

    aligned_st['omission'], aligned_st_trial['omission'] = psth_utils.get_event_spike_times(
        spike_times, active_ommitted_stim.start_time, time_before_stim, window_dur)
    aligned_stim_id['omission'] = key_stim_ids(sess_id, active_ommitted_stim.index)

    aligned_st['postomission'], aligned_st_trial['postomission'] = psth_utils.get_event_spike_times(
        spike_times, after_ommitted.start_time, time_before_stim, window_dur)
    aligned_stim_id['postomission'] = key_stim_ids(sess_id, after_ommitted.index)

    aligned_st['preomission'], aligned_st_trial['preomission'] = psth_utils.get_event_spike_times(
        spike_times, before_ommitted.start_time, time_before_stim, window_dur)
    aligned_stim_id['preomission'] = key_stim_ids(sess_id, before_ommitted.index)
    
    reps = [1, 2, 3, 4, 5, 10, 15, 20]
    stim_rep1_idx = np.where(active_stim.is_change.fillna(False))[0]
    for i in reps:
        rep_var = f"rep{i}"
        offset = i - 1
        stim_rep_this_idx = stim_rep1_idx + offset
        is_same_stim = check_is_same_image(active_stim, stim_rep_this_idx, offset)
        stim_rep_this_idx = stim_rep_this_idx[is_same_stim]

        stim_rep_this = active_stim.iloc[stim_rep_this_idx]
        aligned_st[rep_var], aligned_st_trial[rep_var] = psth_utils.get_event_spike_times(
            spike_times, stim_rep_this.start_time, time_before_stim, window_dur)
        aligned_stim_id[rep_var] = key_stim_ids(sess_id, stim_rep_this.index)

    # Spontaneous activity
    spont_stims = stimulus_presentations[stimulus_presentations.stimulus_name == "spontaneous"]
    spont_st = {}
    for i in range(spont_stims.shape[0]):
        partial_spont_st = psth_utils.filter_spike_time_window2(spike_times, 
                                            window_start=spont_stims.iloc[i].start_time,
                                            window_end=spont_stims.iloc[i].end_time)
        spont_st = {k: spont_st.get(k, []) + partial_spont_st.get(k, [])
            for k in set(spont_st) | set(partial_spont_st)}
    aligned_st['spont_st'] = spont_st

    return aligned_st, aligned_st_trial, aligned_stim_id


def calc_behav_df(ecephys_session):
    stimulus_presentations = ecephys_session.stimulus_presentations
    active_stim = stimulus_presentations
    if filter_active:
        active_stim = stimulus_presentations[stimulus_presentations['active']]
    # Summarise running per trial
    stim_duration = 0.25
    trial_running_summary = [{}] * active_stim.shape[0]
    running_speed = ecephys_session.raw_running_speed

    is_omission = stimulus_presentations.omitted.values.fillna(False)
    stim_change = np.array(stimulus_presentations.is_change.fillna(False).values)
    stim_change[np.where(is_omission)[0]] = False
    stim_change[0] = True
    stim_block = np.cumsum(stim_change.astype(int))
    image_block = np.zeros_like(stim_block)
    uimages = stimulus_presentations.image_name.unique()
    for uimage in uimages:
        is_this_image = stimulus_presentations.image_name == uimage
        this_image_changes = np.cumsum((is_this_image & stim_change).astype(int))
        image_block[is_this_image] = this_image_changes[is_this_image]
    omission_idx = np.where(is_omission > 0)[0]
    image_block[omission_idx] = image_block[omission_idx-1]

    for i, start_time in enumerate(active_stim.start_time):
        trial_start_idx = np.searchsorted(running_speed.timestamps, start_time)
        trial_end_idx = np.searchsorted(running_speed.timestamps, start_time + stim_duration)

        nfrom_change = i - np.where(stim_change[0:(i+1)] > 0)[0][-1]
        
        if (trial_end_idx - trial_start_idx) > 0:
            trial_speeds = running_speed.speed[trial_start_idx : trial_end_idx]
            trial_running_summary[i] = {
                'image_name': stimulus_presentations.image_name.values[i],
                'nfrom_change': nfrom_change,
                'stim_block': stim_block[i],
                'image_block': image_block[i],
                'is_omission': is_omission[i],
                'speed_avg': np.nanmean(trial_speeds),
                'speed_q25': np.quantile(trial_speeds, q=0.25),
                'speed_q75': np.quantile(trial_speeds, q=0.75)}
        else:
            trial_running_summary[i] = {
                'image_name': stimulus_presentations.image_name.values[i],
                'nfrom_change': nfrom_change,
                'stim_block': stim_block[i],
                'image_block': image_block[i],
                'is_omission': is_omission[i],
                'speed_avg': np.nan,
                'speed_q25': np.nan,
                'speed_q75': np.nan
            }

    trial_behav_summary = pd.DataFrame(trial_running_summary, index=active_stim.index)
    
    # Add licking performance 
    trials = ecephys_session.trials
    go_trials = trials[trials.go]

    is_hit_trial = np.zeros(active_stim.shape[0], dtype=bool)
    is_miss_trial = np.zeros(active_stim.shape[0], dtype=bool)
    stim_trial_idx = np.zeros(active_stim.shape[0])
    for trial_i in go_trials.index:
        fst_trial_stim = np.searchsorted(active_stim.start_time.values,
                                        go_trials.loc[trial_i].start_time)
        last_trial_stim = np.searchsorted(active_stim.end_time.values,
                                        go_trials.loc[trial_i].stop_time)
        stim_trial_idx[fst_trial_stim:last_trial_stim] = trial_i
        is_hit_trial[fst_trial_stim:last_trial_stim] = go_trials.loc[trial_i].hit
        is_miss_trial[fst_trial_stim:last_trial_stim] = go_trials.loc[trial_i].miss
    trial_behav_summary["is_go_trial"] = trial_behav_summary.index.map(
        pd.Series(is_hit_trial | is_miss_trial, index=trial_behav_summary.index, name="is_go_trial")
    )
    trial_behav_summary["is_hit_trial"] = trial_behav_summary.index.map(
        pd.Series(is_hit_trial, index=trial_behav_summary.index, name="is_hit_trial")
    )
    trial_behav_summary["is_miss_trial"] = trial_behav_summary.index.map(
        pd.Series(is_miss_trial, index=trial_behav_summary.index, name="is_miss_trial")
    )

    trial_behav_summary["is_active"] = active_stim.active
    trial_behav_summary["stimulus_name"] = active_stim.stimulus_name
    trial_behav_summary["start_time"] = active_stim.start_time
    trial_behav_summary["end_time"] = active_stim.end_time
    trial_behav_summary["sess_id"] = ecephys_session.metadata["ecephys_session_id"]
    trial_behav_summary = trial_behav_summary.set_index("sess_id", append=True)
    return trial_behav_summary


def run_for_sess(sess_id):
    ecephys_session = cache.get_ecephys_session(ecephys_session_id=sess_id)

    this_u, this_st = load_session_data(ecephys_session)
    print(f"Concatenating spike times and units")
    #assert st.keys().isdisjoint(this_st.keys()), "Dictionaries share keys"
    #untis = pd.concat([units, this_u])
    #st = st | this_st

    print(f"Aligning spike times")
    this_aligned_st, this_aligned_st_trial, this_stim_id = align_st(ecephys_session, this_st)
    print(f"Joining spike times")
    #aligned_st = aligned_st | this_aligned_st
    #aligned_st_trial = aligned_st_trial | this_aligned_st_trial

    np.savez(output_dir / f"st_{sess_id}.npz", data=this_st)
    #np.savez(output_dir / f"units_{sess_id}.npz", data=this_u)
    this_u.to_pickle(output_dir / f"units_{sess_id}.pkl")

    this_behav_df = calc_behav_df(ecephys_session)
    this_behav_df.to_pickle(output_dir / f"behav_{sess_id}.pkl")

    np.savez(output_dir / f"aligned_st_{sess_id}.npz", data=this_aligned_st)
    np.savez(output_dir / f"aligned_trial_{sess_id}.npz", data=this_aligned_st_trial)
    np.savez(output_dir / f"stim_id_{sess_id}.npz", data=this_stim_id)


sess_ids = familiar_sessions.index
for sess_id in sess_ids:
    print(f"Loading session {sess_id}")
    run_for_sess(sess_id)

    gc.collect()


# %%
#np.savez(output_dir / "st.npz", data=st)
#np.savez(output_dir / "units.npz", data=units)
#
#np.savez(output_dir / "aligned_st.npz", data=aligned_st)
#np.savez(output_dir / "aligned_st_trial.npz", data=aligned_st_trial)


