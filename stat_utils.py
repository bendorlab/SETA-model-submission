import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from scipy import stats
from scipy.stats import false_discovery_control, fisher_exact, wilcoxon
from scipy.stats import t as t_dist

bin_size = 0.02


def plot_lmm_diagnostics(result, y_values, y_col, transform=None, y_transformed=None):
    """
    Plot diagnostic plots for a fitted linear mixed effects model.
    
    Creates a 2x2 subplot figure showing:
    1. Original data distribution (top-left)
    2. Transformed data distribution (top-right)
    3. Q-Q plot of residuals (bottom-left)
    4. Residuals vs Fitted values (bottom-right)
    
    Parameters
    ----------
    result : statsmodels MixedLMResults
        Fitted mixed-effects model result from smf.mixedlm().fit()
    y_values : array
        Original (untransformed) data values
    y_col : str
        Name of the outcome variable (for axis labels)
    transform : str or None
        Transformation applied ('sqrt' or None). Used to label the transformed plot axis.
    y_transformed : array, optional
        Transformed data values. If None, will be computed from y_values using the transform parameter.
    
    Returns
    -------
    None
        Displays the figure.
    """
    import matplotlib.pyplot as plt
    from scipy import stats as sp_stats
    
    # Compute transformed data if not provided
    if y_transformed is None:
        if transform == 'sqrt':
            y_transformed = np.sign(y_values) * np.sqrt(np.abs(y_values))
        else:
            y_transformed = y_values.copy()
    
    residuals = result.resid
    fitted = result.fittedvalues
    
    fig, axes = plt.subplots(2, 2, figsize=(8, 4))
    
    # Original data distribution
    axes[0, 0].hist(y_values, bins=30, edgecolor='black', alpha=0.7, color='lightcoral')
    axes[0, 0].set_xlabel(f'{y_col}')
    axes[0, 0].set_ylabel('Frequency')
    axes[0, 0].set_title('Original Data Distribution')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Transformed data distribution
    axes[0, 1].hist(y_transformed, bins=30, edgecolor='black', alpha=0.7, color='lightblue')
    if transform == 'sqrt':
        xlabel = 'Signed sqrt(|x|)'
    else:
        xlabel = 'Data (no transform)'
    axes[0, 1].set_xlabel(xlabel)
    axes[0, 1].set_ylabel('Frequency')
    axes[0, 1].set_title('Transformed Data Distribution')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Q-Q plot for normality of residuals
    sp_stats.probplot(residuals, dist="norm", plot=axes[1, 0])
    axes[1, 0].set_title('Q-Q Plot (Residuals vs Normal)')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Residuals vs Fitted values
    axes[1, 1].scatter(fitted, residuals, alpha=0.5)
    axes[1, 1].axhline(y=0, color='r', linestyle='--', linewidth=2)
    axes[1, 1].set_xlabel('Fitted Values')
    axes[1, 1].set_ylabel('Residuals')
    axes[1, 1].set_title('Residuals vs Fitted Values')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()


def extract_effect_ci_from_lmm(result, effect_name, ci=0.95):
    """
    Extract fixed effect estimate, standard error, t-value, p-value, and confidence interval
    from a fitted mixedlm result object.
    
    Parametrized by effect name to work with any fixed effect (e.g., intercept or slope).
    
    Parameters
    ----------
    result : statsmodels MixedLMResults
        Fitted mixed-effects model result from smf.mixedlm().fit()
    effect_name : str
        Name of the fixed effect to extract (e.g., 'Intercept', 'Condition', or index position)
    ci : float
        Confidence level (default: 0.95 for 95% CI)
    
    Returns
    -------
    dict with keys:
        'estimate' : float
            Fixed effect estimate (on the scale of the model fit)
        'se' : float
            Standard error of the estimate
        't_value' : float
            t-statistic for test against zero
        'p_value' : float
            Two-sided p-value
        'ci_lower' : float
            Lower confidence interval bound
        'ci_upper' : float
            Upper confidence interval bound
        'df_resid' : int
            Residual degrees of freedom
    """
    estimate = result.fe_params[effect_name]
    se = result.bse[effect_name]
    t_value = result.tvalues[effect_name]
    p_value = result.pvalues[effect_name]
    df_resid = int(result.df_resid)
    
    # Calculate confidence interval using t-distribution
    alpha = 1 - ci
    t_critical = t_dist.ppf(1 - alpha/2, df_resid)
    ci_lower = estimate - t_critical * se
    ci_upper = estimate + t_critical * se
    
    return {
        'estimate': estimate,
        'se': se,
        't_value': t_value,
        'p_value': p_value,
        'ci_lower': ci_lower,
        'ci_upper': ci_upper,
        'df_resid': df_resid
    }


def wilcox_comp_spikes(psth, pre_window, stim_window):
    resp_spikes = psth[:,stim_window,:].sum(axis=1) * bin_size
    pre_spikes = psth[:,pre_window,:].sum(axis=1) * bin_size

    # pre_spikes, resp_spikes shape: (n_units, n_trials)
    assert pre_spikes.shape == resp_spikes.shape
    #mdiff = np.mean(resp_spikes - pre_spikes, axis=1)
    mresp = np.nanmean(resp_spikes, axis=1)
    mpre = np.nanmean(pre_spikes, axis=1)

    n_units = psth.shape[0]
    p_values = np.full(n_units, np.nan)

    for i in range(n_units):
        a = np.asarray(pre_spikes[i, :])
        b = np.asarray(resp_spikes[i, :])
        not_nan = ~np.isnan(a) & ~np.isnan(b)
        try:
            _, p = wilcoxon(a[not_nan], b[not_nan])
        except Exception:
            p = np.nan
        p_values[i] = p

    return p_values, mresp, mpre


def compare_columns_wilcoxon(df, col1, col2, group_by_cols=["cortical_layer", "cell_type"]):
    """
    Compare two columns using Wilcoxon signed-rank test for each group.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    col1 : str
        First column name for comparison
    col2 : str
        Second column name for comparison
    group_by_cols : list
        Columns to group by (default: ["cortical_layer", "cell_type"])
    
    Returns:
    --------
    pd.DataFrame
        Results with Benjamini-Hochberg corrected p-values
    """
    # Group and perform tests
    groups = df.groupby(group_by_cols)
    wilcoxon_results = []
    
    for group_vals, group_data in groups:
        # Handle single or multiple grouping columns
        if len(group_by_cols) == 1:
            group_dict = {group_by_cols[0]: group_vals}
        else:
            group_dict = {col: val for col, val in zip(group_by_cols, group_vals)}
        
        # Remove NaN values for comparison
        valid_mask = group_data[col1].notna() & group_data[col2].notna()
        vals1 = np.array(group_data.loc[valid_mask, col1].values).astype(float)
        vals2 = np.array(group_data.loc[valid_mask, col2].values).astype(float)
        
        if len(vals1) > 0:
            try:
                statistic, pvalue = stats.wilcoxon(vals1, vals2)
            except:
                statistic = np.nan
                pvalue = 1.0
            result = {
                "ncomp": len(vals1),
                #"ninvalid": sum(~valid_mask),
                #"wilcoxon_statistic": statistic,
                "pvalue": pvalue,
                f"mean_{col1}": np.nanmean(group_data[col1].values),
                f"mean_{col2}": np.nanmean(group_data[col2].values),
                #f"med_{col1}_minus_{col2}": np.median(vals1 - vals2),
                #f"mean_{col1}_minus_{col2}": np.mean(vals1 - vals2)
            }
            result.update(group_dict)
            wilcoxon_results.append(result)
    
    wilcoxon_df = pd.DataFrame(wilcoxon_results)
    
    # Apply Benjamini-Hochberg correction
    wilcoxon_df["pvalue_corr"] = false_discovery_control(wilcoxon_df["pvalue"].values, method='bh')
    
    # Reorder columns: grouping columns first, then results
    cols = group_by_cols + [col for col in wilcoxon_df.columns if col not in group_by_cols]
    wilcoxon_df = wilcoxon_df[cols]
    wilcoxon_df = wilcoxon_df.set_index(group_by_cols)
    
    return wilcoxon_df


def wilcox_compare_df_col(df, metric1, metric2):
    x = df[metric1]
    y = df[metric2]
    mask = ~x.isna() & ~y.isna()
    x = x[mask].values
    y = y[mask].values
    stat, p = wilcoxon(x, y)

    med_diff = np.median(x-y)
    return stat, p, len(x), med_diff


def lmm_test_metric_vs_zero(df, lmer_formula, random_effect_col = "ecephys_session_id", 
                            plot_diagnostics=False, transform=None, ci=0.95):
    """
    Test whether a metric is statistically different from zero using linear mixed effects model
    with optional transformation for robustness to non-normality.
    
    Can apply no transformation or signed square root transformation to normalize residuals,
    fits mixed-effects model with random intercepts by group, and reports back-transformed 
    results in original scale with confidence intervals.
    
    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe
    lmer_formula : str
        LMER formula specifying the model (e.g., "metric_col ~ 1 + (1 | random_effect_col)")
    random_effect_col : str
        Column name for grouping variable (e.g., 'session_id'). Random intercepts
        are fitted for each group to account for within-group correlation.
    plot_diagnostics : bool
        If True, display diagnostic plots (Before/After transformation) (default: False)
    transform : str or None
        Transformation to apply: None (no transform) or 'sqrt' (signed sqrt).
        Default: None (no transformation)
    ci : float
        Confidence level for CI (default: 0.95 for 95% CI)
    
    Returns
    -------
    dict with keys:
        'estimate' : float
            Estimated mean value in ORIGINAL SCALE (back-transformed if applicable)
        'estimate_transformed_scale' : float
            Estimate on transformed scale (or original if no transform)
        'ci_lower' : float
            Lower confidence interval bound (ORIGINAL SCALE, back-transformed if applicable)
        'ci_upper' : float
            Upper confidence interval bound (ORIGINAL SCALE, back-transformed if applicable)
        'ci_lower_transformed_scale' : float
            Lower CI bound on transformed scale
        'ci_upper_transformed_scale' : float
            Upper CI bound on transformed scale
        'ci_level' : float
            Confidence level used (e.g., 0.95)
        'se' : float
            Standard error (on transformed scale or original)
        't_value' : float
            t-statistic
        'p_value' : float
            Two-sided p-value for test against zero
        'n_samples' : int
            Number of valid samples used
        'n_groups' : int
            Number of groups
        'df_resid' : int
            Residual degrees of freedom
        'transform' : str
            Transformation method applied
        'interpretation' : str
            Guidance on interpreting results
    """
    import statsmodels.formula.api as smf
    
    if transform not in [None, 'sqrt']:
        raise ValueError(f"transform must be None or 'sqrt', got {transform}")
    
    # Extract metric column name from formula
    y_col = lmer_formula.split('~')[0].strip()
    
    # Get the data and remove NaNs
    df_clean = df[[y_col, random_effect_col]].dropna().copy()
    y_values = df_clean[y_col].values
    
    # Apply transformation if specified
    y_transformed = y_values.copy()
    transform_info = ""
    
    if transform == 'sqrt':
        # Signed square root: sign(x) * sqrt(|x|)
        y_transformed = np.sign(y_values) * np.sqrt(np.abs(y_values))
        transform_info = "Signed square root: sign(x) * sqrt(|x|)"
    
    else:  # transform is None
        transform_info = "No transformation"
    
    df_clean[f'{y_col}_transformed'] = y_transformed
    
    # Fit LMM on (transformed or original) data
    formula_transformed = lmer_formula.replace(y_col, f'{y_col}_transformed')
    model = smf.mixedlm(formula_transformed, df_clean, groups=df_clean[random_effect_col])
    result = model.fit(reml=False)
    
    # Extract results on transformed scale using helper function
    intercept_row = result.fe_params.index[0]
    effect_results = extract_effect_ci_from_lmm(result, intercept_row, ci=ci)
    
    estimate_transformed = effect_results['estimate']
    se = effect_results['se']
    t_value = effect_results['t_value']
    p_value = effect_results['p_value']
    df_resid = effect_results['df_resid']
    ci_lower_transformed = effect_results['ci_lower']
    ci_upper_transformed = effect_results['ci_upper']
    
    # Back-transform the estimate and CI bounds if transformation was applied
    if transform == 'sqrt':
        # Inverse: original = sign(estimate) * estimate^2
        estimate_original = np.sign(estimate_transformed) * (estimate_transformed ** 2)
        ci_lower = np.sign(ci_lower_transformed) * (ci_lower_transformed ** 2)
        ci_upper = np.sign(ci_upper_transformed) * (ci_upper_transformed ** 2)
    else:
        estimate_original = estimate_transformed
        ci_lower = ci_lower_transformed
        ci_upper = ci_upper_transformed 
    n_samples = len(df_clean)
    n_groups = df_clean[random_effect_col].nunique()
    
    interpretation = f"""
\tResult desc:
\t─────────────────────
\tTransformation: {transform_info}
\tEstimate (Original Scale): {estimate_original:.4f} [{ci_lower:.4f}, {ci_upper:.4f}]
\tEstimate (Transformed): {estimate_transformed:.4f} [{ci_lower_transformed:.4f}, {ci_upper_transformed:.4f}]
\tp-value: {p_value:.4f}, t-value: {t_value:.3f}
\tSamples: {n_samples}, Groups: {n_groups}, df: {df_resid}
\tCI: {ci*100:.0f}%
"""
    
    # Plot diagnostics if requested
    if plot_diagnostics:
        plot_lmm_diagnostics(result, y_values, y_col, transform, y_transformed)
    
    result_dict = {
        'estimate': estimate_original,
        'ci_lower': ci_lower,
        'ci_upper': ci_upper,
        'ci_level': ci,
        'estimate_transformed_scale': estimate_transformed,
        'ci_lower_transformed_scale': ci_lower_transformed,
        'ci_upper_transformed_scale': ci_upper_transformed,
        'se': se,
        't_value': t_value,
        'p_value': p_value,
        'n_samples': n_samples,
        'n_groups': n_groups,
        'df_resid': df_resid,
        'transform': transform
    }
    
    return result_dict


def permutation_test_during_vs_prepost(
    data,
    pre_idx,
    during_idx,
    post_idx,
    n_permutations=1000,
    seed=None
):
    """
    One-sided permutation (sign-flip) test for neuron x trial x time data.

    Tests:
        during < mean(pre, post)
    
    Uses z-score of the contrast normalized by trial-wise activity.

    Parameters
    ----------
    data : array, shape (n_neurons, n_timepoints, n_trials)
    pre_idx, during_idx, post_idx : array-like
        Indices or boolean masks defining time windows
    n_permutations : int
        Number of permutations
    seed : int or None

    Returns
    -------
    observed_stat : array, shape (n_neurons,)
        Z-score contrast per neuron
    p_value : array, shape (n_neurons,)
        One-sided permutation p-value per neuron
    perm_distributions : list
        Permutation distribution per neuron
    """

    
    rng = np.random.default_rng(seed)
    n_neurons = data.shape[0]

    neuron_contrast = np.zeros(n_neurons)
    p_values = np.zeros(n_neurons)
    perm_distributions = []

    # Compute trial-wise contrasts for each neuron
    pre = data[:, pre_idx, :].mean(axis=1)
    during = data[:, during_idx, :].mean(axis=1)
    post = data[:, post_idx, :].mean(axis=1)
    trial_contrast = during - 0.5 * (pre + post)
    
    # Compute trial-mean activity for normalization
    trial_mean = data.mean(axis=1)  # (n_neurons, n_trials)

    for i in range(n_neurons):
        c = trial_contrast[i, :]
        activity = trial_mean[i, :]
        
        # Remove NaN pairs
        valid_mask = ~np.isnan(c) & ~np.isnan(activity)
        c_valid = c[valid_mask]
        activity_valid = activity[valid_mask]
        
        if len(c_valid) < 2:
            neuron_contrast[i] = np.nan
            p_values[i] = np.nan
            perm_distributions.append(np.array([]))
            continue
        
        # Z-score the contrast using trial-mean activity as normalization
        activity_std = np.std(activity_valid)
        if activity_std == 0:
            neuron_contrast[i] = np.nan
            p_values[i] = np.nan
            perm_distributions.append(np.array([]))
            continue
        
        z_score = np.mean(c_valid) / activity_std
        neuron_contrast[i] = z_score

        # Permutation (sign-flip within trials)
        perm_stats = np.empty(n_permutations)
        for j in range(n_permutations):
            signs = rng.choice([-1, 1], size=len(c_valid))
            perm_contrast = np.mean(c_valid * signs)
            perm_stats[j] = perm_contrast / activity_std

        perm_distributions.append(perm_stats)
        p_values[i] = (np.sum(perm_stats <= z_score) + 1) / (n_permutations + 1)

    return neuron_contrast, p_values, perm_distributions


def paired_permutation_test(x, y, n_perm=10_000, statistic=np.mean, random_state=None):
    """
    Paired permutation (sign-flip) test.
    Tests whether statistic(x - y) > 0.
    """
    rng = np.random.default_rng(random_state)

    # remove NaN pairs
    mask = ~np.isnan(x) & ~np.isnan(y)
    x = x[mask]
    y = y[mask]

    diff = x - y
    obs_stat = statistic(diff)

    perm_stats = np.zeros(n_perm)
    for i in range(n_perm):
        signs = rng.choice([-1, 1], size=len(diff))
        perm_stats[i] = statistic(signs * diff)

    # one-sided p-value: P(perm >= observed)
    p_value = np.mean(perm_stats >= obs_stat)
    n = len(diff)

    return obs_stat, p_value, n


def calc_latency_quartile(spike_latency, quartile=0.25, fill_value=10):
    if len(spike_latency) == 0:
        return np.nan
    spike_latency_filled = np.where(np.isnan(spike_latency), fill_value, spike_latency)
    latency_axis = 1 if spike_latency.ndim > 1 else 0
    latency_quartile = np.quantile(spike_latency_filled, axis=latency_axis, q=quartile)
    latency_quartile = np.where(latency_quartile == fill_value, np.nan, latency_quartile)
    return latency_quartile


def test_proportion_significance(props_df, split_col, count_col='nsupressed', total_col='ncells'):
    """
    Test significance of proportions between two groups using Fisher's exact test.
    
    Parameters
    ----------
    props_df : pd.DataFrame
        DataFrame with multi-index containing split column and other grouping variables
    split_col : str
        Name of the column (index level) to split comparisons by (e.g., 'familiarity')
    count_col : str
        Name of the count column to test (e.g., 'nsupressed')
    total_col : str
        Name of the total count column (e.g., 'ncells')
    
    Returns
    -------
    results_df : pd.DataFrame
        DataFrame with test results including group combinations, counts, and p-values
    """
    
    # Get unique combinations of all index levels except split_col
    group_combinations = props_df.index.droplevel(split_col).unique()
    
    # Get unique values for the split column
    split_values = props_df.index.get_level_values(split_col).unique()
    
    if len(split_values) != 2:
        raise ValueError(f"Expected exactly 2 values in '{split_col}', got {len(split_values)}: {split_values.tolist()}")
    
    val1, val2 = sorted(split_values)
    results = []
    
    for group in group_combinations:
        try:
            # Get data for both split values
            group_val1 = props_df.loc[tuple(list(group) + [val1])] if len(group_combinations[0]) > 1 else props_df.loc[(group, val1)]
            group_val2 = props_df.loc[tuple(list(group) + [val2])] if len(group_combinations[0]) > 1 else props_df.loc[(group, val2)]
            
            # Extract counts
            n_count_val1 = int(group_val1[count_col])
            n_total_val1 = int(group_val1[total_col])
            n_notcount_val1 = n_total_val1 - n_count_val1
            
            n_count_val2 = int(group_val2[count_col])
            n_total_val2 = int(group_val2[total_col])
            n_notcount_val2 = n_total_val2 - n_count_val2
            
            # Create contingency table
            contingency_table = np.array([
                [n_count_val1, n_notcount_val1],
                [n_count_val2, n_notcount_val2]
            ])
            
            # Use Fisher's exact test
            odds_ratio, p_value = fisher_exact(contingency_table)
            
            # Format group label
            if isinstance(group, tuple):
                group_label = ", ".join(str(x) for x in group)
            else:
                group_label = str(group)
            
            # Store result
            result = {
                'group': group_label,
                f'{val1}_count': n_count_val1,
                f'{val1}_total': n_total_val1,
                f'{val2}_count': n_count_val2,
                f'{val2}_total': n_total_val2,
                'odds_ratio': odds_ratio,
                'pvalue': p_value
            }
            results.append(result)
        
        except (KeyError, IndexError):
            continue
    
    results = pd.DataFrame(results)
    results["pvalue_corr"] = false_discovery_control(results["pvalue"].values, method='bh')
    return results


def test_metric_vs_zero_permutation(df, y_col, random_effect_col="ecephys_session_id", 
                                        n_permutations=1_000, seed=None):
    """
    Permutation test for whether a metric is significantly different from zero,
    accounting for within-group structure via sign-flip of centered data.
    
    Approach:
    1. Center data within each group (remove group means)
    2. On centered data, randomly flip signs to generate null distribution
    3. Add back group means to preserve group structure under null
    4. Test statistic: grand mean of the data
    5. P-value: proportion of permutation grand means as extreme as observed
    
    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe
    y_col : str
        Column name of the metric to test (e.g., 'metric_col')
    random_effect_col : str
        Column name for grouping variable (default: 'ecephys_session_id')
    n_permutations : int
        Number of permutations (default: 10,000)
    seed : int or None
        Random seed for reproducibility
    
    Returns
    -------
    dict with keys:
        'estimate' : float
            Observed grand mean
        'pvalue' : float
            Two-sided permutation p-value
        'n_samples' : int
            Number of valid samples used
        'n_groups' : int
            Number of groups
        'n_permutations' : int
            Number of permutations performed
        'interpretation' : str
            Summary of results
    """
    rng = np.random.default_rng(seed)
    
    # Get the data and remove NaNs
    df_clean = df[[y_col, random_effect_col]].dropna().copy()
    
    n_samples = len(df_clean)
    n_groups = df_clean[random_effect_col].nunique()
    
    # Compute observed grand mean (test statistic)
    estimate_obs = df_clean[y_col].mean()
    
    # Precompute group means for efficiency
    group_means = df_clean.groupby(random_effect_col)[y_col].mean()
    
    # Permutation test: center within groups, flip signs, add back group means
    perm_estimates = np.zeros(n_permutations)
    
    for perm_idx in range(n_permutations):
        y_perm = np.zeros(n_samples)
        
        # For each group, center -> flip signs -> add back group mean
        for group_id in df_clean[random_effect_col].unique():
            mask = (df_clean[random_effect_col] == group_id).values
            group_data = df_clean.loc[mask, y_col].values
            group_mean = group_means[group_id]
            
            # Center within group
            centered = group_data - group_mean
            
            # Random sign flip on centered data
            signs = rng.choice([-1, 1], size=len(centered))
            flipped = centered * signs
            
            # Add back group mean
            y_perm[mask] = flipped + group_mean
        
        # Compute grand mean on permuted data
        perm_estimates[perm_idx] = np.mean(y_perm)
    
    # Two-sided p-value: proportion of permutation means as extreme as observed
    p_value = np.mean(np.abs(perm_estimates) >= np.abs(estimate_obs))
    
    interpretation = f"""
\tPermutation Test Result (n_perm={n_permutations}):
\t──────────────────────────────────────
\tGrand Mean: {estimate_obs:.4f}
\tp-value (two-sided): {p_value:.4f}
\tSamples: {n_samples}, Groups: {n_groups}
"""
    
    result_dict = {
        'estimate': estimate_obs,
        'p_value': p_value,
        'n_samples': n_samples,
        'n_groups': n_groups,
        'n_permutations': n_permutations,
        'perm_distribution': perm_estimates,
        'interpretation': interpretation
    }
    
    return result_dict


def run_lmm_corr_line(ax, xvals, yvals, x_label, y_label, xrange = [], color='magenta', 
                      transform_x=None, transform_y=None):
    """Run lmm regression line to scatter plot with Spearman correlation p-value in legend."""
    res = calc_lmm_pop_corr(xvals, yvals, transform_x=transform_x, transform_y=transform_y)
    print(f"{x_label} vs {y_label}:")
    slope = res['estimate']
    #print(f"\tpval = {res['p_value']:.2e}, slope = {slope:.3f}, N = {res['n_samples']}")
    print(f"\tt({res['df_resid']}) = {res['t_value']:.1f}, p = {res['p_value']:.3e},"+
               f" CI = [{res['ci_lower']:.3f}, {res['ci_upper']:.3f}]," + 
               f" n = {res['n_samples']} samples from n = {res['n_groups']} recordings," +
               f" slope = {res['estimate']:.3f}")
    
    # Use intercept calculation: y = slope * x + intercept
    # For centered data, intercept is the mean of y
    intercept = np.nanmean(yvals.flatten())
    
    line_y = slope * np.array(xrange) + intercept
    #ax.plot(xrange, line_y, color=color, linestyle='-', linewidth=1.5, 
    #    label=f"p = {res['p_value']:.2e}")
    
    # Use CI bounds from result dictionary
    ci_lower_slope = res['ci_lower']
    ci_upper_slope = res['ci_upper']
    x_sample = np.linspace(start=xrange[0], stop=xrange[1], num=100)
    y_upper = intercept + ci_upper_slope * x_sample
    y_lower = intercept + ci_lower_slope * x_sample
    from plotting import get_pval_star
    ax.fill_between(x_sample, y_lower, y_upper, color=color, alpha=0.5, label=get_pval_star(res['p_value']))


def calc_lmm_pop_corr(X, Y, ci=0.95, transform_x=None, transform_y=None):
    """
    Calculate linear mixed model correlation between X and Y populations.
    
    Assumes X,Y are 2D arrays with shape (sess_id x samples). Fits mixed-effects model
    with random intercepts per session and fixed effect of centered X on Y.
    Optionally applies sqrt transformation to Y for robustness.
    
    Parameters
    ----------
    X : array, shape (n_sessions, n_samples)
        Predictor variable (will be centered)
    Y : array, shape (n_sessions, n_samples)
        Response variable
    ci : float
        Confidence level (default: 0.95 for 95% CI)
    transform : str or None
        Transformation to apply to Y: None (no transform) or 'sqrt' (signed sqrt).
        Default: None (no transformation)
    
    Returns
    -------
    dict with keys:
        'estimate' : float
            Fixed effect estimate (slope) on original Y scale
        'estimate_transformed_scale' : float
            Fixed effect estimate on transformed scale
        'se' : float
            Standard error (on transformed scale)
        't_value' : float
            t-statistic
        'p_value' : float
            p-value for test against no effect of Y
        'ci_lower' : float
            Lower CI bound (original scale, back-transformed if applicable)
        'ci_upper' : float
            Upper CI bound (original scale, back-transformed if applicable)
        'ci_lower_transformed_scale' : float
            Lower CI bound on transformed scale
        'ci_upper_transformed_scale' : float
            Upper CI bound on transformed scale
        'ci_level' : float
            Confidence level used
        'n_samples' : int
            Total number of samples
        'n_groups' : int
            Number of sessions/groups
        'df_resid' : int
            Residual degrees of freedom
        'transform_x' : str
            Transformation applied
    """
    if transform_x not in [None, 'sqrt']:
        raise ValueError(f"transform must be None or 'sqrt', got {transform_x}")
    if transform_y not in [None, 'sqrt']:
        raise ValueError(f"transform must be None or 'sqrt', got {transform_y}")
    
    rows, cols = X.shape
    subject_ids = np.repeat(np.arange(rows), cols)

    # Flatten the data arrays
    flat_values = Y.flatten()
    flat_conditions = X.flatten()

    def apply_transform(name, vals):
        if name == 'sqrt':
            return np.sign(vals) * np.sqrt(np.abs(vals))
        else:
            return vals.copy()
        
    def reverse_transform(name, vals):
        if name == 'sqrt':
            return np.sign(vals) * (vals ** 2)
        else:
            return vals
        
    flat_values_transformed = apply_transform(transform_y, flat_values)
    flat_conditions_transformed = apply_transform(transform_x, flat_conditions)
  
    # Combine into a DataFrame
    df = pd.DataFrame({
        'Sess_id': subject_ids,
        'Value': flat_values_transformed,
        'Condition_noncentered': flat_conditions_transformed
    })

    # Crucial Step: Remove the NaNs
    # mixedlm will crash or give warnings if NaNs are present in the input
    print(f"Before dropping NaNs, using {len(df)} samples from {df['Sess_id'].nunique()} sessions for LMM correlation.")
    df = df.dropna().reset_index(drop=True)
    print(f"After dropping NaNs, using {len(df)} samples from {df['Sess_id'].nunique()} sessions for LMM correlation.")
    df['Condition'] = df['Condition_noncentered'] - df['Condition_noncentered'].mean()
    model = smf.mixedlm("Value ~ Condition", df, groups=df["Sess_id"])
    result = model.fit()

    # Extract results on transformed scale using helper function
    effect_results = extract_effect_ci_from_lmm(result, 'Condition', ci=ci)
    
    estimate_transformed = effect_results['estimate']
    se = effect_results['se']
    t_value = effect_results['t_value']
    p_value = effect_results['p_value']
    df_resid = effect_results['df_resid']
    ci_lower_transformed = effect_results['ci_lower']
    ci_upper_transformed = effect_results['ci_upper']
    
    # Back-transform the slope and CI bounds if transformation was applied
    estimate_original = reverse_transform(transform_y, estimate_transformed)
    ci_lower = reverse_transform(transform_y, ci_lower_transformed)
    ci_upper = reverse_transform(transform_y, ci_upper_transformed)
    
    n_samples = len(df)
    n_groups = df['Sess_id'].nunique()
    
    result_dict = {
        'estimate': estimate_original,
        'estimate_transformed_scale': estimate_transformed,
        'se': se,
        't_value': t_value,
        'p_value': p_value,
        'ci_lower': ci_lower,
        'ci_upper': ci_upper,
        'ci_lower_transformed_scale': ci_lower_transformed,
        'ci_upper_transformed_scale': ci_upper_transformed,
        'ci_level': ci,
        'n_samples': n_samples,
        'n_groups': n_groups,
        'df_resid': df_resid,
        'transform_x': transform_x,
        'transform_y': transform_y
    }
    
    return result_dict