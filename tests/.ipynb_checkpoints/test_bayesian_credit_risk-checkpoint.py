"""
tests/test_bayesian_credit_risk.py
===================================
Unit tests for the Bayesian Credit Default Risk system.

Run with:
    pytest tests/ -v
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import pytest
import numpy as np
from scipy.stats import beta as beta_dist

from bayesian_credit_risk import (
    compute_posterior,
    build_posterior_lookup,
    predict_default_distribution,
    PosteriorResult,
    CustomerRiskScore,
)

# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def small_df():
    import pandas as pd
    return pd.DataFrame({
        'feature_a': ['X', 'X', 'X', 'Y', 'Y'],
        'feature_b': ['P', 'P', 'Q', 'Q', 'Q'],
        'default':   [1,   0,   1,   0,   0]
    })


@pytest.fixture
def simple_lookup():
    return {
        ('credit_history', 'existing paid'): (4.0, 10.0),
        ('employment_duration', '1<=X<4'):   (3.0, 8.0),
    }


# ─────────────────────────────────────────────────────────────────────────────
# compute_posterior
# ─────────────────────────────────────────────────────────────────────────────

class TestComputePosterior:

    def test_posterior_alpha_update(self):
        result = compute_posterior(k=3, n=10, alpha_prior=2, beta_prior=2)
        assert result.alpha_post == 5  # 2 + 3

    def test_posterior_beta_update(self):
        result = compute_posterior(k=3, n=10, alpha_prior=2, beta_prior=2)
        assert result.beta_post == 9  # 2 + (10-3)

    def test_posterior_mean_formula(self):
        result = compute_posterior(k=3, n=10, alpha_prior=2, beta_prior=2)
        expected = 5 / (5 + 9)
        assert abs(result.posterior_mean - expected) < 1e-10

    def test_mle_calculation(self):
        result = compute_posterior(k=4, n=10)
        assert result.mle == pytest.approx(0.4)

    def test_bayesian_shrinkage_toward_prior(self):
        """Posterior mean should be pulled toward prior mean (0.5 for Beta(2,2))."""
        result_extreme = compute_posterior(k=0, n=5)   # MLE = 0
        result_midpoint = compute_posterior(k=5, n=10)  # MLE = 0.5
        assert result_extreme.posterior_mean > 0        # shrunk away from 0
        assert result_midpoint.posterior_mean == pytest.approx(0.5, abs=1e-6)

    def test_credible_interval_ordering(self):
        result = compute_posterior(k=5, n=20)
        assert result.ci_lower < result.posterior_mean < result.ci_upper

    def test_credible_interval_coverage(self):
        """95% CI from Beta posterior should be correct."""
        result = compute_posterior(k=5, n=20, alpha_prior=2, beta_prior=2)
        expected_lo = beta_dist.ppf(0.025, result.alpha_post, result.beta_post)
        expected_hi = beta_dist.ppf(0.975, result.alpha_post, result.beta_post)
        assert result.ci_lower == pytest.approx(expected_lo, abs=1e-10)
        assert result.ci_upper == pytest.approx(expected_hi, abs=1e-10)

    def test_ci_width_shrinks_with_more_data(self):
        """Larger samples → narrower credible intervals."""
        small = compute_posterior(k=1,  n=5)
        large = compute_posterior(k=20, n=100)
        assert large.ci_width < small.ci_width

    def test_all_defaults(self):
        """k = n should give a high posterior mean, but not 1.0."""
        result = compute_posterior(k=10, n=10)
        assert result.posterior_mean < 1.0
        assert result.posterior_mean > 0.5

    def test_no_defaults(self):
        """k = 0 should give a low posterior mean, but not 0.0."""
        result = compute_posterior(k=0, n=10)
        assert result.posterior_mean > 0.0
        assert result.posterior_mean < 0.5

    def test_metadata_stored(self):
        result = compute_posterior(k=2, n=8, feature='credit_history', group='paid')
        assert result.feature == 'credit_history'
        assert result.group   == 'paid'

    def test_invalid_k_raises(self):
        with pytest.raises(ValueError):
            compute_posterior(k=-1, n=10)

    def test_k_exceeds_n_raises(self):
        with pytest.raises(ValueError):
            compute_posterior(k=11, n=10)

    def test_zero_n_raises(self):
        with pytest.raises(ValueError):
            compute_posterior(k=0, n=0)

    def test_repr_contains_key_info(self):
        result = compute_posterior(k=3, n=10, feature='f', group='g')
        r = repr(result)
        assert 'f' in r and 'g' in r


# ─────────────────────────────────────────────────────────────────────────────
# build_posterior_lookup
# ─────────────────────────────────────────────────────────────────────────────

class TestBuildPosteriorLookup:

    def test_keys_cover_all_groups(self, small_df):
        lookup = build_posterior_lookup(small_df, ['feature_a', 'feature_b'])
        assert ('feature_a', 'X') in lookup
        assert ('feature_a', 'Y') in lookup
        assert ('feature_b', 'P') in lookup
        assert ('feature_b', 'Q') in lookup

    def test_values_are_positive_floats(self, small_df):
        lookup = build_posterior_lookup(small_df, ['feature_a'])
        for (feat, grp), (a, b) in lookup.items():
            assert a > 0 and b > 0

    def test_posterior_update_correctness(self, small_df):
        """Group X has 2 obs, 1 default → alpha=3, beta=3 with Beta(2,2) prior."""
        lookup = build_posterior_lookup(small_df, ['feature_a'],
                                         alpha_prior=2, beta_prior=2)
        a, b = lookup[('feature_a', 'X')]
        # X: rows 0,1,2 → n=3, k=2 → alpha_post=4, beta_post=3
        a, b = lookup[('feature_a', 'X')]
        assert a == pytest.approx(4.0)  # 2 + 2
        assert b == pytest.approx(3.0)  # 2 + 1


# ─────────────────────────────────────────────────────────────────────────────
# predict_default_distribution / CustomerRiskScore
# ─────────────────────────────────────────────────────────────────────────────

class TestPredictDefaultDistribution:

    @pytest.fixture
    def customer(self):
        return {'credit_history': 'existing paid', 'employment_duration': '1<=X<4'}

    @pytest.fixture
    def features(self):
        return ['credit_history', 'employment_duration']

    def test_output_is_customer_risk_score(self, customer, features, simple_lookup):
        score = predict_default_distribution(
            customer, features, simple_lookup, num_samples=500
        )
        assert isinstance(score, CustomerRiskScore)

    def test_sample_count(self, customer, features, simple_lookup):
        score = predict_default_distribution(
            customer, features, simple_lookup, num_samples=300
        )
        assert len(score.samples) == 300

    def test_samples_in_unit_interval(self, customer, features, simple_lookup):
        score = predict_default_distribution(
            customer, features, simple_lookup, num_samples=1000
        )
        assert score.samples.min() >= 0.0
        assert score.samples.max() <= 1.0

    def test_mean_in_unit_interval(self, customer, features, simple_lookup):
        score = predict_default_distribution(
            customer, features, simple_lookup, num_samples=1000
        )
        assert 0.0 <= score.mean <= 1.0

    def test_ci_ordering(self, customer, features, simple_lookup):
        score = predict_default_distribution(
            customer, features, simple_lookup, num_samples=1000
        )
        assert score.ci_lower < score.mean < score.ci_upper

    def test_p_risky_range(self, customer, features, simple_lookup):
        score = predict_default_distribution(
            customer, features, simple_lookup, num_samples=1000
        )
        assert 0.0 <= score.p_risky <= 1.0

    def test_fallback_for_unseen_group(self, features, simple_lookup):
        """Unknown group should fall back to prior, not crash."""
        unknown_customer = {
            'credit_history': '__completely_unknown__',
            'employment_duration': '__also_unknown__'
        }
        score = predict_default_distribution(
            unknown_customer, features, simple_lookup, num_samples=500
        )
        # Fallback Beta(2,2) → mean ≈ 0.5
        assert abs(score.mean - 0.5) < 0.15

    def test_verdict_high_risk(self, features, simple_lookup):
        """Low posteriors → p_risky < 0.5 → LOW RISK verdict."""
        # (4, 10) and (3, 8) both have mean < 0.4 → should be low risk
        score = predict_default_distribution(
            {'credit_history': 'existing paid', 'employment_duration': '1<=X<4'},
            features, simple_lookup, num_samples=2000, threshold=0.9  # very high threshold
        )
        assert score.verdict == "LOW RISK"

    def test_summary_keys(self, customer, features, simple_lookup):
        score = predict_default_distribution(
            customer, features, simple_lookup,
            num_samples=500, customer_id='test_001'
        )
        s = score.summary()
        assert 'posterior_mean' in s
        assert 'ci_95' in s
        assert 'p_risky' in s
        assert 'verdict' in s
        assert s['customer_id'] == 'test_001'


# ─────────────────────────────────────────────────────────────────────────────
# Statistical property tests
# ─────────────────────────────────────────────────────────────────────────────

class TestStatisticalProperties:

    def test_more_data_reduces_ci_width(self):
        """Posterior credible interval should shrink with more observations."""
        small = compute_posterior(k=2,  n=10)
        large = compute_posterior(k=20, n=100)
        assert large.ci_width < small.ci_width

    def test_posterior_mean_between_prior_and_mle(self):
        """Bayesian shrinkage: posterior_mean is between MLE and prior mean (0.5)."""
        prior_mean = 0.5
        result = compute_posterior(k=1, n=5)  # MLE = 0.2
        assert result.mle < result.posterior_mean < prior_mean

    def test_large_n_posterior_approaches_mle(self):
        """With enough data, posterior mean converges to MLE."""
        large_n = 10_000
        true_rate = 0.25
        k = int(true_rate * large_n)
        result = compute_posterior(k=k, n=large_n)
        assert abs(result.posterior_mean - true_rate) < 0.005

    def test_reproducibility_with_seed(self, simple_lookup):
        features = ['credit_history', 'employment_duration']
        customer = {'credit_history': 'existing paid', 'employment_duration': '1<=X<4'}
        np.random.seed(99)
        s1 = predict_default_distribution(customer, features, simple_lookup, num_samples=500)
        np.random.seed(99)
        s2 = predict_default_distribution(customer, features, simple_lookup, num_samples=500)
        np.testing.assert_array_equal(s1.samples, s2.samples)
