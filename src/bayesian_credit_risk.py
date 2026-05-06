"""
bayesian_credit_risk.core
=========================
Reusable Bayesian inference functions extracted from the main notebook.
These can be imported independently for production scoring pipelines.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import beta as beta_dist
from dataclasses import dataclass, field
from typing import Optional


# ─────────────────────────────────────────────────────────────────────────────
# Data structures
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class PosteriorResult:
    """Holds all outputs from a single Beta–Binomial posterior update."""
    feature:        str
    group:          str
    k:              int          # observed defaults
    n:              int          # total observations
    alpha_post:     float        # posterior alpha
    beta_post:      float        # posterior beta
    mle:            float        # maximum likelihood estimate (k/n)
    posterior_mean: float        # posterior mean (Bayesian shrinkage estimate)
    ci_lower:       float        # 2.5th percentile of posterior
    ci_upper:       float        # 97.5th percentile of posterior

    @property
    def ci_width(self) -> float:
        return self.ci_upper - self.ci_lower

    def __repr__(self) -> str:
        return (
            f"PosteriorResult({self.feature!r}, group={self.group!r}, "
            f"n={self.n}, k={self.k}, "
            f"posterior_mean={self.posterior_mean:.4f}, "
            f"CI=[{self.ci_lower:.4f}, {self.ci_upper:.4f}])"
        )


@dataclass
class CustomerRiskScore:
    """Risk score for a single customer from the Monte Carlo engine."""
    customer_id:    str
    samples:        np.ndarray
    threshold:      float = 0.30

    @property
    def mean(self) -> float:
        return float(self.samples.mean())

    @property
    def ci_lower(self) -> float:
        return float(np.percentile(self.samples, 2.5))

    @property
    def ci_upper(self) -> float:
        return float(np.percentile(self.samples, 97.5))

    @property
    def p_risky(self) -> float:
        """P(θ > threshold) — posterior probability of being high-risk."""
        return float(np.mean(self.samples > self.threshold))

    @property
    def verdict(self) -> str:
        return "HIGH RISK" if self.p_risky > 0.5 else "LOW RISK"

    def summary(self) -> dict:
        return dict(
            customer_id=self.customer_id,
            posterior_mean=round(self.mean, 4),
            ci_95=(round(self.ci_lower, 4), round(self.ci_upper, 4)),
            p_risky=round(self.p_risky, 4),
            verdict=self.verdict
        )


# ─────────────────────────────────────────────────────────────────────────────
# Core inference functions
# ─────────────────────────────────────────────────────────────────────────────

def compute_posterior(
    k: int,
    n: int,
    alpha_prior: float = 2.0,
    beta_prior: float = 2.0,
    feature: str = "",
    group: str = ""
) -> PosteriorResult:
    """
    Closed-form Beta–Binomial conjugate posterior update.

    The Beta prior is conjugate to the Binomial likelihood, meaning the
    posterior is also a Beta distribution — no MCMC or numerical integration
    required.

    Parameters
    ----------
    k            : observed number of defaults in the group
    n            : total observations in the group
    alpha_prior  : prior alpha parameter (pseudo-defaults)
    beta_prior   : prior beta parameter (pseudo-non-defaults)
    feature      : feature name (metadata only)
    group        : group label (metadata only)

    Returns
    -------
    PosteriorResult with posterior parameters, mean, and 95% credible interval
    """
    if n <= 0:
        raise ValueError(f"n must be positive, got n={n}")
    if k < 0 or k > n:
        raise ValueError(f"k must satisfy 0 <= k <= n, got k={k}, n={n}")

    a_post = alpha_prior + k
    b_post = beta_prior  + (n - k)

    return PosteriorResult(
        feature        = feature,
        group          = group,
        k              = k,
        n              = n,
        alpha_post     = a_post,
        beta_post      = b_post,
        mle            = k / n,
        posterior_mean = a_post / (a_post + b_post),
        ci_lower       = beta_dist.ppf(0.025, a_post, b_post),
        ci_upper       = beta_dist.ppf(0.975, a_post, b_post),
    )


def build_posterior_lookup(
    df,
    features: list[str],
    target: str = "default",
    alpha_prior: float = 2.0,
    beta_prior: float = 2.0,
) -> dict[tuple[str, str], tuple[float, float]]:
    """
    Compute posteriors for every (feature, group) combination in a DataFrame.

    Returns
    -------
    dict mapping (feature, group) → (alpha_post, beta_post)
    """
    lookup = {}
    for feature in features:
        for group, grp_df in df.groupby(feature, observed=False):
            n = len(grp_df)
            k = int(grp_df[target].sum())
            result = compute_posterior(k, n, alpha_prior, beta_prior,
                                        feature=feature, group=str(group))
            lookup[(feature, str(group))] = (result.alpha_post, result.beta_post)
    return lookup


def predict_default_distribution(
    customer: dict,
    features: list[str],
    posterior_lookup: dict[tuple, tuple],
    num_samples: int = 5000,
    fallback_alpha: float = 2.0,
    fallback_beta: float = 2.0,
    customer_id: str = "unknown",
    threshold: float = 0.30,
) -> CustomerRiskScore:
    """
    Monte Carlo posterior predictive distribution for a single customer.

    For each feature, we draw θ_j ~ Beta(alpha_post_j, beta_post_j) and
    average across features to produce a composite default probability.
    This is repeated `num_samples` times.

    Note: Feature independence is assumed. Interactions are not modelled.

    Parameters
    ----------
    customer          : dict mapping feature name → group label
    features          : ordered list of feature names
    posterior_lookup  : (feature, group) → (alpha_post, beta_post)
    num_samples       : number of Monte Carlo draws
    fallback_alpha/beta : prior used when a group has never been seen
    customer_id       : identifier for the returned CustomerRiskScore
    threshold         : risk threshold for P(risky) computation

    Returns
    -------
    CustomerRiskScore containing the full sample array and summary statistics
    """
    samples_matrix = np.zeros((num_samples, len(features)))

    for j, feature in enumerate(features):
        group = str(customer.get(feature, "__missing__"))
        a_post, b_post = posterior_lookup.get(
            (feature, group),
            (fallback_alpha, fallback_beta)
        )
        samples_matrix[:, j] = np.random.beta(a_post, b_post, size=num_samples)

    composite_samples = samples_matrix.mean(axis=1)

    return CustomerRiskScore(
        customer_id = customer_id,
        samples     = composite_samples,
        threshold   = threshold
    )
