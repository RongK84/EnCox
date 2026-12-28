"""
EnCox: data-enriched proportional hazards regression.

Model
-----
Target cohort S   :  lambda_S(t | Z) = lambda_{0S}(t) exp(Z' beta)
Auxiliary cohort B:  lambda_B(t | Z) = lambda_{0B}(t) exp(Z' (beta + gamma))

Estimator (Eq. (4) of the paper)
--------------------------------
(beta_hat, gamma_hat) = argmax  l_S(beta) + l_B(beta + gamma) - lam * gamma' Omega gamma,
where l_S and l_B are Breslow log partial likelihoods computed within each cohort
(stratified by source). Omega = I gives the ridge penalty; the adaptive ridge (Eq. (5))
uses Omega = diag(w). lam = 0 gives the small-cohort analysis and lam = inf gives
stratified pooling. The penalty is on the scale of the total log partial likelihood.

Modules
-------
likelihood : Breslow log partial likelihood of one cohort, its gradient and information
fitting    : Newton-Raphson fits (one cohort, stratified pooling, EnCox, shared-baseline
             variant) and the adaptive-ridge weights
tuning     : lambda grid, focused cross-validation, enrichment weight, plug-in risk,
             focused degrees of freedom
inference  : Wald test of transportability, sandwich standard errors
"""
from .likelihood import Stratum
from .fitting import fit_cox, fit_pooled, fit_enriched, fit_enriched_shared, adaptive_weights
from .tuning import default_grid, cv_lambda, enrichment_weight, plugin_risk, plugin_lambda, focused_df
from .inference import transportability_test, sandwich_se

__all__ = ["Stratum", "fit_cox", "fit_pooled", "fit_enriched", "fit_enriched_shared", "adaptive_weights",
           "default_grid", "cv_lambda", "enrichment_weight", "plugin_risk", "plugin_lambda", "focused_df",
           "transportability_test", "sandwich_se"]
