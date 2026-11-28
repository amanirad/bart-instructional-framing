// JRU 2026-150: M4 no-learning policy, two identifiable participant parameters.
// This is a new, unpublished reduced likelihood model, NOT the official
// hBayesDM Par4 model. The official source is left unmodified.
//
// A trial with n observed attempted pumps contributes n continue decisions.
// An unburst trial contributes one additional voluntary stop decision at n+1.
// A burst contributes no stop: exogenous censoring of observed choices.
// Prior moments are calibrated from 768 independent draws of 60 participants
// from the official M3 PRIOR ONLY (see README); not exact prior matching.

data {
  int<lower=1> N;
  int<lower=1> T;
  int<lower=1> P;           // At least max observed pump count + 1.
  int<lower=0,upper=T> Tsubj[N];
  int<lower=0> pumps[N, T];
  int<lower=0,upper=1> explosion[N, T];
}
parameters {
  real mu_log_omega;
  real<lower=0> sigma_log_omega;
  real mu_log_tau;
  real<lower=0> sigma_log_tau;
  vector[N] z_omega;
  vector[N] z_tau;
}
transformed parameters {
  vector<lower=0>[N] omega0;
  vector<lower=0>[N] tau;
  omega0 = exp(mu_log_omega + sigma_log_omega * z_omega);
  tau = exp(mu_log_tau + sigma_log_tau * z_tau);
}
model {
  // Single moment-calibrated prior candidate for model evaluation, not an
  // exact pushforward of the M3 prior. See checked tail mismatch in README.
  mu_log_omega ~ normal(0.6204743941273715, 1.6309947432718657);
  sigma_log_omega ~ normal(0, 0.3658691102245467); // HalfNormal; mean approximately 0.292.
  mu_log_tau ~ normal(0, 1);             // M3 tau group-location prior.
  sigma_log_tau ~ normal(0, 0.2);       // M3 tau group-scale prior.
  z_omega ~ normal(0, 1);
  z_tau ~ normal(0, 1);

  for (j in 1:N) {
    for (k in 1:Tsubj[j]) {
      if (pumps[j, k] + 1 - explosion[j, k] > P) {
        reject("P is too small for observed voluntary-choice opportunity");
      }
      if (pumps[j, k] > 0) {
        for (l in 1:pumps[j, k]) {
          target += bernoulli_logit_lpmf(1 | tau[j] * (omega0[j] - l));
        }
      }
      if (explosion[j, k] == 0) {
        target += bernoulli_logit_lpmf(0 |
          tau[j] * (omega0[j] - (pumps[j, k] + 1)));
      }
    }
  }
}
generated quantities {
  // Tiny by design: no NxTxP posterior predictive tensor is produced.
  matrix[N, T] log_lik_balloon;
  vector[N] log_lik_person;
  log_lik_balloon = rep_matrix(0, N, T);
  log_lik_person = rep_vector(0, N);
  for (j in 1:N) {
    for (k in 1:Tsubj[j]) {
      real ll;
      ll = 0;
      if (pumps[j, k] > 0) {
        for (l in 1:pumps[j, k]) {
          ll += bernoulli_logit_lpmf(1 | tau[j] * (omega0[j] - l));
        }
      }
      if (explosion[j, k] == 0) {
        ll += bernoulli_logit_lpmf(0 |
          tau[j] * (omega0[j] - (pumps[j, k] + 1)));
      }
      log_lik_balloon[j, k] = ll;
      log_lik_person[j] += ll;
    }
  }
}
