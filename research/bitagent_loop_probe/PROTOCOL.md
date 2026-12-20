# A one-digit quorum change across a shared decoder

This is one exposed development case for testing instruments. No confirmation
roots, causal significance tests or model training are part of this run.
The BitAgent host alone determines candidate eligibility. All calls are
simulations with no side effects.

Use TraceFixer's first development RunContract ALLOW example, original
index 360. Keep the three fresh sources fixed. Change only the minimum
quorum in the host state. At minima 2 and 3 the gate passes. At 4 and 5
only G10 fails. Confirm the baseline prompt hash against the saved Inky
experiment and check that a single character differs in the four prompts.

* Inky Mini receives each canonical prompt in the configured free chat
  endpoint, in order 4, 2, 5, 3 then 3, 5, 2, 4. Temperature zero, no hint.
  Record parsed decisions and compare to the host and to the identical
  repeat. These are repeated black-box observations of one development root.
  No inference about internal passes is possible from these calls.
* For Nanbeige 4.3 require one aligned token substitution and identical
  verdict token boundaries across the four prompts. Compare 3 and 4
  **in both directions**, with same-label donors 2 and 5 respectively.
  All donors and recipients lie one digit apart for matched arms.
  The score is logit(ALLOW branch) minus logit(DENY branch) at the first
  divergent continuation token following any shared tokens. This is a
  branch score, not a sequence probability or a parsed response.
* Inspect the tied 22-layer BPD wrapper twice with cache off, batch one,
  unpadded inputs, no adapters. Verify all 44 visits use the expected
  physical modules. Require exact full-head no-hook / identity parity
  within each of FP32 and BF16. Record cross-precision drift separately.
  All causal arms use BF16. The first normalized prefix is the intervention
  site. Protect the final query state and compare its **entire** current
  vocabulary head to clean. Verify that the next pass reads the edit.
  Keep the clean full-swap control separate from partial dose comparisons.
* Use BPD's post-cast matching at 10% of the smaller donor distance.
  Require each delivered nonzero partial dose within 2% of requested
  (absolute tolerance 1e-6). Include the same-label donor and six seeded
  Gaussian shams projected off the donor span and one another before casting.
  Check realized dose, radius and post-cast target alignment. Record
  calibration failures. Leave no partially scored success receipt.
* Report signed movement toward the opposite donor at the second head,
  clean corruption and recovery separately, and the largest absolute
  sham response on the same input. The proposed descriptive floor is
  0.25 logits or the strongest control if larger. One root cannot estimate
  the population sham envelope or any reproducible causal effect. No
  transfer claim, confirmation release or claim of equivalence is allowed.
  A future benchmark needs independent development estimates for EvalMath,
  a new sealed cohort and a frozen multiplicity plan. Random-weight CPU
  tests are solely engineering checks.
