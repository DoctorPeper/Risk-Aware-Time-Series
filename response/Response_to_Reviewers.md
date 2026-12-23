# Response to Reviewers

**Manuscript ID:** TNSM-2026-12112

**Title:** Risk-Aware Network Traffic Forecasting under Rare Shock Events: Conditional Benefits of Δ-Series Representation and Uncertainty-Aware Learning

**Authors:** Seok Woo Park, Sung Sik Kim, Thiruvenkadam Srinivasan, Hyung-Jin Kim, In-Ho Ra

**Journal:** IEEE Transactions on Network and Service Management

**Decision:** Major revision, 15 December 2026 — Associate Editor: Dr. Myung-Sup Kim

---

## Preliminary remarks

We thank both reviewers for reviews that were unusually specific and, in several
places, correct in ways that changed the paper's conclusions rather than only its
presentation. Three of the manuscript's original claims did not survive the
analyses the reviewers asked for, and we have withdrawn them rather than defended
them:

1. The shock weight of Eq. (13) is **not adaptive**. Reviewer 1's derivation is
   right: for a nonnegative base loss the gradient on the weight is nonnegative at
   every step, so joint minimization can only anneal it downward. We now say so,
   derive it, instrument it, and treat the weight as a fixed hyperparameter
   selected on validation data.
2. **S₆ is not the right decision rule.** Under the asymmetric cost of Eq. (38)
   the cost-optimal predictive quantile — one closed-form expression in quantities
   S₅ already produces — beats S₆ on every network at strong asymmetry, and S₆ is
   *more expensive than doing nothing* on the shock subset. §V-D now reports this,
   and S₆ is retained as the ablation that shows why shrinkage is the wrong form
   of conservatism.
3. The headroom–benefit association **does not transfer out of period**. A
   prospectively measured headroom reduces the within-network association from
   ρ = 0.448 to ρ = 0.210 (p = 0.056). What survives is narrower and is reported
   as such: a threshold on held-out headroom is a usable, high-precision, low-recall
   deployment rule, not a general predictor.

We have also added the analyses that support the claims that did survive, and have
reported the negative outcomes in the abstract and conclusion rather than only in
the body.

**On equation numbers.** Adding the derivations the reviewers asked for shifted
the numbering of twenty-six equations. **Throughout this letter, an equation
number refers to the revised manuscript**, including inside our responses to
comments that cite the submitted version. The equations the reviewers named map
as follows:

| Submitted | Revised | Equation |
|---|---|---|
| (12) | **(13)** | shock-weighted loss, the learnable weight |
| (23) | **(25)** | Gaussian negative log-likelihood |
| (24) | **(26)** | the S₅ objective |
| (31) | **(35)** | the H-step forecast, in which xₜ appears |
| (35) | **(38)** | the asymmetric piecewise-linear cost |

Note that Eq. (12) of the *revised* manuscript is the prospective headroom
ℋᵢᵛᵃˡ, which is a different equation from the one Reviewer 1's first comment
cites.

**On the marked copy.** Following the Associate Editor-in-Chief's instruction to
"mark any text you update or add with a special color (e.g., blue)", all added and
revised text in `manuscript_marked.pdf` is set in blue. Deleted text is *not*
shown, since the instruction concerns text that is updated or added; where material
was removed or condensed, this letter says so explicitly. Numerals inside tables
are not colored, because several tables were regenerated in full.

**On the page limit and the supplementary material.** Addressing these eighteen
points added substantially more analysis than the page allowance admits. The main
text therefore carries every finding and its decisive numbers, and a companion
`supplementary.pdf` carries the per-network tables, the full grids, and the
derivations. Each response below names the supplementary section where the detail
for that point now lives.

---

## Where each point is answered

| Point | Subject | Location in the revision |
|---|---|---|
| R1.1 | The shock weight is not adaptive | §III-D1a, §V-C1, Fig. S-1, Tables S-V/S-VI, §S-III-A/B |
| R1.2 | The weight under Gaussian NLL | §III-D1a, §S-III-A |
| R1.3 | Headroom–benefit coupling | §V-B1, §V-B2, Table IV, Fig. 2 caption, §S-II |
| R1.4 | Controls for the decision-cost gain | §III-G, §III-H, §V-D3, §V-D4, Table S-VIII, §S-V-A/B |
| R1.5 | Objective, prediction scale, proper scores | §V-D, §V-D1, §IV-B, §S-IV-A |
| R1.6 | Standalone and crossed controls | §III-J3, §V-A, §V-C, §S-II-C, §S-III-C |
| R1.7 | Dependence, weighting, multiplicity | §III-J2, §V-A1, §S-II-A/B |
| R1.8 | The contamination procedure | §IV-A |
| R1.9 | Experiment counts and manifest | §IV-B1, Table S-III, Fig. 2 caption |
| R1.10 | Baseline strength, naive forecasts, Informer | §III-I1, §V-A, Table S-IV, §S-II-C/D |
| R1.11 | Multi-horizon time, alignment, counts | §III-I2a, §III-I2b, §V-E, Table V, Table S-VII |
| R1.12 | Reporting and release | §III-J1, §IV-B, §V-A, §V-D3, availability statement, §S-I |
| Ref. | Gneiting (2011) | Reference [1], cited in §III-H |
| R2.1 | Justification of the adaptive weight | §III-D1a, §V-C1, §S-III-A/B |
| R2.2 | Shock coverage; xₜ in Eq. (35) | §V-D1, §III-I2, Table I, §S-IV-A |
| R2.3 | Figure labels and "MASE-1" | Figs. 2–3 and S-1–S-3, Fig. 2 caption, Table I |
| R2.4 | Table of symbols | Table I |
| R2.5 | Code and data availability | Availability statement before the references |
| R2.6 | Headroom check, baselines, counts | §V-B1, §V-B2, §V-D3, §V-D4, §IV-B1, §V-A1 |

Sections numbered S- are in the companion `supplementary.pdf`.

---

## Response to the Associate Editor

> 1. [Insert key methodological/theoretical concern raised by the reviewers, e.g., formal justification and boundary conditions for when Δ-series representation helps vs. hurts under shock events]
> 2. [Insert experimental/evaluation concern raised by the reviewers, e.g., baseline comparisons, dataset diversity, shock event definitions, or uncertainty calibration metrics]
> 3. [Insert clarity, presentation, or reproducibility concern raised by the reviewers, e.g., notation consistency, ablation studies, or computational complexity analysis]

The three enumerated points reached us as unfilled template placeholders, so we
cannot address a specific editorial request behind them. We have instead treated
the subject matter named in each example as a pointer to the reviewer comments it
summarizes, and answered those in full:

- Point 1's example (when Δ-series helps vs. hurts) → Reviewer 1.3 and 1.6,
  Reviewer 2.3; §III-C, §V-A, §V-B, §S-II.
- Point 2's example (baselines, shock definitions, calibration metrics) →
  Reviewer 1.4, 1.5, 1.8, 1.10, 1.11; Reviewer 2.2, 2.4; §III-H, §III-I, §IV-A,
  §V-D, §V-E, §S-IV, §S-V.
- Point 3's example (notation, ablations, reproducibility) → Reviewer 1.6, 1.9,
  1.12; Reviewer 2.3, 2.4, 2.5, 2.6; Table I, §IV-B1, §V-C, the availability
  statement, and §S-I.

Should a specific editorial concern have been intended, we would be glad to address
it in a further revision.

A point-by-point response and a color-highlighted manuscript are provided as
requested.

---

# Reviewer 1

## R1.1 — The learnable shock weight does not behave as motivated

> The learnable shock weight in (12) does not behave as the stated motivation suggests. For a nonnegative forecasting loss, increasing α increases the objective whenever shock examples have nonzero error. Joint gradient minimization therefore drives a downward and α toward zero, removing the additional shock emphasis. This is not an objective that learns how much emphasis shocks need. Specify the base loss, derive the update behavior, and report the trajectories and final values of α across series and seeds. Correct the formulation or select the weight through a justified validation procedure, then repeat the affected comparisons.

**Response.** The reviewer is correct, and we have adopted the conclusion rather
than defended the formulation.

*Base loss.* Now stated explicitly at Eq. (13): ℓₜ is the squared error on the
standardized target, and α = softplus(a) with a initialized at a₀ = 0, giving
α₀ = ln 2 ≈ 0.693, with a separate a per traffic series.

*Derivation.* New §III-D1a gives Eq. (14):
∂ℒ_shock/∂α = (1/N) Σ sₜ ℓₜ ≥ 0, which holds at every step for a nonnegative base
loss. A gradient step on a can therefore only move it downward: joint minimization
anneals α from its initialization rather than fitting it.

*Instrumentation.* Across 84 runs and 3,107 epochs the gradient in Eq. (14) was
negative in **0 epochs**, and α decreased monotonically in **84 of 84 runs** — the
predicted behavior exactly. At the restored early-stopping checkpoint α retains
between **36% and 96%** of α₀, so an emphasis of roughly 1.2–1.6 is active
throughout training; the endpoint is set by the optimizer step budget rather than
by the data (ρ(optimizer steps, α) = **−0.967**, p = 8×10⁻³⁶). Sweeping the
initialization over α₀ ∈ {0.127, 0.693, 2.127} produces three non-overlapping bands
of final values, [0.041, 0.114], [0.259, 0.629] and [1.138, 2.049]: α never leaves
the neighborhood of where it started.

*Correction and repeated comparisons.* We now treat α as a **fixed hyperparameter
selected on validation data**, as the reviewer's second option proposes, and we
repeated the affected comparisons under that protocol. The result changes the
paper's conclusion about S₃ in the paper's favor and against it in equal measure:
selected on validation, S₃ beats the plain Δ-series model on shock-region accuracy
on **4 of 4 networks by 3.09% on average, against 1.24% at the released weight**,
while its global error rises from +0.48% to +4.78%. The released annealed weight
was sitting where the component does little in either direction. The selection is
also criterion-dependent and unstable across seeds — validation global error
chooses small weights and validation shock error large ones (per-network means 0.05
against 1.48 on Abilene, 0.98 against 4.00 on KOSPO); GÉANT's global selection spans
the entire grid across seeds and KOSPO's shock selection sits at the grid maximum on
all five. We therefore report selected weights as ranges and treat the protocol, not
the value, as the contribution. S₂ is carried through the grid as an α-independence
control and is invariant in all 20 cells.

No such rescue is available for S₄–S₆: S₅ stays worse than S₂ on shock-region
accuracy on three of four networks, and S₆ on all four by 12.0%.

**Changes.** §III-D1 (base loss, initialization), new §III-D1a *"Why α is not
adaptive"* (derivation, instrumentation, the decision to fix α), §V-C1 *"The shock
weight, selected rather than annealed"*, Fig. S-1, Tables S-V and S-VI, and
§S-III-A/B of the supplementary material. The word "adaptive" is no longer used as
a claim; where the learned parameterization appears it is labeled the *released
configuration*.

---

## R1.2 — The same weighting applied to Gaussian NLL

> Applying the same learnable weighting to Gaussian negative log-likelihood introduces another problem. The loss in (23) can be negative. If the mean NLL over shock observations is negative, increasing α can reduce the objective without bound; clamping log-variance does not bound α. Explain how this behavior is prevented and whether it occurred in S5. Report numerical diagnostics and sensitivity to initialization. The interpretation of S3–S6 depends on showing that the weighting objective is well-defined and behaves consistently across point-loss and likelihood-based training.

**Response.** The reviewer is right that nothing in the released formulation
prevents the divergence. We say so plainly rather than claiming a safeguard that
does not exist.

For S₅ the base loss is the Gaussian NLL of Eq. (25), which may be negative; Eq. (14)
then has no fixed sign, and a sufficiently negative mean shock-sample likelihood
would drive α upward without bound. Clamping log σ² to [−10, 10] bounds the variance
but not α, and no penalty or projection acts on a.

*Did it occur?* No. Over **1,137 S₅ epochs the mean shock NLL was positive in every
one, with a minimum of +2.109**. We report this as an empirical observation, not a
structural guarantee.

*Sensitivity to initialization* is reported with R1.1: three initializations give
three non-overlapping bands of endpoints under point loss, and the same sweep is
reported for the likelihood-trained stages.

*The remedy.* Fixing α as a validation-selected constant takes it out of the
optimizer altogether, so neither the collapse of Eq. (14) nor the unbounded growth
it loses when the base loss may be negative can occur. The weighting then means the
same thing under point and likelihood training, which is the consistency the
reviewer asks for as the precondition for interpreting S₃–S₆.

**Changes.** §III-D1a, final two paragraphs; diagnostics in §S-III-A.

---

## R1.3 — Headroom–benefit coupling

> The headroom–benefit association remains difficult to separate from mathematical coupling. Headroom contains the level-model error, while relative benefit contains that same error in both its numerator and denominator. The authors acknowledge this limitation, which is appropriate, but statistical significance does not establish that the association provides useful mechanism-selection information. Add a null or permutation analysis that retains this shared-error structure, and evaluate whether a validation-derived headroom measure predicts benefit on a later period. Also distinguish exceeding the development-period naive scaling reference from being worse than an actual naive forecast on the test period; Fig. 2's caption currently implies the latter.

**Response.** All three requests are implemented, and the second one overturns the
original claim.

*Permutation null with the shared structure retained.* New §V-B1 permutes E_Δᵢ
across series within each network while holding E_levelᵢ fixed, which destroys any
genuine relation between the two models' errors and preserves the shared denominator
exactly. Its distribution is centered at **ρ = 0.046** with a 95% range of
[−0.130, +0.211], against an observed within-network ρ = 0.448 that lies far outside
it (permutation p < 5×10⁻⁴). The arithmetic alone therefore accounts for roughly one
tenth of the association. Two contrasts that share no term with ℋᵢ fall on the null
as expected (p = 0.30 and 0.35), which validates the construction. **The reviewer's
specific mechanism is real but small.**

*Does it transfer out of period?* **No, and this is the finding that changes the
paper.** New §V-B2 replaces retrospective headroom with a prospective ℋᵢᵛᵃˡ
computed entirely on the held-out monitoring slice, so predictor and outcome share
no observation. The within-network association falls from **ρ = 0.448
(p = 1.9×10⁻⁵) to ρ = 0.210 (p = 0.056)** — no longer significant at the conventional
level — and the two-descriptor model from R² = 0.457 to 0.187. The drop is larger
than the permutation null alone and is attributable to headroom's own
period-to-period instability: development-period headroom predicts test-period
headroom at only ρ = 0.335. The association is consequently reported as a
**within-period description, not a predictive relationship**.

*What does transfer* is weaker but directly usable, and we now present only that:
development-period headroom predicts test-period benefit at ρ = 0.416
(p = 8.2×10⁻⁵), and applying a threshold at ℋᵢᵛᵃˡ ≥ 1 as a deployment rule gives
**7 of 7 selected series improved on the test period, precision 1.000 against a base
rate of 0.643**, with a median gain of 18.6% against 0.9% for the rejected series
(p = 1.9×10⁻⁵). Recall is low by construction; we present the rule as a conservative,
high-precision switch-over filter rather than a general predictor.

*Fig. 2's caption* has been rewritten. It now states that the vertical line marks
MASE-1 = 1, which is the one-step MASE at which the level model's test-period error
equals the **development-period naive scaling reference** of Eq. (37); that this is a
scaling landmark, not a comparison against a forecast evaluated on the test period;
and that the two differ whenever the test period is easier or harder than the
development period. Actual test-period persistence and seasonal-naive forecasts are
reported separately in Table S-IV. §V-A adds the matching sentence in the body:
*a MASE-1 below one does not mean the model beats persistence on the test period*.

**Changes.** §V-B1, §V-B2, Table IV, the Fig. 2 caption, §V-A paragraph four, and
§S-II of the supplementary material.

---

## R1.4 — Controls that establish the value of uncertainty specifically

> The decision-cost gains need controls that establish the value of uncertainty specifically. S6 shrinks the predicted change toward zero, so it lowers forecasts of increases and raises forecasts of decreases. Its benefit under a large underprediction penalty may therefore depend on the direction of predicted changes rather than on informative uncertainty. Compare S6 with persistence, validation-tuned constant shrinkage, shuffled uncertainty, and an appropriate cost-aware forecast. For the asymmetric linear cost in (35), a relevant benchmark is a conditional quantile at c_under/(c_under + c_over). Explain why the inference parameters are selected using global MAE while the claimed operational benefit concerns asymmetric cost, and include cost-selected alternatives.

**Response.** Every control was run, and together they remove the case for S₆. We
report that outcome.

*The cost-optimal quantile.* New §III-H derives it: under the piecewise-linear cost
of Eq. (38) the optimal point forecast is the q-th predictive quantile with
q = c_under/(c_under + c_over) = κ/(κ+1) (Eq. 32), available in closed form under
the Gaussian law of Eq. (22) as Eq. (33), with σˡᵉᵛᵉˡ = σ̂ · s_target converting the
predictive standard deviation to the level scale. **It requires no retraining and
uses the same S₅ predictive distribution as S₆**, so the comparison is between
decision rules applied to one forecaster. At κ = 1 it reduces to the ungated S₅
median, which we assert as a construction check.

The quantile **dominates S₆**: −17.5% at 5:1 and −40.0% at 10:1 against S₆'s −7.6%
and −8.7%. On the shock subset it wins on all four networks at every ratio from 2:1
upward (−9.1%, −28.7%, −43.1% at κ = 2, 5, 10), where **S₆ is in fact more expensive
than the plain mean forecast** (+7.1, +3.9, +1.2 and +0.0% at κ = 1, 2, 5, 10,
significantly so at the first three).
Across the full grid S₆ is significantly cheaper than a control in 6 of 24
rule–ratio cells and significantly more expensive in 14.

We state the resulting claim at its true width rather than broadly: at κ = 5 the
pooled margin over S₆ is not significant (−9.3%, p = 0.35) because GÉANT and KOSPO
favor S₆ there, and at κ = 2 the quantile is globally *worse* (+9.2%). **The claim
the paper now makes is the narrower one: for rare-event decisions at any meaningful
asymmetry, and for global decisions at strong asymmetry, the quantile is the better
rule.**

*Persistence, constant shrinkage, shuffled uncertainty.* Table S-VIII adds all four
controls. S₆ clears the floor — it beats test-period persistence by 7.9–15.9%
globally, and the uncertainty *ordering* carries information, since permuting it
removes most of the gain (−2.9 to −8.7% becomes −0.7 to −0.3%). But the best constant
shrinkage stays near **0.64 for every κ from 1 to 10**: shrinkage simply does not
respond to asymmetry, because contracting the predicted change toward zero reduces
its magnitude without displacing it in the direction the loss rewards. Notably, the
one network on which S₆ looks strongest, KOSPO at −26 to −29%, is the network whose
predictive distribution is **worst** calibrated, which weakens rather than supports
the case for it.

*Why global MAE was used to select (γ, τ_σ), and cost-selected alternatives.* The
reviewer's objection is stated in §III-G before the results are read: γ and τ_σ were
selected on a *symmetric* criterion while the claim concerns an *asymmetric* cost.
New §S-V-A gives the rule its fairest hearing by selecting (γ, τ_σ) on the asymmetric
cost itself. The criterion **does** matter — at κ = 10 the two validation surfaces
rank the grid with Spearman 0.873, −0.730, 0.727 and −0.462 on Abilene, CESNET, GÉANT
and KOSPO, in opposite directions on two of them — but it buys almost nothing:
−0.64% of global cost and a significant **+0.46% on the shock subset**, i.e. worse
where the claim is made. Widening the grid from 3 × 3 to 7 × 6 changes the selected
values substantially and the outcome hardly at all, leaving the quantile ahead by
−32.2% globally and −43.1% on shocks. A margin that moves by at most 1.1 percentage
points when the grid grows fivefold is not a property of the grid.

*What the residual advantage actually is.* New §S-V-B splits S₆'s reduction by the
sign of the predicted change. The predicted-**decrease** subset accounts for
**118%** of S₆'s total reduction at κ = 10 — the excess being damage done on the
other half — rising with asymmetry (87, 108, 116, 118% at κ = 1, 2, 5, 10) and
uniform across networks (+3.2, +3.7, +3.0, +3.4%). A constant shrinkage, which
receives no uncertainty input whatsoever, reproduces the signature. Under cost-based
selection the share rises to 111–233%. **We therefore do not claim that S₆ extracts
decision value from uncertainty.**

**Changes.** New §III-H (derivation), §III-G final paragraph (the two properties
stated before the results), §V-D3 *"Decision-oriented value and the choice of
decision rule"*, new §V-D4 *"Why the remaining advantage is not uncertainty"*,
Table S-VIII, and §S-V-A/B. Fig. 1 and its caption were updated so the
inference-time block shows the adopted rule and S₆'s retained role as an ablation.

---

## R1.5 — Training objective, prediction scale, and proper scores

> The uncertainty evaluation needs a more precise account of the training objective and prediction scale. Shock-weighted NLL emphasizes outcomes selected using the future target, so it need not estimate the original conditional distribution in the same way as ordinary unweighted likelihood training. Include an unweighted heteroscedastic baseline to distinguish uncertainty-model limitations from weighting effects. Section III-F also states that the mean is inverse-transformed while standard deviation remains in standardized target space. Provide the interval-construction formula and confirm that errors and interval widths use consistent units. Report interval width and a proper probabilistic score alongside coverage, rather than assessing calibration through coverage alone.

**Response.**

*Interval construction and units.* §V-D now gives the formula explicitly: central
(1−a) intervals are ŷₜ₊ₕ ± Φ⁻¹(0.5 + (1−a)/2) σ̂ₜˡᵉᵛᵉˡ, with the predictive
standard deviation converted to the level scale by σˡᵉᵛᵉˡ = σ̂ · s_target exactly as
in Eq. (33). Errors and interval widths are therefore in the same display units; the
standardized residual has standard deviation 1.02, 0.82, 0.97 and 2.08 over all
targets, which confirms the two are on one scale.

*Unweighted heteroscedastic baseline.* Added. Against the same configuration with
α fixed at zero, the **released weighting beats α = 0 on all four shock-region
metrics on four of four networks**, while widening intervals everywhere. This
separates the two effects the reviewer asks to separate: the shock-region
miscalibration is a limitation of the uncertainty *model*, not an artifact of the
weighting.

*Proper scores and widths, not coverage alone.* §V-D1 reports the interval score and
the continuous ranked probability score, each against the constant predictive
standard deviation that minimizes the same score on the same subset — so the
reference faces the same selection (see also R2.2). Over all targets the interval
score favors the heteroscedastic model in **34 of 40** network–seed cells
(p = 8.4×10⁻⁶) while CRPS is indistinguishable (19 of 40, p = 0.87). **On the shock
subset both strictly proper scores reject it in 0 of 40 cells** (p = 1.8×10⁻¹²).
Because the constant reference is fitted on the evaluation subset itself, this result
is not explained by outcome-conditioned selection.

*Why the variance head's selection is a by-product.* §IV-B now states that early
stopping monitors validation point error for every stage, so the variance head is
never selected on a criterion of its own: the checkpoint minimizing validation MAE is
restored, and whatever σ that checkpoint produces is the one evaluated. Selecting on
validation NLL or CRPS would be the natural remedy and would require re-running the
ladder; we state this as a limitation rather than claim it is addressed.

**Changes.** §V-D opening paragraphs (formula, units), §V-D1 *"Proper scores"*,
§IV-B, and §S-IV-A of the supplementary material (per-network scores, interval
widths, and the unweighted α = 0 comparison).

---

## R1.6 — Cumulative comparisons do not isolate mechanisms

> The cumulative comparisons support conclusions about the evaluated sequence, but do not fully isolate the mechanisms. The manuscript explicitly recognizes this distinction. Nevertheless, statements about the effects of auxiliary learning, uncertainty, and risk conditioning should remain conditional on the preceding configurations. Add selected standalone or crossed controls, particularly heteroscedastic regression without the auxiliary shock head and without adaptive weighting. For S2, compare changed inputs and changed targets separately, including a level-input model with a residual output anchored at the last observation. This would clarify whether gains arise from differenced inputs, residual target learning, or both.

**Response.** Both designs were run, and both hold fixed everything the cumulative
ladder otherwise changes.

*Crossed factorial.* New §III-J3 crosses the three shock-aware components — the shock
weighting, the auxiliary head, and the heteroscedastic objective — in a 2 × 2 × 2
design that contains the four cells the ladder visits and the four it does not. One
confound is removed first: the released ladder changes **backbone** with the
component, using the plain recurrent forecaster for S₂ and S₃ and the multi-head
network for S₄ and S₅. All eight factorial cells therefore use the multi-head
network, with the outputs a cell does not use left unread, so the factorial varies the
components and nothing else. Result: the shock weighting costs **+1.16% of global
MAE** (p = 4.9×10⁻⁵), the head **+1.46%**, the heteroscedastic objective alone
**+5.04% of shock-region MASE-1** (p = 4.2×10⁻⁴), and **none of the three two-way
interactions is significant**. The cumulative ordering therefore does not rescue any
component through its companions.

*Input/target decomposition for S₂, including the anchored residual control.* Setting
the two representations independently gives four cells — level input with level
target, Δ input with Δ target, and the two mixed combinations — scored on identical
test targets. **The gain belongs to the predicted quantity, not the inputs.**
Differencing the *target* alone, with the level window unchanged, recovers 27%, 35%
and 52% of the gap on KOSPO, Abilene and CESNET and beats S₂ outright on GÉANT;
differencing the *input* alone is destructive everywhere. This **is** the matched
residual control the reviewer asks for in R1.10, and NLinear — a linear map on the
level anchored at the last observation — recovers 75.3% of the KOSPO gap by the same
mechanism.

*Conditionality of the surviving statements.* The statements about auxiliary
learning, uncertainty and risk conditioning are now phrased against what the controls
support. The conclusion states that none of the three improves either metric on the
primary series and no interaction is significant, so they should be credited only
with what the 84-series evidence supports.

**Changes.** New §III-J3 *"Component Isolation"*, §V-A paragraph three
(input/target decomposition), §V-C final paragraph (factorial), §S-II-C and §S-III-C
of the supplementary material, and the corresponding qualifications in §VI.

---

## R1.7 — Dependence structure, network weighting, and multiplicity

> The dependence structure needs stronger treatment in the statistical analysis. Fifty-eight of the 84 eligible series come from CESNET, and multiple series may share the same network events. Averaging across seeds correctly avoids counting each seed as another series, but does not make the series independent. The qualification of series-level tests as consistency measures is helpful; however, the significance claims in the abstract and conclusions still need supporting sensitivity analyses. Report per-network effects, equal-network-weighted summaries, and leave-one-network-out results. Where feasible, use temporally aligned block resampling that preserves shared events. Also address multiplicity across configurations, horizons, thresholds, and association analyses.

**Response.** All five analyses were run. **The Δ-series claim strengthens under
equal-network weighting and survives every resampling scheme we tried**; a different
claim in the paper does not survive, and we report that too.

*Per-network effects and equal-network weighting.* Equal network weighting raises the
global benefit from a pooled median of 1.33% to **3.99%, positive on four of four
networks**, with a cluster bootstrap over networks giving [+0.91, +7.07].

*Leave-one-network-out.* Reported throughout. It is decisive for the auxiliary head
and the heteroscedastic objective: **neither survives the removal of CESNET**
(p = 0.845 globally, 0.327 on shocks), and the shock-region cluster bootstrap over
networks includes zero. Those two results are consequently reported as
CESNET-specific rather than general.

*Dependence and temporally aligned block resampling.* A Kish effective count gives
about 41 independent series in place of 84, at which the pooled sign test reads
p = 0.117 rather than 0.012. Because that correction is conservative rather than
exact, we also resample **contiguous blocks of time on a per-network calendar, which
preserves same-moment dependence between series** — the structure the reviewer
identifies. The conclusion survives: over block lengths from 1 to 48 observations the
equal-weight median holds at +3.99% with interval [+2.42, +5.29] and p ≤ 0.0005
throughout, and the positive fraction holds at 0.643 with interval [0.560, 0.702],
excluding 0.5 at every length. On the shock subset the same bootstrap gives −1.33%
with intervals spanning zero, consistent with the absence of a shock-region advantage.

*The claim that does not survive.* Seed-level and network-level intervals answer
different questions, and we now report both side by side wherever the design permits.
In display units the S₁ → S₂ step moves KOSPO from 165 to 69.3 (−58.0%) but Abilene,
CESNET and GÉANT by only 8.4, 3.1 and 9.3%, so the pooled −19.6% is the mean of
{−8, −3, −9, −58}% rather than a typical effect. Over matched seeds that step is
−19.56% with interval [−26.85, −12.27]; weighted once per network it is the same
point estimate with interval **[−60.44, +21.32]**. **No cumulative contrast that is
significant at the seed level remains so at the network level** — zero of six. We
therefore report the seed-level interval as run-to-run variability and phrase the
contributions against the network-level one.

*Multiplicity.* Addressed with Benjamini–Hochberg across families, with adjusted
values reported alongside raw ones. We also state the exact small-sample floors where
they matter: two-sided exact sign and Wilcoxon tests cannot return a p-value below 0.0625 at
n = 5 seeds or below 0.125 at n = 4 networks, so a non-significant rank test at
those sizes is uninformative and the paired t-test with intervals, or the bootstraps
above, are reported instead.

**Changes.** §III-J2 *"Statistical Analysis"* (replication units, exact floors,
multiplicity), §V-A1 *"Dependence, replication unit, and what carries the benefit"*,
§S-II-A and §S-II-B of the supplementary material, and revised significance language
in the abstract and §VI.

---

## R1.8 — Validation of the contamination procedure

> The contamination procedure needs validation in a study specifically concerned with rare shocks. Values exceeding 25 or 100 times a median may be corrupted observations, but large magnitude alone does not establish corruption. Specify the period used to estimate the medians, provide the flagged timestamps and evidence supporting their removal, and report results with and without the mask. Explain whether removed observations create gaps or compress the time axis, since this affects differencing and horizon construction. For CESNET, describe the treatment of missing records and documented monitoring interruptions. Applying the same mask to every model ensures consistency, but does not establish that the retained shock population represents the intended task.

**Response.**

*Period used for the medians.* Now stated: the medians are taken over the positive
observations of the **whole series** rather than the development period alone.
Because the rule is fixed before any model is fitted and every flagged target is
excluded from scoring rather than used, this does not place test information into
training — but we state plainly that a development-period median would be the
stricter choice.

*Evidence that this is corruption and not a shock.* The criterion is about
**simultaneity, not magnitude**, which is precisely the distinction the reviewer
draws. A single series reaching 25× its median is retained; only a timestamp at which
at least one quarter of the traffic matrix does so at once is condemned. The flagged
timestamps form **contiguous runs rather than isolated points**, consistent with
export faults rather than with traffic events. The complete list is released with the
preprocessing scripts.

*Results with and without the mask.* The mask's reach was quantified rather than
assumed: of the 84 shock-eligible series **exactly one loses any evaluable test
target** (84 of 1255 on one CESNET series), the other 83 lose none, and no primary
series loses any target at any horizon. **The mask therefore cannot account for any
reported effect.**

*Gaps versus time-axis compression.* Two mechanisms are now distinguished explicitly.
The dataset builders never interpolate a missing sampling bin — an empty bin is
dropped — so no fabricated value enters shock labeling; series are indexed by position
and a dropped bin leaves a difference spanning more than one nominal step. This is
rare: on the primary series the number of such pairs is 3, 0, 3 and 1 out of 757,
4032, 2698 and 6717 observations, and those differences are retained, so the shock
population is defined on the realized grid. The contamination rule is a separate
mechanism acting on present-but-implausible values, which are interpolated to keep the
grid regular and then excluded from scoring by the mask; an interpolated value
therefore never contributes a scored target.

*CESNET missing records and monitoring interruptions.* The published aggregates carry
no separate record of monitoring interruptions, so an interruption is indistinguishable
from an absent bin and is dropped the same way. We state this limitation rather than
imply the two are separated.

**Changes.** §IV-A paragraphs four to eight.

---

## R1.9 — Inconsistent accounting of experiments

> The accounting of experiments is inconsistent. Table III lists six trainable architectures, and Table IV lists four input-window settings per temporal resolution, giving 24 architecture–window combinations per network. Table V instead reports denominators of 50 and defines them as architecture–window combinations. Likewise, Section V-B refers to 20 network–architecture combinations, although four networks and six architectures would give 24. Reconcile these counts, identify exclusions, and provide an experiment manifest showing architectures, windows, series, seeds, and aggregation rules.  Clearly identify which population is plotted in Fig. 2 and used in each correlation or regression.

**Response.** The counts were reported in different parts of the paper as though they
described the same thing. They are now reconciled **once**, in one place, and derived
from the stored result files rather than transcribed.

- The per-dataset architecture grid spans **6 × 4 = 24** architecture–window
  combinations.
- The Δ-versus-level denominators are **5 × 10 = 50**: NLinear is excluded from the
  pooled figures and reported separately as the reparameterization control, which is
  the exclusion the reviewer identified.
- The architecture-level headroom analysis uses **5 × 4 = 20** cells for the same
  reason.
- The full grid is **4 × 4 × 6 × 2 × 10 = 1,920** fitted models.

Window sets are anchored on each dataset's seasonal period and differ accordingly:
{1, 12, 24, 48} hourly, {1, 7, 14, 21} daily.

*Experiment manifest.* New Table S-III enumerates every experiment block, its stored
artifact and its factor levels, **generated from the result files** by a script in the
repository rather than written by hand, so it cannot drift from the experiments again.

*Fig. 2's population.* The caption now states it exactly: each point is one of the 84
shock-eligible traffic series, at the **single architecture–window configuration
released for it**, with the ten seeds averaged; the four networks are distinguished by
marker; the abscissa is ℋᵢ = MASEᵢ,level of Eq. (10) and the ordinate B_Δᵢ of
Eq. (11). The populations used in each correlation and regression are named where each
is reported.

**Changes.** New §IV-B1 *"Experiment Manifest"*, Table S-III, the Fig. 2 caption, and
`tools/make_manifest.py` in the repository.

---

## R1.10 — Baseline weakness, naive forecasters, and the Informer label

> The benchmark needs stronger evidence that the observed representation gains are not primarily weaknesses of the level-model baseline. On the primary KOSPO series, NLinear already recovers approximately three-quarters of the gap between the level and change-based GRU models. This is an informative result, but it warrants matched residual controls and reporting of actual test persistence and seasonal-naive forecasts. A development-period scaling denominator does not replace these forecast comparisons. Also clarify the Informer implementation: Table III describes a Transformer with convolutional distillation, but does not identify the original ProbSparse attention or decoder design. Use the original method faithfully or label the implementation as a modified control.

**Response.**

*Matched residual control.* The x = level, y = Δ cell of the decomposition in R1.6
**is** that control, and §V-A now frames it against this objection: differencing the
target while leaving the input a level window recovers 27%, 35% and 52% of the gap on
KOSPO, Abilene and CESNET and beats S₂ outright on GÉANT. NLinear — a linear map on
the level anchored at the last observation — recovers 75.3% of the KOSPO gap by the
same mechanism. We draw the conclusion the reviewer's observation implies:
**KOSPO represents a high-headroom regime in which reparameterization is
particularly beneficial**, which is a conditional statement about the environment
rather than a claim for the Δ-series model.

*Actual test-period naive forecasts.* Persistence and a seasonal naive are now
evaluated **on the test period itself** and reported in Table S-IV, kept rigorously
separate from the development-period scaling reference of Eq. (37). The outcome is
reported even where it is unflattering: scored against test-period persistence,
**all six stages are significantly worse on GÉANT, and a seasonal naive beats every
stage on KOSPO's shock subset**. §III-I1 states that the two roles are not
interchangeable and that a MASE below one does not by itself establish that a model
beats a naive forecast on the test period.

*Informer.* Labeled a **modified control**, as the reviewer's second option directs,
and described precisely: it uses standard full self-attention in place of ProbSparse
attention, has no decoder — a linear head reads the final encoder state — and its
convolutional layer is applied at unit stride, so it does not perform the
length-halving self-attention distillation of the original design. It is included to
represent the attention-with-convolution family under the same training protocol as
every other entry, **not to reproduce or to benchmark against Informer**.

**Changes.** §III-I1 (Informer labeling and the two naive roles), §V-A paragraphs
three to five, Table S-IV, and §S-II-C/D of the supplementary material.

---

## R1.11 — Multi-horizon interpretation, label alignment, and shock counts

> The multi-horizon findings need clearer interpretation in physical time and in relation to the shock definition. H = 24 represents 24 hours for three datasets but 24 days for KOSPO. The manuscript appropriately notes daily seasonal alignment for the hourly datasets; present horizon conclusions separately by temporal resolution and include suitable seasonal references. Specify how the one-step shock label is aligned with the H-step target, and distinguish endpoint shock error from forecasting shocks occurring anywhere within the intervening horizon. Report the evaluable shock counts for every horizon and threshold, including how eligibility changes after masking and window construction.

**Response.**

*Physical time.* New §III-I2a states it plainly: H is a **step count, not a
duration**. H = 24 is one day on the three hourly networks and **twenty-four days on
the daily enterprise series, where it is 3.4× longer than that series' own 7-step
input window**. On the hourly datasets H = 24 also coincides with the daily seasonal
cycle, so the long-horizon scaling reference, headroom and Δ-series benefit are all
read against a seasonally aligned lag. Horizons are **not compared across
resolutions**, and §V-E states that the re-emergence of the global benefit at H = 24
should be interpreted in conjunction with this periodic alignment rather than
attributed solely to increasing horizon.

*Label alignment.* New §III-I2b specifies it exactly: the label carried by an H-step
target at time t + H is the final one-step change *into* that timestamp, zₜ₊ₕ(τ),
and **not** a property of the H-step change Δ_H y_t that the model predicts. The
consequence is stated plainly: at H = 24 the model is asked to predict a twenty-four
step movement while the shock subset is selected by whether the single step
immediately before the target was large.

*Endpoint versus within-horizon.* We quantified the gap rather than asserting it. The
overlap between the two definitions — endpoint label versus Δ_H y_t itself exceeding τ
standard deviations — falls from **1.000 at H = 1 (where they coincide by
construction) to between 0.015 and 0.283 at H = 24**. We therefore **score both
populations from one set of fits** rather than defending one. The within-horizon
definition covers 61.0, 55.9, 44.5 and 17.7% of all evaluable targets at H = 24
against 10, 32, 25 and 37 targets under the endpoint definition. **Of the 60
network–horizon–threshold cells, 11 change sign between the two.** At H = 24 on KOSPO
they disagree with significance on both sides and with non-overlapping intervals: the
endpoint population says the reformulation costs 8.34% of shock-region accuracy
(p = 2.0×10⁻⁵), the within-horizon population that it gains 8.67% (p = 0.0056). We
report the endpoint definition as the primary one because it is the harder test and
the one aligned with the forecast target, and we verified that the two coincide
exactly at H = 1 as a construction check. Long-horizon shock-region results are
accordingly interpreted as **performance on targets preceded by a large single step,
not as shock forecasting at that horizon**.

*Evaluable shock counts.* Reported with every shock-region figure. At H = 24 the
counts fall with the threshold — 70, 32, 10 and 5 on Abilene and 16, 10, 9 and 5 on
KOSPO at τ = 1.5, 2.0, 2.5 and 3.0 — so **12 of the 48 network–horizon–threshold
cells rest on fewer than ten observations**, and we say so wherever those cells are
read. §IV-A states how eligibility changes after masking and window construction.

**Changes.** New §III-I2a and §III-I2b, §V-E, Table V, Table S-VII, and the shock-count
reporting throughout §V.

---

## R1.12 — Reporting and release

> The reporting should make the principal results independently reproducible and easier to assess. Provide absolute global and shock errors, paired effect estimates with uncertainty, the additional scale-normalized metrics described in Section III-I, and per-network asymmetric-cost values. State whether cost reductions are averaged per series, per network, or after pooling observations. The median global representation gain of 1.33% and shock-aware gain of 1.02% particularly require uncertainty estimates to establish practical importance. Release code, series identifiers, date ranges, dataset versions, preprocessing masks, exact seed sets, model configurations, and selection results. Clarify the base point loss and how variance predictions are selected when early stopping uses point error. Remove the remaining template placeholders and simplify the dense figures.

**Response.**

*Absolute errors, in each dataset's own display units.* §V-A reports them, with the
scaling constants stated (1 for KOSPO, already in gigabytes; 10⁹ for Abilene and
CESNET; 8888.89 for GÉANT, converting 100-second bitrate samples), and notes that
magnitudes are comparable within a network but not between networks, so cross-network
comparison uses scale-free metrics.

*Paired effect estimates with uncertainty, including for the two medians named.*
Both replication intervals are reported for the S₁ → S₂ step: −19.56% with
[−26.85, −12.27] over matched seeds, and the same point estimate with
[−60.44, +21.32] weighted once per network. The equal-network median of 3.99% carries
a cluster bootstrap of [+0.91, +7.07] and the block bootstrap of [+2.42, +5.29]. As
R1.7 records, this is also what showed that **no cumulative contrast significant at
the seed level survives network-level replication** — the practical-importance
question the reviewer raises, answered against the paper.

*Scale-normalized metrics of §III-J1.* Reported: sMAPE falls 8.32 → 3.66 on KOSPO
against 5.21 → 4.77, 23.32 → 22.43 and 20.10 → 16.48 elsewhere; nMAE falls
8.11 → 3.40% against 5.19 → 4.76, 23.74 → 23.01 and 15.63 → 14.17%; seasonal MASE
falls 1.806 → 0.758 on KOSPO and by 0.03 or less elsewhere. Three independent scale
normalizations agree with the MASE ordering, so it is not an artifact of that
denominator.

*Per-network costs and the averaging convention.* §V-D3 states the convention
explicitly — costs are averaged over observations within a network–seed cell and then
over cells, so each series contributes equally and none dominates through its test
length — and every cost figure in that section follows it. Per-network values are
given in the text (at κ = 10 the quantile reduces global cost by 52.7, 40.2, 25.7 and
41.2% on Abilene, CESNET, GÉANT and KOSPO against 1.1, 2.6, 1.8 and 29.4% for S₆) and
in full in Table S-VIII.

*Base point loss and variance selection.* The base point loss is the squared error on
the standardized target (§III-D1). §IV-B states that early stopping monitors
validation point error for every stage including the heteroscedastic ones, so the
variance head is never selected on a criterion of its own — see R1.5.

*Release.* An availability statement before the references gives the repository, and
`RELEASE.md` there enumerates series identifiers, date ranges, dataset versions,
preprocessing masks, model configurations, seed sets and selection results — the
eight items listed. The repository also contains the full 1,920-row result grid, the
timestamps removed by the contamination rule, the per-epoch α traces of all 84
diagnostic runs, and a verification script that re-derives every number quoted in the
text from the stored files. The three public benchmarks are redistributed as the
scripts that rebuild them from their original sources. The enterprise backbone
measurements (KOSPO) are proprietary operational data and cannot be released; that
series and the per-observation prediction dumps are therefore omitted, and all results
depending on it are reported alongside the three public networks so the public portion
is independently reproducible.

*Template placeholders.* All removed; none remain in the manuscript.

*Dense figures.* Fig. 3 was simplified and its caption now states the sign convention
directly. Figure label and legend sizes were increased throughout — see R2.3.

**Changes.** §III-J1, §IV-B, §V-A, §V-D3, the availability statement, Tables S-IV and
S-VIII, and §S-I and §S-II-B of the supplementary material.

---

## Requested reference

> The following reference would strengthen the decision-oriented forecasting discussion: Tilmann Gneiting, "Making and Evaluating Point Forecasts", Journal of the American Statistical Association, vol. 106, no. 494, pp. 746–762, 2011. DOI: 10.1198/jasa.2011.r10138.

**Response.** Added as reference [1] and cited in §III-H, where it supports exactly
the point the new decision rule rests on: under a piecewise-linear asymmetric loss the
optimal point forecast is a predictive quantile rather than a shrunk mean. We are
grateful for the pointer, which sharpened the framing of §III-H and §V-D3.

---

# Reviewer 2

## R2.1 — Justification of the adaptive shock weight

> The adaptive shock weight needs justification. In Equation (12), minimizing a nonnegative forecasting loss also pushes the shock weight toward zero. With the Gaussian NLL in Equation (24), negative loss values may instead encourage it to increase. The Authors should specify the base loss, report how the weight changes during training, and compare the learned weight with fixed or validation-selected values.

**Response.** We agree, and both halves of the reviewer's diagnosis are now derived
and instrumented in the paper. The base loss is stated at Eq. (13) (squared error on
the standardized target, α = softplus(a), a₀ = 0). §III-D1a derives the nonnegative
gradient under point loss and the loss of that sign guarantee under the Gaussian NLL,
where α could in principle grow without bound; we report that the mean shock NLL was
positive in all 1,137 S₅ epochs, so the divergence did not occur, while stating that
this is an empirical observation and not a structural guarantee.

How the weight changes during training is reported in full: the gradient was negative
in 0 of 3,107 epochs, α decreased monotonically in 84 of 84 runs, and it retains
36–96% of its initialization at the restored checkpoint, with the endpoint set by the
optimizer step budget (ρ = −0.967).

Comparison with fixed and validation-selected values is now the paper's primary
treatment rather than a supplement: α is reported as a sweep at fixed values with the
epoch budget held constant, and then as a hyperparameter selected on the held-out
slice. Selected that way, S₃ beats the plain Δ-series model on shock-region accuracy
on four of four networks by 3.09% against 1.24% at the released weight, while global
error rises from +0.48% to +4.78%.

This comment and Reviewer 1's points 1 and 2 are answered together; please see R1.1
and R1.2 for the complete treatment.

**Changes.** §III-D1, §III-D1a, §V-C1, Fig. S-1, Tables S-V and S-VI, §S-III-A/B.

---

## R2.2 — Low shock coverage need not indicate miscalibration

> Low interval coverage during shocks does not necessarily indicate poor calibration. Since shocks are selected from the observed outcomes, even a correct predictive distribution may have low coverage on this subset. The Authors should distinguish missed extreme observations from miscalibration and support the conclusions with appropriate probabilistic evaluation.
>
> *(from the following paragraph of the same review:)* The Authors should also specify whether x_t in Equation (31) denotes level or differenced inputs.

**Response.** This is a selection-effect objection and it is correct as stated; our
original conclusion did not distinguish the two cases. §V-D1 now makes the
distinction explicit — "coverage alone cannot settle whether this is miscalibration,
because the shock subset is selected by the outcome being extreme; a correctly
calibrated forecaster would also under-cover such a subset" — and settles the question
with evaluation that is immune to the objection rather than with coverage.

**The construction is the key point.** Each strictly proper score is computed against
the **constant predictive standard deviation that minimizes that same score on the
same subset**. The reference therefore faces exactly the same outcome-conditioned
selection as the model under test. Over all targets the interval score favors the
heteroscedastic model in 34 of 40 cells (p = 8.4×10⁻⁶) and CRPS is indistinguishable
(19 of 40, p = 0.87); **on the shock subset both scores reject it in 0 of 40 cells**
(p = 1.8×10⁻¹²). Because the constant reference is fitted on the evaluation subset
itself, the shock-region result **cannot** be explained by outcome-conditioned
selection — which is the defense coverage alone would have invited. Coverage figures
are retained as description (0.922–0.964 overall, falling to 0.575, 0.597, 0.240 and
0.150 on shock targets) but no longer carry the conclusion.

*xₜ in Eq. (35), which the reviewer cites as Eq. (31).* Now specified in §III-I2: the input window is
xₜ = [Δ_H y_{t−W+1}, …, Δ_H yₜ] — it carries the **same H-step differenced
representation as the target**, not the raw level and not the one-step difference —
while S₁ uses the corresponding level window xₜ = [y_{t−W+1}, …, yₜ]. §S-II of the
supplementary material reports what happens when the two are set independently.
Table I was also added as a summary of notation (see R2.4).

**Changes.** §V-D1, §III-I2, Table I, §S-IV-A.

---

## R2.3 — Figure labels and legends

> Finally, the Authors should clarify "MASE-1" in Fig. 2. Small figure labels and legends should be enlarged.

**Response.** Both addressed.

*"MASE-1".* Defined on first use and in Table I: MASE-1 is the one-step MASE of
Eq. (37), i.e. MASE computed at H = 1 with the development-period in-sample naive
error as denominator. Fig. 2's caption now states that its abscissa is
ℋᵢ = MASEᵢ,level of Eq. (10) and that the vertical line marks MASE-1 = 1, the point
at which the level model's test-period error equals that development-period reference
— not a comparison against a test-period forecast (see R1.3).

*Label and legend sizes.* The cause was not the nominal font sizes but their
interaction with placement: the figures were drawn at six to seven inches and placed
in a 3.5-inch column, so a 9 pt tick label rendered at roughly 5 pt. Raising the
rcParams alone could not fix this, because the drawing code passes explicit font-size
arguments that override the defaults. The figure generator now raises the rcParams
**and** scales every explicit font-size argument, preserving the size hierarchy, at a
default scale of 1.45. Two consequential problems were fixed in turn: enlarging the
text clipped Fig. 3's axis labels, so a trailing clause the caption already states is
now dropped from long labels; and Fig. S-2's legend collided with the right panel's
ticks, so the panels were widened and the legend tightened. All figures were
regenerated and verified by rendering the compiled pages and reading them at print
size.

**Changes.** Figs. 2, 3 and S-1–S-3 regenerated; Fig. 2 caption; Table I;
`tools/make_paper_figures.py`.

---

## R2.4 — Table of symbols

> A table summarizing the main symbols and their definitions would help readers follow the formulation.

**Response.** Added as **Table I, "Summary of Notation"**, placed at the opening of
§III and cited there, so it precedes the formulation it supports. It collects the
symbols used throughout in two columns — series levels and changes, input windows and
horizons, headroom and benefit, the shock indicator and threshold multiplier, the
shock weight, the risk factor and its parameters, the cost-optimal quantile, the
under- and over-prediction unit costs and their ratio, and the shock subset — each
with the equation in which it is defined.

**Changes.** New Table I; §III-A opening sentence.

---

## R2.5 — Code and data availability

> A code and data availability statement would also improve reproducibility.

**Response.** Added before the references. It gives the repository, and points to
`RELEASE.md` there, which enumerates series identifiers, date ranges, dataset
versions, preprocessing masks, model configurations, seed sets and selection results.
It also states what cannot be released: the enterprise backbone measurements (KOSPO)
are proprietary operational data, so that series and the per-observation prediction
dumps are omitted, while the three public benchmarks are redistributed as the scripts
that rebuild them from their original sources. Please see R1.12 for the full
enumeration of released artifacts.

**Changes.** Availability statement before the references.

---

## R2.6 — Headroom check, decision baselines, and experimental counts

> The headroom analysis also requires a stronger check. Headroom and relative benefit both contain the level-model error, which can create a positive association by construction. Although this limitation is acknowledged, the relationship remains a central finding. An independent headroom measure or a null comparison is needed before drawing conclusions about its usefulness for model selection. [...] The decision-oriented results need additional baselines. S6 moves predictions toward persistence, so its gains may come from shrinkage rather than uncertainty information. Comparisons with persistence, constant shrinkage selected on validation data, and a cost-aware quantile forecast would help assess this. Cost reductions should also include uncertainty estimates, with all methods evaluated under the same selection protocol. [...] The experimental counts need clarification. The Authors should identify which models, windows, and seeds enter each analysis. Network-balanced results would also be useful, since CESNET accounts for 58 of the 84 eligible series.

**Response.** The reviewer asks for both remedies on headroom, and we implemented
both.

*Null comparison.* The permutation null of §V-B1 retains the shared-error structure
and is centered at ρ = 0.046 against an observed 0.448, so construction accounts for
roughly one tenth of the association.

*Independent headroom measure.* ℋᵢᵛᵃˡ of Eq. (12) is computed entirely on the
held-out monitoring slice, so predictor and outcome share no observation. **Under it
the association is no longer significant (ρ = 0.210, p = 0.056)**, and we have
withdrawn the claim that headroom is a general predictor. What we retain is the
narrower, prospectively validated statement the reviewer's test licenses: a threshold
at ℋᵢᵛᵃˡ ≥ 1 selects, in advance, series on which the reformulation pays, at
precision 1.000 against a base rate of 0.643 and with deliberately low recall. See
R1.3.

*Decision baselines.* Persistence, validation-selected constant shrinkage, shuffled
uncertainty and a cost-aware quantile are all now compared, under a common protocol,
in Table S-VIII and §V-D3/§V-D4. The outcome is that the cost-optimal quantile
dominates S₆, the best constant shrinkage sits near 0.64 for every κ, and the residual
advantage of S₆ is directional rather than informational. **Cost reductions are
reported with uncertainty** and all methods are evaluated under the same selection
protocol, including a variant in which S₆'s parameters are selected on the asymmetric
cost itself. See R1.4.

*Experimental counts.* Reconciled and derived from the stored results: 6 × 4 = 24
architecture–window combinations per dataset; 5 × 10 = 50 for the Δ-versus-level
figures, with NLinear excluded and reported separately; 5 × 4 = 20 architecture-level
cells; 1,920 fitted models in the full grid. Table S-III is the manifest, generated
from the result files. See R1.9.

*Network-balanced results.* Added throughout, and they matter in both directions.
Equal-network weighting raises the Δ-series benefit from 1.33% to **3.99%, positive on
four of four networks** — the claim strengthens. It also removes two others: neither
the auxiliary head nor the heteroscedastic objective survives the removal of CESNET,
and both are now reported as CESNET-specific. See R1.7.

**Changes.** §V-B1, §V-B2, Table IV, §V-D3, §V-D4, §IV-B1, §V-A1, Tables S-III and
S-VIII, and §S-II and §S-V of the supplementary material.

---

## Closing

We are grateful to both reviewers. The revision is substantially different from the
submitted version: three claims have been withdrawn, two have been strengthened under
the sensitivity analyses that were requested, and the decision-oriented section has
been restructured around a rule we did not originally propose. We believe the paper is
more useful for having been corrected in these ways, and we hope the reviewers find
that the conditional framing it now defends is supported by the evidence as reported.

Yours sincerely,

**Seok Woo Park**, on behalf of all authors
Corporate Research and Development Laboratory, JLT Company, Ltd. — `swpark@jltx.ai`

Corresponding authors: Hyung-Jin Kim (`kim@jbnu.ac.kr`), In-Ho Ra (`ihra@kunsan.ac.kr`)
