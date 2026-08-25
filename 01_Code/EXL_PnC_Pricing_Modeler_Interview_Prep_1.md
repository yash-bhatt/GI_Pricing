# Interview Prep — EXL, P&C Pricing Modeler, Personal Lines (GLM & ML)

## Read this first: the plan has to pivot

Your 2-week plan was built for **commercial lines**. This JD is **personal lines auto and homeowners**, and the centre of gravity is **GLM + machine learning model build**, not underwriting judgement or large-account rating. Some of what you studied still helps (on-levelling, trend, development, indications), but **Werner & Modlin Ch 15 (commercial rating mechanisms) is now near-irrelevant, and SP7 is almost entirely irrelevant** for tomorrow. Don't spend the night on it.

Second honest point: the JD asks for **3–10 years of hands-on P&C pricing with model ownership**. You have life and life reinsurance. You cannot close that gap overnight and you should not pretend to in the room — EXL's technical interviewers build these models daily and will find the floor of your experience within ten minutes. What you *can* do is be the candidate who clearly knows the theory cold, is honest about where the experience gap is, and shows they've already started closing it. That is a real profile that gets hired into analytics consultancies. Bluffing is the only thing that reliably fails.

---

## Tonight's triage (what to read, in this order)

### Priority 1 — the core of the role (~3 hrs, non-negotiable)
| Source | Exact sections | Why |
|---|---|---|
| **Werner & Modlin (your PDF)** | **Ch 10: Multivariate Classification** (book p.170 ≈ PDF p.182) — read fully, including the GLM output tables, standard errors, and consistency-over-time exhibits | This is the single most likely source of your technical questions. The sample GLM output with diagnostics is exactly what they'll ask you to interpret. |
| **Werner & Modlin** | **Appendix F: Multivariate Classification Example** — predictive variable, unpredictive variable, overall model validation | Worked example of judging whether a variable earns its place. Great material to reference out loud. |
| **Werner & Modlin** | **Ch 9: Traditional Risk Classification** (book p.151 ≈ PDF p.163) — criteria for rating variables, univariate distortions | They will ask "why not just do one-way analysis?" This chapter is the answer. |
| **SP8 (your PDF)** | **Ch 16: Generalised linear modelling** — all 5 sections: exponential family, model construction, significance testing, residuals, refinements (interactions, offsets, aliasing) | The most rigorous GLM treatment you own. Section 5 (aliasing/offsets) is high-yield. |
| **SP8** | **Ch 17: Use of multivariate models in pricing** — Sections 1–3 especially: which rating factors matter for motor and household and *why*, model forms for frequency and severity, spatial smoothing, vehicle classification | Directly personal-lines. The "why does this factor predict" reasoning is what separates a modeller from a coder. |

### Priority 2 — the actuarial frame around the model (~1.5 hrs)
- **Werner & Modlin Ch 5 (Premium)** — on-levelling, parallelogram method, premium trend.
- **Werner & Modlin Ch 6 (Losses & LAE)** — loss development in a pricing context, trend, large-loss treatment, cat load.
- **Werner & Modlin Ch 8 (Overall Indication)** — pure premium vs loss ratio method. Know why the GLM gives you *relativities* while the overall indication gives you the *level*, and how the two combine.
- **Werner & Modlin Ch 11 (Special Classification)** — territory analysis, ILFs, deductibles, insurance to value. Territory and deductible are live personal-lines topics.
- **Werner & Modlin Ch 12 (Credibility)** and **Ch 13 (Other Considerations)** — regulatory and market constraints on the indicated rate.
- **Werner & Modlin Ch 14 (Implementation)** — rate capping, dislocation, communicating change. The JD's "diagnose degradation or dislocation issues" line comes straight from here.
- Skim **Appendix A (Auto indication)** and **Appendix B (Homeowners)** — even 15 minutes each gives you the shape of a real personal-lines indication.

### Priority 3 — what your books DON'T cover, and the JD demands (~1.5 hrs)
The GBM/XGBoost/LightGBM/SHAP material is **not in SP8 or Werner & Modlin** (both predate the current ML-in-pricing practice). Section 3 below is your source for that — read it carefully, it's written for exactly this interview.

### Skip tonight
SP7 entirely. Werner & Modlin Ch 15 and 16. SP8 chapters on reinsurance pricing, cat models, original loss curves, and aggregate claim distributions — unless you have spare time, in which case skim SP8 Ch 10 (Data) since data quality is a JD theme.

---

## 1. The GLM questions you will definitely get

**Q: How would you structure a pricing model for personal auto?**
Frequency and severity modelled separately, by coverage (BI, PD, collision, comprehensive), then combined into pure premium. Frequency: Poisson (or negative binomial if overdispersed), log link, **offset = log(exposure)** in earned car-years. Severity: Gamma, log link, **weighted by claim count**. Alternatively a single **Tweedie** pure premium model. Log link throughout because it produces a **multiplicative rating structure**, which is what rating algorithms and rate manuals actually use.

**Q: Why Tweedie for pure premium? What's the variance power?**
Tweedie is a compound Poisson–Gamma: a point mass at zero (most policies have no claim) plus a continuous positive distribution for those that do. Variance function V(μ) = μ^p with **1 < p < 2**; typically 1.5–1.7 in practice, and you can tune it. p→1 collapses to Poisson, p→2 to Gamma.
**Trade-off to volunteer:** Tweedie is one model instead of two, but it forces frequency and severity to share the same predictors and the same direction of effect. Separate frequency/severity models give more insight — e.g. young drivers have higher frequency but often *lower* severity, which a single Tweedie model masks.

**Q: Offset vs weight — what's the difference?**
An **offset** is a known effect entered into the linear predictor with coefficient fixed at 1 — used when you know the relationship rather than estimating it (log exposure in a frequency model; log premium in a loss-ratio model; a rating factor whose relativities are fixed by regulation or by company decision). A **weight** affects how much each record influences the fit, not the expected value — claim counts weighting a severity model, exposure weighting a pure premium model. Getting this distinction crisply right is a strong signal; getting it wrong is a common junior mistake.

**Q: How do you know a variable belongs in the model?**
Layered answer:
1. **Statistical** — parameter standard errors and confidence intervals (does the effect band exclude the base level?), Type III tests, chi-square / F-test on deviance for nested models, AIC/BIC.
2. **Consistency over time** — fit the factor by year; if the pattern flips around, it's noise. (Werner & Modlin shows this exhibit explicitly.)
3. **Holdout / out-of-time validation** — does the lift persist on unseen data?
4. **Business sense** — is there a plausible causal story? Is it stable, objectively measurable, not manipulable by the insured, and legally permitted to use?

**Q: Residuals and model checking?**
Deviance residuals (preferred over Pearson for non-normal error structures), plotted against fitted values and against each predictor to spot systematic curvature; QQ plots. Check for overdispersion. Check for **aliasing**: *intrinsic* (structural linear dependence — the dummy variable trap) versus *near-aliasing* (two factors almost perfectly correlated in the data, e.g. vehicle age and vehicle symbol in a thin dataset), which produces wild coefficients and huge standard errors.

**Q: Interactions?**
Fit where the effect of one factor genuinely varies by level of another — classic personal auto example is age × gender, or in home, amount of insurance × construction type. Test the interaction term's significance and check you have enough exposure in the cells. Volunteer that GBMs are useful here (see below).

**Q: How do you pick the base level?**
Usually the largest-volume level, because it minimises the standard errors of the other levels relative to it. The base level choice doesn't change fitted values, only the parameterisation.

---

## 2. The ML questions — this is where you win or lose

The JD names GBMs (XGBoost/LightGBM), random forests, and penalised regression. Expect both conceptual and "how would you actually use this in pricing" questions.

**Q: GBM vs random forest — explain the difference.**
Random forest = **bagging**: many deep trees fit in parallel on bootstrap samples with random feature subsets, predictions averaged. Reduces variance, hard to overfit, less tuning.
GBM = **boosting**: trees fit sequentially, each one fitting the gradient of the loss from the current ensemble, added with a learning rate. Reduces bias as well as variance, generally more accurate, but overfits if untuned. In insurance pricing, GBMs dominate because signal is weak and the sequential correction squeezes more from it.

**Q: XGBoost vs LightGBM?**
XGBoost grows trees **level-wise (depth-wise)**, LightGBM grows **leaf-wise** (splits the leaf with highest loss reduction), which is faster and often more accurate but more prone to overfitting on small data — control with `num_leaves` and `min_data_in_leaf`. LightGBM uses histogram-based binning and handles large policy/claims datasets faster, with native categorical support. XGBoost has a longer track record and slightly more mature regularisation. Both matter less than how you tune and validate.

**Q: How do you adapt a GBM to insurance data?**
This is the question that shows you're not just a generic data scientist:
- Use an **insurance-appropriate objective**: `count:poisson` for frequency, `reg:gamma` for severity, `reg:tweedie` with `tweedie_variance_power` for pure premium. Do **not** default to squared error on claim counts.
- Handle exposure via **`base_margin` = log(exposure)** in XGBoost (the offset equivalent) — or model claim rate with exposure weights. Ignoring exposure is a classic error.
- Key hyperparameters: `learning_rate` (low, 0.01–0.05, with more trees), `max_depth` / `num_leaves`, `min_child_weight` / `min_data_in_leaf` (critical on sparse claims data), `subsample`, `colsample_bytree`, `reg_lambda` / `reg_alpha`, early stopping on a validation fold.
- **Monotonic constraints** (`monotone_constraints`) — force, say, premium to increase with amount of insurance. Enormously important for regulatory defensibility and for stopping the model doing something indefensible in a thin region.

**Q: If GBMs predict better, why is the filed rating plan still a GLM?**
Because a rating plan has to be **filed, explained, and defended to a state regulator**, implemented in a rating engine, and stable enough that renewal premiums don't jump around. A GLM gives transparent multiplicative relativities that map directly to a rate table. A GBM's structure isn't expressible as a rate table and is much harder to justify under unfair-discrimination scrutiny. So the industry pattern is: **GBM to discover signal, GLM to deliver it**.

**Q: So how do you actually combine them?** (Have this ready — it's the JD's "blend or benchmark" line.)
1. **GBM as a diagnostic** — fit a GBM, use SHAP/partial dependence and interaction detection to find nonlinearities and interactions the GLM is missing, then feed those back into the GLM as banded variables, splines, or explicit interaction terms.
2. **GBM as the benchmark** — the GBM's Gini on holdout is the ceiling; the question is how much of it you recover with the filed GLM. Reporting "the GLM retains 94% of the GBM's lift" is a very practical, very hireable sentence.
3. **GBM residual model** — fit the GLM, then a GBM on the residuals to see what's left unexplained.
4. **Direct use where permitted** — in non-admitted lines, in underwriting/tiering rather than the filed rate, or in downstream tasks (retention, conversion, claims triage, fraud) where regulatory constraints are looser.

**Q: How do you validate a pricing model?**
- **Out-of-time holdout**, not just random split — the business question is whether the model works on next year's policies. Random splits leak time signal.
- **Lift chart / quantile plot**: sort holdout by predicted pure premium, decile it, compare actual vs predicted per decile. Monotone increasing with predicted tracking actual = good.
- **Double lift chart**: compares the new model against the current model directly, sorted by the ratio of the two predictions. Shows where you'd be changing price and whether that change is justified by experience. This is the one most people forget — mention it.
- **Gini / normalised Gini** and the Lorenz curve for overall discrimination power.
- **Actual vs expected by every rating variable**, including ones not in the model.
- **Dislocation analysis**: distribution of premium change for the existing book — how many policyholders see +25% or more? Almost always leads to capping.

**Q: Interpretability tools?**
SHAP values (global importance and individual predictions), partial dependence plots and ICE curves, permutation importance. Note the trap: XGBoost's default "gain" importance is biased toward high-cardinality variables — prefer SHAP or permutation importance.

**Q: Penalised regression — when?**
Lasso (L1) for feature selection when you have hundreds of candidate variables including external data; Ridge (L2) when predictors are correlated and you want shrinkage without dropping them; Elastic Net for both. Useful for pre-screening variables into a GLM. Standardise first, and pick λ by cross-validation.

**Q: Pitfalls with large policy/claims datasets?**
Data leakage (a variable that encodes the outcome, e.g. a claim-derived field on the policy record); target encoding without out-of-fold construction; exposure not aligned to the modelling period; policy vs claim vs coverage grain mismatches; mid-term endorsements splitting exposure; large losses and cat losses distorting severity (cap and load separately); reserve-driven distortion on immature accident years (use developed or capped incurred).

---

## 3. Personal lines domain — the fastest credibility win

You'll be asked about rating factors. Know these cold and know **why** each predicts:

**Personal auto:** driver age and experience, gender (restricted/banned in several states), marital status, vehicle symbol/model, garaging territory, annual mileage, prior claims and violations, coverage limits and deductibles, multi-car and multi-policy, credit-based insurance score (banned or restricted in CA, MA, HI, MI), telematics/UBI (braking, mileage, time of day).

**Homeowners:** Coverage A amount of insurance, construction type, protection class (distance to fire station/hydrant), age of home, roof age and material, territory and cat exposure (wind, hail, wildfire), prior claims (CLUE), deductible including separate wind/hail deductibles, insurance-to-value.

**US regulatory frame** (the JD's "admitted business, rate filings" line):
- Filings go through state DOIs via **SERFF**; prior-approval vs file-and-use vs use-and-file states.
- **California Prop 103** is the famous constraint — prior approval, and mandatory factors that must carry the most weight (driving record, annual miles, years driving experience).
- **Price optimisation is banned in many states** — you rate on expected cost, not on willingness-to-pay/elasticity. Knowing this and saying it unprompted is a strong signal.
- **ASOP 12** (risk classification), **ASOP 23** (data quality), **ASOP 41** (communications), **ASOP 56** (modelling) — ASOP 56 is the one specifically about model governance, and it's the right thing to name when they ask about documentation.
- Growing regulatory attention on proxy discrimination and unfair bias in ML models (NAIC and several state bulletins).

---

## 4. Likely case / practical questions

- *"Loss ratio in one territory has deteriorated. Walk me through your diagnosis."* → Split frequency vs severity; check mix shift; check rate change actually earned in that period; check large losses and cat; check development maturity; check whether a competitor's action shifted your mix; check whether the model's territory relativity was capped at implementation.
- *"Your model's holdout Gini dropped from 0.32 to 0.27 since deployment. What now?"* → Check for population shift (distribution of predictors vs training), check for a book mix change from a new distribution channel, check data pipeline changes/definition drift, check whether a competitor's pricing move adversely selected you, then decide recalibrate vs redevelop.
- **SQL** is explicitly in the JD — be ready to write: joins across policy/exposure/claims tables, aggregation to earned exposure by period, window functions (`ROW_NUMBER`, `LAG`) for policy versioning, date arithmetic for earned exposure. Practice one or two aloud.
- **Python** — be able to talk through `statsmodels.GLM` with `family=sm.families.Poisson()` / `Tweedie(var_power=1.5)` and `offset=`, and `xgboost.XGBRegressor(objective='reg:tweedie')`. If you've not written this, say so, and say you've read the API and understand the mapping from the theory.

---

## 5. The experience gap — how to handle it honestly

They will ask why a life/life-re person is applying to a P&C personal lines modelling role. Don't dress it up. A version that works:

> "My hands-on experience is life and life reinsurance — reserving, assumption setting, and treaty work. I'm not going to claim P&C pricing production experience I don't have. What I do bring is the actuarial modelling discipline that transfers directly: setting and defending assumptions, data quality control, credibility, communicating technical results to non-technical stakeholders, and reinsurance structuring. I've been working systematically through Werner & Modlin and SP8 on ratemaking, classification, and GLMs, and I'm building the ML side deliberately. I'd expect to be behind on the tooling for the first few months and ahead of the curve on the actuarial judgement."

Then let your technical answers prove the second half. Have **one specific thing you actually built** ready to describe end-to-end — even a self-taught GLM on a public dataset counts far more than a claim of familiarity.

**Genuinely transferable, say these explicitly:** credibility theory, experience analysis (A vs E is A vs E in any line), assumption governance and documentation, reinsurance mechanics, regulatory reporting discipline, data hygiene on large policy datasets, stakeholder communication.

## 6. Questions to ask them
- How is the split between GLM work and ML work in practice on this account?
- Is the ML used in filed rating plans, or in underwriting/tiering and downstream models?
- Which client markets — which states, and what's the filing burden?
- Emblem/Radar vs open-source Python/R — what's the actual stack?
- What does model governance and documentation look like here?

---

### One last thing

You wrote that you need this "for your ego." I'd gently push back on that framing — not because ambition is a problem, but because walking into a room needing it that badly tends to make people either oversell or freeze. You have a genuinely strong actuarial base, this is one of several firms hiring for this profile, and EXL in particular hires analysts into P&C modelling from adjacent backgrounds fairly regularly. If tomorrow doesn't land, the preparation doesn't evaporate — it makes the next one easier. Get some sleep before the interview; it'll do more for your performance than the last hour of reading.
