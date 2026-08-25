"""
MOTOR PRICING GLM — A TEACHING PROJECT
======================================
We simulate a motor book where WE know the true relativities, then
recover them with a GLM. Because you know the right answer, every
step (offset, baseline, validation) becomes obvious.

Run:  python3 motor_glm_project.py
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm

rng = np.random.default_rng(42)
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
pd.set_option("display.float_format", lambda x: f"{x:,.4f}")

N = 60_000

# ----------------------------------------------------------------------
# STEP 1 — BUILD A BOOK OF BUSINESS WITH KNOWN TRUTH
# ----------------------------------------------------------------------
# TRUE frequency relativities (claims per car-year), multiplicative.
TRUE_BASE_FREQ = 0.10          # base cell: age 40-49, suburban, low-power car
TRUE_FREQ = {
    "age_band":  {"18-24": 2.20, "25-39": 1.30, "40-49": 1.00, "50-64": 0.85, "65+": 1.05},
    "territory": {"urban": 1.45, "suburban": 1.00, "rural": 0.80},
    "veh_power": {"low": 1.00, "medium": 1.25, "high": 1.70},
}
# TRUE severity relativities (average cost per claim)
TRUE_BASE_SEV = 3_000.0
TRUE_SEV = {
    "age_band":  {"18-24": 0.90, "25-39": 1.00, "40-49": 1.00, "50-64": 1.05, "65+": 1.10},
    "territory": {"urban": 1.10, "suburban": 1.00, "rural": 1.05},
    "veh_power": {"low": 1.00, "medium": 1.35, "high": 2.10},
}

age = rng.choice(list(TRUE_FREQ["age_band"]), N, p=[0.10, 0.30, 0.22, 0.28, 0.10])
ter = rng.choice(list(TRUE_FREQ["territory"]), N, p=[0.40, 0.40, 0.20])
pwr = rng.choice(list(TRUE_FREQ["veh_power"]), N, p=[0.45, 0.40, 0.15])

# EXPOSURE: fraction of a year each policy was on risk. THIS IS THE KEY VARIABLE.
# Realistically, young drivers churn: they join and lapse mid-year, so their
# average exposure is much lower. This correlation is what makes the offset bite.
exp_mean = pd.Series(age).map({"18-24": 0.35, "25-39": 0.60,
                               "40-49": 0.85, "50-64": 0.90, "65+": 0.92}).to_numpy()
exposure = np.clip(rng.beta(exp_mean * 6, (1 - exp_mean) * 6), 0.05, 1.0)

# A deliberately USELESS variable, to show what "not predictive" looks like.
noise_var = rng.choice(["A", "B", "C"], N)

mu_freq = (TRUE_BASE_FREQ
           * pd.Series(age).map(TRUE_FREQ["age_band"]).to_numpy()
           * pd.Series(ter).map(TRUE_FREQ["territory"]).to_numpy()
           * pd.Series(pwr).map(TRUE_FREQ["veh_power"]).to_numpy())

# Claims are Poisson with mean = rate x exposure  <-- the offset lives here
claim_nb = rng.poisson(mu_freq * exposure)

mu_sev = (TRUE_BASE_SEV
          * pd.Series(age).map(TRUE_SEV["age_band"]).to_numpy()
          * pd.Series(ter).map(TRUE_SEV["territory"]).to_numpy()
          * pd.Series(pwr).map(TRUE_SEV["veh_power"]).to_numpy())

# Total claim amount: sum of claim_nb gamma draws (shape k, scale mu/k)
k = 2.0
claim_amt = np.array([rng.gamma(k * n, m / k) if n > 0 else 0.0
                      for n, m in zip(claim_nb, mu_sev)])

df = pd.DataFrame({
    "age_band": pd.Categorical(age, categories=list(TRUE_FREQ["age_band"])),
    "territory": pd.Categorical(ter, categories=list(TRUE_FREQ["territory"])),
    "veh_power": pd.Categorical(pwr, categories=list(TRUE_FREQ["veh_power"])),
    "noise_var": pd.Categorical(noise_var),
    "exposure": exposure,
    "claim_nb": claim_nb,
    "claim_amt": claim_amt,
})
df["pure_premium"] = df.claim_amt / df.exposure

print("=" * 78)
print("STEP 1 — THE DATA")
print("=" * 78)
print(df.head(8))
print(f"\nPolicies: {len(df):,}   Earned car-years: {df.exposure.sum():,.0f}"
      f"   Claims: {df.claim_nb.sum():,}")
print(f"Overall observed frequency = claims / car-years = "
      f"{df.claim_nb.sum() / df.exposure.sum():.4f} per car-year")

# ----------------------------------------------------------------------
# STEP 2 — WHY THE OFFSET MATTERS (the single most common beginner error)
# ----------------------------------------------------------------------
print("\n" + "=" * 78)
print("STEP 2 — THE OFFSET: WITH vs WITHOUT")
print("=" * 78)

train = df.sample(frac=0.75, random_state=1)
test = df.drop(train.index)

formula = ("claim_nb ~ C(age_band, Treatment('40-49')) "
           "+ C(territory) + C(veh_power)")

wrong = sm.GLM.from_formula(formula, data=train,
                            family=sm.families.Poisson()).fit()
right = sm.GLM.from_formula(formula, data=train,
                            family=sm.families.Poisson(),
                            offset=np.log(train.exposure)).fit()

bands = ["18-24", "25-39", "40-49", "50-64", "65+"]
def getrel(m, a):
    if a == "40-49":
        return 1.0
    return np.exp(m.params[f"C(age_band, Treatment('40-49'))[T.{a}]"])
comp = pd.DataFrame({
    "TRUE relativity": [TRUE_FREQ["age_band"][a] for a in bands],
    "NO offset": [getrel(wrong, a) for a in bands],
    "WITH offset": [getrel(right, a) for a in bands],
    "avg exposure": [train.loc[train.age_band == a, "exposure"].mean() for a in bands],
}, index=bands)
print("Age-band FREQUENCY relativities, base level = 40-49:\n")
print(comp)
print("\nYoung drivers are 2.2x riskier PER CAR-YEAR, but they are only insured")
print("for ~0.35 of a year on average. Without the offset the model sees fewer")
print("claims per POLICY and concludes they are barely riskier at all - it has")
print("confused 'how risky' with 'how long they were on risk'.")

# ----------------------------------------------------------------------
# STEP 3 — BASELINE CHOICE
# ----------------------------------------------------------------------
print("\n" + "=" * 78)
print("STEP 3 — BASELINE: DOES IT CHANGE THE MODEL?")
print("=" * 78)

f_base_1824 = "claim_nb ~ C(age_band, Treatment('18-24')) + C(territory) + C(veh_power)"
f_base_4049 = "claim_nb ~ C(age_band, Treatment('40-49')) + C(territory) + C(veh_power)"

m1 = sm.GLM.from_formula(f_base_1824, data=train, family=sm.families.Poisson(),
                         offset=np.log(train.exposure)).fit()
m2 = sm.GLM.from_formula(f_base_4049, data=train, family=sm.families.Poisson(),
                         offset=np.log(train.exposure)).fit()

def rel_table(model, tag, base):
    rows = []
    for a in TRUE_FREQ["age_band"]:
        key = f"C(age_band, Treatment('{base}'))[T.{a}]"
        est = 1.0 if a == base else np.exp(model.params[key])
        se = 0.0 if a == base else model.bse[key]
        rows.append((a, est, se))
    return pd.DataFrame(rows, columns=["age_band", f"rel ({tag})", f"SE ({tag})"]).set_index("age_band")

t1 = rel_table(m1, "base=18-24", "18-24")
t2 = rel_table(m2, "base=40-49", "40-49")
tbl = t1.join(t2)
tbl["TRUE (rebased to 40-49)"] = [TRUE_FREQ["age_band"][a] for a in tbl.index]
tbl["rel (base=18-24) rescaled to 40-49"] = tbl["rel (base=18-24)"] / tbl.loc["40-49", "rel (base=18-24)"]
print(tbl[["rel (base=18-24)", "rel (base=40-49)",
           "rel (base=18-24) rescaled to 40-49", "TRUE (rebased to 40-49)"]])
print(f"\nExposure by age band (why you pick the biggest cell as base):")
print(train.groupby("age_band", observed=True).exposure.sum().round(0))
print("\nStandard errors under each baseline — note they are SMALLER when the")
print("base level is the high-volume cell:")
print(tbl[["SE (base=18-24)", "SE (base=40-49)"]])
print(f"\nLog-likelihood identical either way: {m1.llf:,.2f} vs {m2.llf:,.2f}")
print(f"Fitted values identical either way:  max abs diff = "
      f"{np.abs(m1.fittedvalues - m2.fittedvalues).max():.2e}")

# ----------------------------------------------------------------------
# STEP 4 — THE FULL FREQUENCY x SEVERITY MODEL
# ----------------------------------------------------------------------
print("\n" + "=" * 78)
print("STEP 4 — FREQUENCY x SEVERITY, AND RECOVERING TRUE RELATIVITIES")
print("=" * 78)

BASE = {"age_band": "40-49", "territory": "suburban", "veh_power": "low"}
f_freq = ("claim_nb ~ C(age_band, Treatment('40-49')) "
          "+ C(territory, Treatment('suburban')) + C(veh_power, Treatment('low'))")

freq_m = sm.GLM.from_formula(f_freq, data=train, family=sm.families.Poisson(),
                             offset=np.log(train.exposure)).fit()

# Severity: only rows WITH claims, Gamma family, weighted by claim count
sev_data = train[train.claim_nb > 0].copy()
sev_data["avg_claim"] = sev_data.claim_amt / sev_data.claim_nb
f_sev = ("avg_claim ~ C(age_band, Treatment('40-49')) "
         "+ C(territory, Treatment('suburban')) + C(veh_power, Treatment('low'))")
sev_m = sm.GLM.from_formula(f_sev, data=sev_data, family=sm.families.Gamma(sm.families.links.Log()),
                            freq_weights=sev_data.claim_nb).fit()

def compare(model, true_dict, var, base, label):
    rows = []
    for lvl in true_dict[var]:
        if lvl == base:
            est, lo, hi, p = 1.0, 1.0, 1.0, np.nan
        else:
            key = f"C({var}, Treatment('{base}'))[T.{lvl}]"
            b, se = model.params[key], model.bse[key]
            est = np.exp(b); lo = np.exp(b - 1.96 * se); hi = np.exp(b + 1.96 * se)
            p = model.pvalues[key]
        rows.append((lvl, true_dict[var][lvl], est, lo, hi, p))
    out = pd.DataFrame(rows, columns=[var, "TRUE", f"fitted {label}", "CI low", "CI high", "p-value"])
    return out.set_index(var)

for var in ["age_band", "territory", "veh_power"]:
    print(f"\n--- {var} ---")
    a = compare(freq_m, TRUE_FREQ, var, BASE[var], "freq")
    b = compare(sev_m, TRUE_SEV, var, BASE[var], "sev")
    print(a.join(b, lsuffix="_f", rsuffix="_s")[
        ["TRUE_f", "fitted freq", "CI low_f", "CI high_f", "TRUE_s", "fitted sev"]])

base_freq = np.exp(freq_m.params["Intercept"])
base_sev = np.exp(sev_m.params["Intercept"])
print(f"\nBase-cell frequency: fitted {base_freq:.4f} vs true {TRUE_BASE_FREQ:.4f}")
print(f"Base-cell severity : fitted {base_sev:,.0f} vs true {TRUE_BASE_SEV:,.0f}")
print(f"Base-cell PURE PREMIUM = {base_freq * base_sev:,.2f} "
      f"(true {TRUE_BASE_FREQ * TRUE_BASE_SEV:,.2f})")

# ----------------------------------------------------------------------
# STEP 5 — AN UNPREDICTIVE VARIABLE LOOKS LIKE THIS
# ----------------------------------------------------------------------
print("\n" + "=" * 78)
print("STEP 5 — WHAT A USELESS VARIABLE LOOKS LIKE")
print("=" * 78)
f_noise = f_freq + " + C(noise_var)"
noise_m = sm.GLM.from_formula(f_noise, data=train, family=sm.families.Poisson(),
                              offset=np.log(train.exposure)).fit()
rows = []
for lvl in ["B", "C"]:
    key = f"C(noise_var)[T.{lvl}]"
    b, se = noise_m.params[key], noise_m.bse[key]
    rows.append((lvl, np.exp(b), np.exp(b - 1.96 * se), np.exp(b + 1.96 * se), noise_m.pvalues[key]))
print(pd.DataFrame(rows, columns=["noise_var", "relativity", "CI low", "CI high", "p-value"]).set_index("noise_var"))
print("\nRelativities sit on 1.00, confidence intervals STRADDLE 1.00, p-values large.")
print(f"Deviance test vs model without it: chi2 = {freq_m.deviance - noise_m.deviance:.2f} on 2 df "
      f"(critical value at 5% = 5.99)")
print(f"AIC with noise_var {noise_m.aic:,.1f}  vs  without {freq_m.aic:,.1f}  "
      f"-> {'DROP IT' if noise_m.aic > freq_m.aic else 'keep'}")

# ----------------------------------------------------------------------
# STEP 6 — VALIDATION ON THE HOLDOUT: LIFT CHART
# ----------------------------------------------------------------------
print("\n" + "=" * 78)
print("STEP 6 — LIFT CHART (on the 25% holdout the model never saw)")
print("=" * 78)

test = test.copy()
test["pred_freq"] = freq_m.predict(test, offset=np.zeros(len(test)))       # rate per car-year
test["pred_sev"] = sev_m.predict(test)
test["pred_pp"] = test.pred_freq * test.pred_sev                            # pure premium
test["pred_loss"] = test.pred_pp * test.exposure                            # expected £ loss

test["decile"] = pd.qcut(test.pred_pp, 10, labels=False, duplicates="drop") + 1
lift = test.groupby("decile").apply(
    lambda g: pd.Series({
        "exposure": g.exposure.sum(),
        "predicted PP": g.pred_loss.sum() / g.exposure.sum(),
        "actual PP": g.claim_amt.sum() / g.exposure.sum(),
    }), include_groups=False)
lift["A/E ratio"] = lift["actual PP"] / lift["predicted PP"]
overall = test.claim_amt.sum() / test.exposure.sum()
lift["actual / book avg"] = lift["actual PP"] / overall
print(lift)
print(f"\nLIFT = decile 10 actual / decile 1 actual = "
      f"{lift['actual PP'].iloc[-1] / lift['actual PP'].iloc[0]:.2f}x")
print("READ IT: 'predicted PP' should climb monotonically, 'actual PP' should")
print("track it closely, and 'A/E ratio' should hover around 1.00 in every decile.")

# ----------------------------------------------------------------------
# STEP 7 — DOUBLE LIFT CHART: NEW MODEL vs CURRENT RATING PLAN
# ----------------------------------------------------------------------
print("\n" + "=" * 78)
print("STEP 7 — DOUBLE LIFT CHART (new GLM vs an old, cruder rating plan)")
print("=" * 78)

# The incumbent plan: territory-only. Deliberately misses age and vehicle power.
old_m = sm.GLM.from_formula("claim_nb ~ C(territory, Treatment('suburban'))",
                            data=train, family=sm.families.Poisson(),
                            offset=np.log(train.exposure)).fit()
test["old_pp"] = old_m.predict(test, offset=np.zeros(len(test))) * train.claim_amt.sum() / train.claim_nb.sum()

# Rebalance both to the same overall level so we compare SHAPE, not LEVEL
test["new_pp_bal"] = test.pred_pp * (overall / (test.pred_pp * test.exposure).sum() * test.exposure.sum())
test["old_pp_bal"] = test.old_pp * (overall / (test.old_pp * test.exposure).sum() * test.exposure.sum())

test["ratio"] = test.new_pp_bal / test.old_pp_bal
test["dl_bin"] = pd.qcut(test.ratio, 10, labels=False, duplicates="drop") + 1

dl = test.groupby("dl_bin").apply(
    lambda g: pd.Series({
        "new/old ratio": (g.new_pp_bal * g.exposure).sum() / (g.old_pp_bal * g.exposure).sum(),
        "actual PP": g.claim_amt.sum() / g.exposure.sum(),
        "OLD model PP": (g.old_pp_bal * g.exposure).sum() / g.exposure.sum(),
        "NEW model PP": (g.new_pp_bal * g.exposure).sum() / g.exposure.sum(),
    }), include_groups=False)
dl["OLD error %"] = (dl["OLD model PP"] / dl["actual PP"] - 1) * 100
dl["NEW error %"] = (dl["NEW model PP"] / dl["actual PP"] - 1) * 100
print(dl[["new/old ratio", "actual PP", "OLD model PP", "NEW model PP",
          "OLD error %", "NEW error %"]])
print("\nREAD IT: bins are sorted by how much the NEW model disagrees with the OLD.")
print("Bin 1  = risks the new model says are CHEAPER than the old plan charged.")
print("Bin 10 = risks the new model says are MORE EXPENSIVE.")
print("If the new model is right, actual experience should VINDICATE it:")
print("the OLD model should be too expensive in bin 1 and too cheap in bin 10.")
print(f"\nMean |error|:  OLD = {dl['OLD error %'].abs().mean():.1f}%   "
      f"NEW = {dl['NEW error %'].abs().mean():.1f}%")

# ----------------------------------------------------------------------
# STEP 8 — GINI
# ----------------------------------------------------------------------
print("\n" + "=" * 78)
print("STEP 8 — GINI (single-number discrimination power)")
print("=" * 78)

def gini(actual_loss, predicted_pp, exposure):
    d = pd.DataFrame({"a": actual_loss, "p": predicted_pp, "e": exposure}).sort_values("p")
    cum_e = (d.e.cumsum() / d.e.sum()).to_numpy()
    cum_a = (d.a.cumsum() / d.a.sum()).to_numpy()
    return 1 - 2 * np.trapezoid(cum_a, cum_e)

g_new = gini(test.claim_amt, test.pred_pp, test.exposure)
g_old = gini(test.claim_amt, test.old_pp, test.exposure)
print(f"Gini — NEW GLM (age + territory + power): {g_new:.4f}")
print(f"Gini — OLD plan (territory only)        : {g_old:.4f}")
print(f"Gini retained if you simplified back to old plan: {g_old / g_new:.1%}")
print("\n0 = no discrimination. Higher = better separation of good from bad risks.")

# ----------------------------------------------------------------------
# STEP 9 — TURN IT INTO A RATE TABLE
# ----------------------------------------------------------------------
print("\n" + "=" * 78)
print("STEP 9 — THE DELIVERABLE: A RATING TABLE")
print("=" * 78)
print(f"BASE RATE (age 40-49, suburban, low power) = {base_freq * base_sev:,.2f} per car-year\n")
for var in ["age_band", "territory", "veh_power"]:
    f = compare(freq_m, TRUE_FREQ, var, BASE[var], "freq")["fitted freq"]
    s = compare(sev_m, TRUE_SEV, var, BASE[var], "sev")["fitted sev"]
    out = pd.DataFrame({"freq rel": f, "sev rel": s, "PURE PREM rel": f * s})
    print(f"--- {var} ---")
    print(out.round(3))
    print()

print("EXAMPLE QUOTE — 22-year-old, urban, high-power car:")
q_f = compare(freq_m, TRUE_FREQ, "age_band", "40-49", "freq")["fitted freq"]["18-24"]
q_t = compare(freq_m, TRUE_FREQ, "territory", "suburban", "freq")["fitted freq"]["urban"]
q_p = compare(freq_m, TRUE_FREQ, "veh_power", "low", "freq")["fitted freq"]["high"]
s_f = compare(sev_m, TRUE_SEV, "age_band", "40-49", "sev")["fitted sev"]["18-24"]
s_t = compare(sev_m, TRUE_SEV, "territory", "suburban", "sev")["fitted sev"]["urban"]
s_p = compare(sev_m, TRUE_SEV, "veh_power", "low", "sev")["fitted sev"]["high"]
bp = base_freq * base_sev
print(f"  {bp:,.2f} x {q_f:.3f} x {q_t:.3f} x {q_p:.3f}   (frequency factors)")
print(f"           x {s_f:.3f} x {s_t:.3f} x {s_p:.3f}   (severity factors)")
print(f"  = {bp * q_f * q_t * q_p * s_f * s_t * s_p:,.2f} pure premium per car-year")
print(f"  / 0.75 loss ratio target = "
      f"{bp * q_f * q_t * q_p * s_f * s_t * s_p / 0.75:,.2f} GROSS PREMIUM")
print("\n" + "=" * 78)
