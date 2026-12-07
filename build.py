import nbformat as nbf, os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
nb=nbf.v4.new_notebook(); C=[]
md=lambda s:C.append(nbf.v4.new_markdown_cell(s.strip()))
code=lambda s:C.append(nbf.v4.new_code_cell(s.strip()))
md(r"""
# Can observational data recover a randomised job-training effect?

Data: the National Supported Work (NSW) demonstration, in the Dehejia-Wahba sample (LaLonde 1986; Dehejia and Wahba 1999), and the PSID comparison group, both from Rajeev Dehejia's page at users.nber.org/~rdehejia/data. Earnings are in US dollars.

NSW randomly assigned disadvantaged workers to a job-training programme, so the difference in 1978 earnings between treated and control workers is a clean estimate of the effect. LaLonde then asked what happens if the randomised controls are thrown away and replaced by a general survey sample, the PSID, which is how most observational studies work. This notebook repeats that exercise with propensity-score methods and checks each estimate against the randomised benchmark.

Target: the average effect on the treated, $\mathrm{ATT}=E[Y(1)-Y(0)\mid T=1]$, where $Y$ is earnings in 1978 (`re78`).
""")
code(r"""
import os, urllib.request, numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
pd.set_option("display.width", 140)
os.makedirs("data", exist_ok=True); os.makedirs("figures", exist_ok=True)
base = "https://users.nber.org/~rdehejia/data/"
for f in ["nsw_dw.dta", "psid_controls.dta"]:
    if not os.path.exists("data/"+f): urllib.request.urlretrieve(base+f, "data/"+f)
nsw = pd.read_stata("data/nsw_dw.dta"); psid = pd.read_stata("data/psid_controls.dta")
cov = ["age","education","black","hispanic","married","nodegree","re74","re75"]
print("NSW:", nsw.shape, "| treated", int(nsw.treat.sum()), "| randomised controls", int((nsw.treat==0).sum()))
print("PSID comparison group:", psid.shape[0])
print(nsw.groupby("treat")[cov+["re78"]].mean().round(2).T.rename(columns={0:"NSW control",1:"NSW treated"}).join(psid[cov+["re78"]].mean().round(2).rename("PSID")))
""")
md(r"""
## Step 1: the experimental benchmark

With random assignment, $E[Y(0)\mid T=1]=E[Y\mid T=0]$ and the ATT is estimated by the difference in means, with a Welch standard error

$$\hat\tau=\bar Y_1-\bar Y_0,\qquad \widehat{\mathrm{SE}}=\sqrt{\frac{s_1^2}{n_1}+\frac{s_0^2}{n_0}}.$$
""")
code(r"""
rng = np.random.default_rng(2026)
def dm(y, t):
    return y[t==1].mean() - y[t==0].mean()
y, t = nsw.re78.values.astype(float), nsw.treat.values.astype(int)
est_exp = dm(y, t)
se = np.sqrt(y[t==1].var(ddof=1)/(t==1).sum() + y[t==0].var(ddof=1)/(t==0).sum())
boot = []
i1, i0 = np.where(t==1)[0], np.where(t==0)[0]
for _ in range(2000):
    s = np.r_[rng.choice(i1, len(i1)), rng.choice(i0, len(i0))]
    boot.append(dm(y[s], t[s]))
ci_exp = np.percentile(boot, [2.5, 97.5])
print(f"Randomised benchmark: ATT = {est_exp:,.0f}  (Welch SE {se:,.0f}; bootstrap 95% CI {ci_exp[0]:,.0f} to {ci_exp[1]:,.0f})")
print(f"Mean 1978 earnings: treated {y[t==1].mean():,.0f}, control {y[t==0].mean():,.0f}")
""")
md(r"""
## Step 2: swap the controls for the PSID

Keep the 185 treated workers and replace the randomised controls with the 2,490 PSID household heads. These people are older, better educated and earned far more in 1974 and 1975, so the groups are not comparable. Balance is measured with the standardised mean difference

$$\mathrm{SMD}_k=\frac{\bar x_{k,1}-\bar x_{k,0}}{\sqrt{(s_{k,1}^2+s_{k,0}^2)/2}},$$

where values beyond 0.1 in absolute size are usually read as imbalance.
""")
code(r"""
tr = nsw[nsw.treat==1].copy(); co = psid.copy()
obs = pd.concat([tr, co], ignore_index=True)
T = obs.treat.values.astype(int); Y = obs.re78.values.astype(float)
def smd(x, t, w=None):
    w = np.ones(len(x)) if w is None else w
    m1 = np.average(x[t==1], weights=w[t==1]); m0 = np.average(x[t==0], weights=w[t==0])
    return (m1-m0)/np.sqrt((x[t==1].var(ddof=1)+x[t==0].var(ddof=1))/2)   # pooled SD from unweighted data
naive = dm(Y, T)
print(f"Naive difference in means, NSW treated vs PSID: {naive:,.0f}")
bal0 = pd.Series({c: smd(obs[c].values.astype(float), T) for c in cov}, name="SMD before")
print(bal0.round(2))
""")
md(r"""
## Step 3: estimators

Assume selection on observables, $Y(0)\perp T\mid X$, and overlap, $0<e(x)<1$, where $e(x)=P(T=1\mid X=x)$ is the propensity score. I estimate $e(x)$ with a logistic regression on the covariates, their squares for age, education, and the earnings, and indicators for zero earnings in 1974 and 1975. Four estimators of the ATT follow.

**Regression adjustment.** The coefficient on $T$ in a linear regression of $Y$ on $T$ and $X$.

**Inverse-probability weighting for the ATT.** Treated units get weight 1 and comparison units get the odds weight $w_i=\hat e(x_i)/(1-\hat e(x_i))$, so the comparison group is reweighted to look like the treated:

$$\hat\tau_{\mathrm{IPW}}=\frac1{n_1}\sum_{i:T_i=1}Y_i-\frac{\sum_{i:T_i=0}w_iY_i}{\sum_{i:T_i=0}w_i}.$$

**Doubly robust (augmented IPW).** Fit an outcome model $\hat m_0(x)$ on the comparison group and correct for its residuals:

$$\hat\tau_{\mathrm{AIPW}}=\frac1{n_1}\sum_{i:T_i=1}\big(Y_i-\hat m_0(x_i)\big)-\frac{\sum_{i:T_i=0}w_i\big(Y_i-\hat m_0(x_i)\big)}{\sum_{i:T_i=0}w_i}.$$

It is consistent if either the propensity model or the outcome model is right.

**Nearest-neighbour matching.** Each treated unit is matched, with replacement, to the comparison unit with the closest $\mathrm{logit}\,\hat e$, and the ATT is the mean matched difference.
""")
code(r"""
def design(df):
    X = pd.DataFrame({
        "age": df.age, "age2": df.age**2, "educ": df.education, "educ2": df.education**2,
        "black": df.black, "hisp": df.hispanic, "married": df.married, "nodegree": df.nodegree,
        "re74": df.re74/1e4, "re75": df.re75/1e4, "re74sq": (df.re74/1e4)**2, "re75sq": (df.re75/1e4)**2,
        "u74": (df.re74==0).astype(float), "u75": (df.re75==0).astype(float)})
    return X.values.astype(float)

def fit_ps(X, t):
    sc = StandardScaler().fit(X)
    lr = LogisticRegression(penalty=None, max_iter=5000).fit(sc.transform(X), t)
    return np.clip(lr.predict_proba(sc.transform(X))[:,1], 1e-6, 1-1e-6)

def ols_coef(X, t, y):
    A = np.column_stack([np.ones(len(y)), t, X]); return np.linalg.lstsq(A, y, rcond=None)[0][1]

def att_ipw(e, t, y):
    w = e/(1-e); c = t==0
    return y[t==1].mean() - np.sum(w[c]*y[c])/np.sum(w[c])

def att_aipw(X, e, t, y):
    c = t==0
    A = np.column_stack([np.ones(c.sum()), X[c]]); b = np.linalg.lstsq(A, y[c], rcond=None)[0]
    m0 = np.column_stack([np.ones(len(y)), X]) @ b
    w = e/(1-e); r = y - m0
    return r[t==1].mean() - np.sum(w[c]*r[c])/np.sum(w[c])

def att_match(e, t, y):
    z = np.log(e/(1-e)).reshape(-1,1); c = np.where(t==0)[0]; tt = np.where(t==1)[0]
    nn = NearestNeighbors(n_neighbors=1).fit(z[c]); _, idx = nn.kneighbors(z[tt])
    return np.mean(y[tt] - y[c[idx[:,0]]])

def all_est(df):
    X = design(df); t = df.treat.values.astype(int); y = df.re78.values.astype(float)
    e = fit_ps(X, t)
    return {"naive difference": dm(y, t), "regression adjustment": ols_coef(X, t, y),
            "IPW (ATT weights)": att_ipw(e, t, y), "doubly robust (AIPW)": att_aipw(X, e, t, y),
            "propensity matching (1-NN)": att_match(e, t, y)}, e

point, e_hat = all_est(obs)
print(pd.Series(point).round(0))
""")
md(r"""
## Step 4: overlap and balance

The estimators only work where treated and comparison units are comparable. The plot shows the estimated propensity scores, and the table shows how much of the comparison group looks anything like the treated.
""")
code(r"""
X = design(obs); e = e_hat
c = T==0
print(f"treated propensity: min {e[T==1].min():.3f}, median {np.median(e[T==1]):.3f}, max {e[T==1].max():.3f}")
print(f"comparison propensity: median {np.median(e[c]):.2e}, 99th pct {np.percentile(e[c],99):.3f}, max {e[c].max():.3f}")
print(f"PSID units with propensity below the 5th percentile of the treated: {(e[c] < np.percentile(e[T==1],5)).mean():.1%}")
w = e/(1-e); wc = w[c]
ess = wc.sum()**2/np.sum(wc**2)
print(f"IPW comparison group: {c.sum()} units, effective sample size {ess:.0f}; largest single weight share {wc.max()/wc.sum():.1%}")

fig, ax = plt.subplots(figsize=(8,4.4)); bins = np.linspace(0,1,41)
ax.hist(e[c], bins, alpha=.7, color="#7a8aa6", label=f"PSID (n={c.sum()})"); ax.hist(e[T==1], bins, alpha=.8, color="#e2552f", label="NSW treated (n=185)")
ax.set_yscale("log"); ax.set(xlabel="estimated propensity score", ylabel="count (log scale)"); ax.legend(frameon=False)
ax.spines[["top","right"]].set_visible(False); plt.tight_layout(); plt.savefig("figures/01_overlap.png", dpi=150); plt.show()

wfull = np.where(T==1, 1.0, w)
bal1 = pd.Series({k: smd2 for k, smd2 in zip(cov, [smd(obs[k].values.astype(float), T, wfull) for k in cov])}, name="SMD after IPW")
bal = pd.concat([bal0, bal1], axis=1).round(2); bal.to_csv("balance_smd.csv"); print(bal)
print("max |SMD| before:", bal0.abs().max().round(2), "| after IPW:", bal1.abs().max().round(2))
""")
md(r"""
## Step 5: uncertainty and comparison with the benchmark

Confidence intervals come from a bootstrap that resamples treated and comparison units separately and refits the propensity model and every estimator in each draw (1,000 draws).
""")
code(r"""
rng = np.random.default_rng(7)
it, ic = np.where(obs.treat==1)[0], np.where(obs.treat==0)[0]
B = 1000; draws = []
for b in range(B):
    s = np.r_[rng.choice(it, len(it)), rng.choice(ic, len(ic))]
    r, _ = all_est(obs.iloc[s].reset_index(drop=True)); draws.append(r)
D = pd.DataFrame(draws)
res = pd.DataFrame({"estimate": pd.Series(point), "boot_se": D.std(),
                    "ci_low": D.quantile(.025), "ci_high": D.quantile(.975)})
res["gap_to_benchmark"] = res.estimate - est_exp
res["ci_covers_benchmark"] = (res.ci_low <= est_exp) & (res.ci_high >= est_exp)
res.loc["randomised benchmark"] = [est_exp, np.std(boot, ddof=1), ci_exp[0], ci_exp[1], 0.0, True]
res = res.round(0); res.to_csv("results_summary.csv"); print(res)
""")
code(r"""
order = ["naive difference","regression adjustment","IPW (ATT weights)","doubly robust (AIPW)","propensity matching (1-NN)","randomised benchmark"]
r = res.loc[order]; yy = np.arange(len(r))[::-1]
fig, ax = plt.subplots(figsize=(8.6,4.6))
cols = ["#7a8aa6"]*5 + ["#e2552f"]
ax.hlines(yy, r.ci_low, r.ci_high, color=cols, lw=3); ax.scatter(r.estimate, yy, color=cols, s=60, zorder=3)
ax.axvline(est_exp, color="#e2552f", ls="--", lw=1); ax.axvline(0, color="#1c2942", lw=.8)
ax.set_yticks(yy, order); ax.set(xlabel="estimated effect on 1978 earnings (US$), 95% bootstrap interval")
ax.spines[["top","right"]].set_visible(False); plt.tight_layout(); plt.savefig("figures/02_estimates.png", dpi=150); plt.show()
""")
md(r"""
## Step 6: does restricting to common support help?

Drop treated units whose propensity exceeds the largest comparison propensity, and comparison units whose propensity is below the smallest treated propensity, then re-estimate on what is left. This is a sensitivity check, not a new method, and I report what it does to the sample as well as to the estimate.
""")
code(r"""
lo, hi = e[T==1].min(), e[c].max()
keep = (e >= lo) & (e <= hi)
sub = obs[keep].reset_index(drop=True)
print(f"kept {keep.sum()} of {len(obs)} units: treated {int((sub.treat==1).sum())} of 185, comparison {int((sub.treat==0).sum())} of {len(psid)}")
p2, _ = all_est(sub); print(pd.Series(p2).round(0))
pd.Series(p2).round(0).to_csv("results_common_support.csv", header=["estimate"])
""")
code(r"""
# sensitivity to the propensity specification: main effects only
def design_simple(df): return df[cov].values.astype(float)
Xs = design_simple(obs); es = fit_ps(Xs, T)
print("main-effects propensity model:")
print(pd.Series({"IPW": att_ipw(es, T, Y), "AIPW": att_aipw(Xs, es, T, Y), "matching": att_match(es, T, Y)}).round(0))
""")
md(r"""
## Reading the results

The numbers above are what this run produced. The caveats matter more than the headline:

- The benchmark is itself an estimate from 445 people, with an interval that is wide relative to the differences between methods.
- Everything here is one dataset and one outcome year. It says nothing general about how often propensity methods recover experimental results.
- The treated group is the Dehejia-Wahba subsample, which keeps only men with 1974 earnings on record. LaLonde's original sample is larger.
- Overlap is poor. Most PSID units look nothing like the treated, so the weighted estimates lean on a small number of comparison workers.
- Ignorability is an assumption. Balance on observed covariates does not show that unobserved differences are absent.
""")
nb.cells=C; nb.metadata["kernelspec"]={"display_name":"Python 3","language":"python","name":"python3"}
nbf.write(nb,"lalonde_propensity.ipynb")
