"""Step 4 - Is the drop CAUSED by the exam block, or is it something else?  (Causal Inference lecture)

Treatment T = "stress day": run twice, T = exam_day (5 exam days) and T = exam_period (7-15 Nov).   Outcome Y = log(videos watched that day)
 (log, so a difference of Y reads as a percentage change).
Confounders we can measure (they affect both 'is it an exam day' and 'how much I scroll'):
  weekend         - weekends differ in free time
  baseline7       - my recent habit: mean of Y over the previous 7 NON-exam days
Methods exactly as in the lecture: naive difference, propensity score e(x), matching (1-NN twin),
inverse-propensity weighting (IPW), outcome model (two linear regressions), balance check (SMD), overlap check.
"""
from common import *
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.neighbors import KNeighborsRegressor

def run(T):
    df = load_daily().copy(); df["Y"] = np.log(df["n_videos"])
    non_exam_Y = df["Y"].where(df[T] == 0)
    df["baseline7"] = non_exam_Y.shift(1).rolling(7, min_periods=3).mean()      # only days BEFORE today
    df["baseline7"] = df["baseline7"].fillna(df["Y"].iloc[:7].mean())
    X = df[["weekend", "baseline7"]]; Y = "Y"
    out = {}

    # naive: just compare the two groups
    naive = df.loc[df[T] == 1, Y].mean() - df.loc[df[T] == 0, Y].mean()

    # propensity score e(x) = P(exam day | confounders)
    df["e"] = LogisticRegression(max_iter=1000).fit(X, df[T]).predict_proba(X)[:, 1]
    out["propensity_range_exam"] = [float(df.loc[df[T] == 1, "e"].min()), float(df.loc[df[T] == 1, "e"].max())]
    out["propensity_range_other"] = [float(df.loc[df[T] == 0, "e"].min()), float(df.loc[df[T] == 0, "e"].max())]

    # matching: every day gets a twin from the other group (1-NN on the score)
    tr, un = df[df[T] == 1], df[df[T] == 0]
    twin = lambda pool: KNeighborsRegressor(n_neighbors=1).fit(pool[["e"]], pool[Y])
    matching = np.r_[tr[Y] - twin(un).predict(tr[["e"]]), twin(tr).predict(un[["e"]]) - un[Y]].mean()

    # weighting (IPW)
    n, t, y, e = len(df), df[T], df[Y], df["e"]
    ipw = (t * y / e).sum() / n - ((1 - t) * y / (1 - e)).sum() / n
    out["max_ipw_weight"] = float(np.max(np.where(t == 1, 1 / e, 1 / (1 - e))))

    # outcome model: predict both worlds with two regressions
    m1 = LinearRegression().fit(X[t == 1], y[t == 1]); m0 = LinearRegression().fit(X[t == 0], y[t == 0])
    outcome_model = (m1.predict(X) - m0.predict(X)).mean()

    # did the adjustment balance the groups?  |SMD| before / after weighting (rule of thumb: < 0.1 is good)
    w = np.where(t == 1, 1 / e, 1 / (1 - e))
    def smd(x, weights=None):
        weights = np.ones(len(x)) if weights is None else weights
        a, b = (t == 1).to_numpy(), (t == 0).to_numpy()
        m_a, m_b = np.average(x[a], weights=weights[a]), np.average(x[b], weights=weights[b])
        return float((m_a - m_b) / np.sqrt((x[a].var() + x[b].var()) / 2))
    out["abs_SMD_before"] = {c: abs(smd(X[c].to_numpy(float))) for c in X}
    out["abs_SMD_after_ipw"] = {c: abs(smd(X[c].to_numpy(float), w)) for c in X}


    # one more look with the 7-day moving average (Time Series lecture): has my usage been this low BEFORE, outside exam time?
    ma = df.set_index("date")["n_videos"].rolling(7, center=True).mean()
    exam_level = ma[df.set_index("date")[T] == 1].mean()
    others = ma[df.set_index("date")[T] == 0].dropna()
    out["moving_avg_during_exam"] = float(exam_level)
    out["lowest_moving_avg_outside_exam"] = dict(value=float(others.min()), date=str(others.idxmin().date()))
    out["share_of_other_days_with_moving_avg_below_exam_level"] = float((others <= exam_level).mean())

    est = {"naive": naive, "matching": matching, "weighting_ipw": ipw, "outcome_model": outcome_model}
    out["effect_on_log_scale"] = est
    out["effect_in_percent"] = {k: float(100 * (np.exp(v) - 1)) for k, v in est.items()}
    if T == "exam_period":
      fig, ax = plt.subplots(figsize=(6, 3)); ax.barh(list(out["effect_in_percent"]), list(out["effect_in_percent"].values()))
      ax.axvline(0, c="k", lw=.8); ax.set_xlabel("estimated change in videos per day (%)"); ax.set_title("Exam period: four estimates"); savefig(f"04_estimates_{T}")
    return out

all_out = {T: run(T) for T in ("exam_day", "exam_period")}
save_result("04_causal", all_out); print(json.dumps(all_out, indent=1))
