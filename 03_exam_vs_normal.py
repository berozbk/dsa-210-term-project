"""Step 3 - Are stress days different from other days?  (Hypothesis-testing lectures)

H1: I watch a different NUMBER of videos on stress days than on other days.   (one day = one observation)
"Stress days" are defined in two ways: A = only the 5 exam days, B = the whole exam period (7-15 Nov).
(Definition B was added AFTER seeing that A gives a weaker result, because study days between exams are also low.)
Tools: Mann-Whitney U, randomization (permutation) test, Welch t-test on log counts, Cohen's d.
2 tests (definitions A and B) -> Bonferroni: alpha = 0.05 / 2 = 0.025.
"""
from common import *
from scipy import stats

rng = np.random.default_rng(SEED)
day = load_daily(); ALPHA = 0.05 / 2
out = {"alpha_bonferroni": ALPHA}

def randomization_test(a, b, n=20000):
    """Shuffle the exam/other labels many times; how often is the gap in medians as big as the real one?"""
    obs = np.median(a) - np.median(b); pool = np.concatenate([a, b]); hits = 0
    for _ in range(n):
        rng.shuffle(pool); hits += abs(np.median(pool[:len(a)]) - np.median(pool[len(a):])) >= abs(obs)
    return obs, (hits + 1) / (n + 1)

def cohens_d(a, b):
    sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return (a.mean() - b.mean()) / sp

def compare(col, flag, log=False):
    a, b = day.loc[day[flag] == 1, col].to_numpy(float), day.loc[day[flag] == 0, col].to_numpy(float)
    obs, p_rand = randomization_test(a, b)
    la, lb = (np.log(a), np.log(b)) if log else (a, b)
    return dict(n_exam_days=len(a), n_other_days=len(b), median_exam=np.median(a), median_other=np.median(b), median_gap=obs,
                randomization_p=p_rand, mannwhitney_p=stats.mannwhitneyu(a, b).pvalue,
                welch_t_p=stats.ttest_ind(la, lb, equal_var=False).pvalue, cohens_d=cohens_d(la, lb))

for flag in ("exam_day", "exam_period"):
    out[f"H1__{flag}"] = compare("n_videos", flag, log=True)
for k in [k for k in out if k.startswith("H")]:
    out[k]["significant_at_bonferroni_alpha"] = bool(out[k]["randomization_p"] < ALPHA)

fig, ax = plt.subplots(figsize=(5, 3.3))
ax.boxplot([day.loc[day.exam_period == 0, "n_videos"], day.loc[day.exam_period == 1, "n_videos"], day.loc[day.exam_day == 1, "n_videos"]],
           tick_labels=["other days", "exam period", "exam days only"]); ax.set_title("Videos per day")
savefig("03_exam_vs_other")
save_result("03_exam_vs_normal", out); print(json.dumps(out, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
