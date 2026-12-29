"""Step 2 - Look at the data first, and check whether a day depends on the previous day.
(Time Series lecture: line plot, 7-day moving average, ACF, Ljung-Box)
"""
from common import *
from statsmodels.tsa.stattools import acf
from statsmodels.stats.diagnostic import acorr_ljungbox

day = load_daily()
y = day.set_index("date")["n_videos"]
out = {"daily_videos_median": float(y.median()), "daily_videos_min": int(y.min()), "daily_videos_max": int(y.max())}

fig, ax = plt.subplots(figsize=(10, 3.4))
ax.plot(y.index, y, lw=.8, alpha=.5, label="videos per day")
ax.plot(y.index, y.rolling(7, center=True).mean(), lw=2, label="7-day moving average")
ax.axvspan(min(CFG["exam_days"]), max(CFG["exam_days"]), color="tab:orange", alpha=.15, label="exam period")
for i, d in enumerate(CFG["exam_days"]):
    ax.axvline(pd.Timestamp(d), color="tab:red", lw=1.2, label="exam day" if i == 0 else None)
ax.set_title("Videos I watched per day"); ax.legend(frameon=False); savefig("02_daily_with_moving_average")

# memory: is today's count related to yesterday's?  (Ljung-Box with m = 10, as in the lecture)
r = acf(y, nlags=7)
out["acf_lag1"] = float(r[1])
out["ljung_box_p_m10"] = float(acorr_ljungbox(y, lags=[10])["lb_pvalue"].iloc[0])
save_result("02_explore", out); print(json.dumps(out, indent=1))
