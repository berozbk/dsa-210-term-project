"""Step 1 - turn the raw TikTok export into one small anonymous table: videos watched per day.

daily.csv : one row per day (videos watched, weekday, weekend flag, exam flags). No video links or ids.
"""
from common import *

raw = json.load(open(ROOT / CFG["raw_path"]))["Your Activity"]
w = pd.DataFrame(raw["Watch History"]["VideoList"])
w["date"] = pd.to_datetime(w["Date"]).dt.normalize()

daily = w.groupby("date").size().rename("n_videos").to_frame()
daily = daily.reindex(pd.date_range(daily.index.min(), daily.index.max()), fill_value=0)
daily.index.name = "date"
daily["dow"] = daily.index.dayofweek                          # Monday = 0
daily["weekend"] = (daily["dow"] >= 5).astype(int)
daily["exam_day"] = daily.index.isin(pd.to_datetime(CFG["exam_days"])).astype(int)
first, last = min(CFG["exam_days"]), max(CFG["exam_days"])
daily["exam_period"] = 0
daily.loc[first:last, "exam_period"] = 1
daily.reset_index().to_csv(PROC / "daily.csv", index=False)
print(f"{len(w):,} watched videos, {len(daily)} days ({daily.index.min().date()} to {daily.index.max().date()}), "
      f"exam days: {daily.exam_day.sum()}, exam period days: {daily.exam_period.sum()}")
