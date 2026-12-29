# Does exam stress really change how I use TikTok — or is it just normal ups and downs?

**DSA 210 – Introduction to Data Science · term project · Sabancı University**
Data: my own TikTok data export (19 May – 17 Nov 2026): 116,676 watched videos, 181 complete days.

## Research question
> **Does exam stress change my TikTok use, or is the drop I see only normal fluctuation?**

## Data
I requested my data from TikTok (`Your Activity → Watch History`) and counted the videos I watched each day.
**Exam days** (one exam per day): 7, 9, 12, 14 and 15 November 2026. I look at "stress time" in two ways:
* **A – exam days only** (5 days)
* **B – exam period**: every day from the first to the last exam, 7–15 Nov (9 days, study days in between included)

Definition B was added *after* I saw that A gives a weaker result: my usage is also very low on the study days between the exams (e.g. 140 videos on 10 Nov and 81 on 13 Nov), and those days were counted as "normal" in A.

## Steps (each uses a tool from the course)
| Step | Question | Tools from the lectures | Script |
|---|---|---|---|
| 1 | Count videos per day | pandas | `01_prepare.py` |
| 2 | What does my usage look like? Does a day depend on the previous day? | line plot, 7-day moving average, ACF, Ljung-Box (Time Series) | `02_explore.py` |
| 3 | Are stress days different from other days? | Mann-Whitney, randomization test, Welch t-test, Cohen's d, Bonferroni (Hypothesis Testing) | `03_exam_vs_normal.py` |
| 4 | Is the exam the *cause*? | confounders, propensity score, matching, weighting (IPW), outcome model, SMD balance, overlap (Causal Inference) | `04_causal.py` |

## Results

### Step 2 – Look at the data
![](figures/02_daily_with_moving_average.png)
* I watch a median of **562 videos per day** (range 62–2,668).
* Days are not independent: correlation with the previous day is **0.57**, and the Ljung-Box test finds clear memory (p ≈ 3·10⁻²²). *Consequence: p-values in step 3 are more optimistic than they look.*

### Step 3 – Videos per day: stress days vs other days (Bonferroni over 2 tests: α = 0.05/2 = 0.025)
| Definition | Stress days (median) | Other days (median) | Randomization p | Mann-Whitney p | Welch t (log) p | Cohen's d |
|---|---|---|---|---|---|---|
| A: exam days | 337 | 569 | 0.23 | 0.061 | 0.048 | −0.56 |
| B: exam period | **235** | **580** | 0.026 | **0.001** | **0.0024** | **−1.06** (large) |

* **Exam days alone (A): no clear difference** — only 5 days, and several "normal" days next to the exams are just as low.
* **Exam period (B): fairly strong evidence** — Mann-Whitney and Welch are below 0.025 and the effect is large; the randomization test (p ≈ 0.026) sits right at the threshold, so I call it "strong but not clear-cut".

![](figures/03_exam_vs_other.png)

### Step 4 – Cause or coincidence?
Estimated change in videos per day (outcome = log count, shown as %), adjusting for weekend and my recent habit level (mean of the previous 7 normal days):

| Method | A: exam days | B: exam period |
|---|---|---|
| Naive difference | −35 % | −55 % |
| Matching | −48 % | −50 % |
| Outcome model | −34 % | −58 % |
| Weighting (IPW) | −96 % ⚠ | −63 % |
| Balance after weighting (\|SMD\| of recent habit; goal < 0.1) | 1.05 ✗ | 0.02 ✓ |

![](figures/04_estimates_exam_period.png)
* For **B** the groups become well balanced after weighting and the four methods agree on roughly **−50 % to −63 %**.
* For **A** the adjustment does not work (|SMD| ≈ 1, IPW −96 %): my usage was already low in the days *before* each exam, so exam days have no comparable "normal" twins. I do not trust the A estimates.
* Moving average: during the exam period my 7-day average was **261** videos/day. It was lower once before (**182 on 21 Sep 2026**), and **5.4 %** of other days are below the exam level. So the exam period is unusual, but not unique.

## Conclusion
During the exam period (7–15 Nov) I watched **about half as many videos** as usual (roughly −50 % to −60 %), and weekends or my recent habits do not explain it. The drop is not just on exam days: it covers the study days around them.
But I **cannot prove that the exam caused it**: there is only one exam period, there may be hidden confounders (start of term, mood, other deadlines — the lecture says these cannot be tested), my days are correlated with each other, and a similarly low level happened in September without exams.

## Limitations
* One person, one app, six months; results describe me only.
* Only one exam period (the data ends 17 Nov).
* Definition B was chosen after seeing the first results, so treat its p-values as exploratory.
* Time zone of the export is unknown; I assumed local time.

Exam dates are set in `config.yaml`.
