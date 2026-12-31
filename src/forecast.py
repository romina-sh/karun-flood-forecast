"""Three-day high-flow hindcast. Run from repository root."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

out = Path("results")
out.mkdir(exist_ok=True)
raw = json.loads(Path("data/karun.json").read_text())
q = pd.Series(raw["daily"]["river_discharge"], index=pd.to_datetime(raw["daily"]["time"]))
assert q.index.equals(pd.date_range("1997-01-01", "2024-12-31"))
assert np.isfinite(q).all() and (q >= 0).all()
q.groupby(q.index.month).describe().to_csv(out / "monthly.csv", index_label="month")

# Index features by issue date. Leave a three-day gap across the split.
z = np.log1p(q)
x = pd.DataFrame({f"lag_{k}": z.shift(k) for k in (0, 1, 2, 3, 7, 14)})
for k in (3, 7, 30):
    x[f"mean_{k}"] = z.rolling(k).mean()
phase = 2 * np.pi * q.index.dayofyear / 365.25
x["sin"], x["cos"] = np.sin(phase), np.cos(phase)
frame = x.assign(target=q.shift(-3)).dropna()
train = frame.loc[:"2016-12-28"]
test = frame.loc["2017-01-01":]
assert train.index.max() + pd.Timedelta(days=3) < test.index.min()
threshold = q.loc[:"2016"].quantile(.95)
features = list(x.columns)
mu, sd = train[features].mean(), train[features].std()

def design(rows):
    return np.column_stack([np.ones(len(rows)), (rows[features] - mu) / sd])

# Fixed ridge penalty, unpenalized intercept.
a = design(train)
penalty = np.diag([0.] + [1.] * len(features))
beta = np.linalg.solve(a.T @ a + penalty, a.T @ np.log1p(train.target))
result = pd.DataFrame(index=test.index)
result["valid_date"] = test.index + pd.Timedelta(days=3)
result["reference"] = test.target
result["persistence"] = q.loc[test.index]
result["ridge"] = np.maximum(0, np.expm1(design(test) @ beta))
assert np.isfinite(result.ridge).all()
# Weighted logistic regression for rare high-flow days.
# A balanced loss gives both classes equal total weight.
event = (train.target > threshold).to_numpy(dtype=float)
weights = np.where(event == 1, .5/event.mean(), .5/(1-event.mean()))
coef = np.zeros(a.shape[1])
def sigmoid(v):
    return 1/(1+np.exp(-np.clip(v, -35, 35)))

for iteration in range(60):
    p = sigmoid(a @ coef)
    gradient = a.T @ (weights * (p-event)) + penalty @ coef
    curvature = weights * p * (1-p)
    step = np.linalg.solve(a.T @ (curvature[:, None]*a) + penalty, gradient)
    coef -= step
    if np.linalg.norm(step) < 1e-8:
        break
else:
    raise RuntimeError("Logistic regression did not converge")
result["high_flow_score"] = sigmoid(design(test) @ coef)
result["high_flow_flag"] = result.high_flow_score >= .5

result.to_csv(out / "hindcasts.csv", index_label="issue_date", float_format="%.4f")

def score(pred, flag=None):
    high = result.reference > threshold
    if flag is None:
        flag = pred > threshold
    tp = int((high & flag).sum())
    fp = int((~high & flag).sum())
    fn = int((high & ~flag).sum())
    return dict(mae=None if pred is None else float((pred-result.reference).abs().mean()), hits=tp,
                false_alarms=fp, misses=fn, precision=tp/(tp+fp), recall=tp/(tp+fn))

metrics = {key: score(result[key]) for key in ("persistence", "ridge")}
metrics["logistic"] = score(None, result.high_flow_flag)
metrics.update(threshold=float(threshold), test_days=len(test))
report = json.dumps(metrics, indent=2)
(out / "metrics.json").write_text(report)
print(report)

# Fixed one-year example.
year = result[result.valid_date.dt.year == 2019]
svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="960" height="360" viewBox="0 0 960 360">',
       '<rect width="960" height="360" fill="#102535"/>']
def label(x, y, value, size=15, color="white"):
    svg.append(f'<text x="{x}" y="{y}" font-family="sans-serif" font-size="{size}" fill="{color}">{value}</text>')

label(35, 38, "Karun near Ahvaz   /   2019", 23)
label(35, 67, "Daily discharge (m³/s)   ·   logarithmic scale")
label(500, 67, "GloFAS", 16, "#4ee1ca")
label(625, 67, "3-day ridge", 16, "#ffbc65")
label(790, 67, "Training P95", 16, "#e59bcc")
def height(value):
    return 305 - 48 * (np.log10(max(value, 1)) - 1)
for tick in [10,100,1000,10000]:
    y = height(tick)
    label(22,y+5,tick,13)
    svg.append(f'<path d="M80 {y}H930" stroke="#375264"/>')
for i, date in enumerate(year.valid_date):
    if date.day == 1:
        label(80+i*850/364, 335, date.strftime("%b"), 13)
for values, color in [(year.reference,"#4ee1ca"), (year.ridge,"#ffbc65"), ([threshold]*365,"#e59bcc")]:
    points = " ".join(f"{80+i*850/364:.1f},{height(v):.1f}" for i,v in enumerate(values))
    svg.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="1.8"/>')
(out / "flow.svg").write_text("".join(svg)+"</svg>", encoding="utf8")

