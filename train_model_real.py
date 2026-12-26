"""PawDay real-data model: long-stay risk (AdoptionSpeed>=3) logistic regression.
Data: processed mirror of the Kaggle PetFinder Adoption Prediction starter
(train.csv n=11,994 / dev.csv n=2,999). No scraping of PetFinder.my.
numpy + pandas only, deterministic. Richer features than the 8-feature
browser demo model: categorical one-hots (type/gender/size/fur/care/health/
state/colour/breed top-30), description length, rescuer frequency, etc.
"""
import json
import numpy as np
import pandas as pd

BASE = "data/petfinder_processed/"
tr = pd.read_csv(BASE + "train.csv")
dv = pd.read_csv(BASE + "dev.csv")
CATS = ["Type", "Gender", "MaturitySize", "FurLength", "Vaccinated",
        "Dewormed", "Sterilized", "Health", "State", "Color1", "Breed1"]
TOP = {c: tr[c].value_counts().head(30).index for c in CATS}
RESCUER_FREQ = tr.RescuerID.value_counts(normalize=True)


def feats(df):
    d = pd.DataFrame(index=df.index)
    desc = df.Description.fillna("")
    d["age"] = np.log1p(df.Age); d["fee"] = np.log1p(df.Fee)
    d["photo"] = df.PhotoAmt.fillna(0); d["video"] = df.VideoAmt.fillna(0)
    d["qty"] = df.Quantity
    d["desc_len"] = np.log1p(desc.str.len())
    d["desc_words"] = np.log1p(desc.str.split().str.len().fillna(0))
    d["has_name"] = (df.Name.fillna("") != "").astype(float)
    d["name_len"] = df.Name.fillna("").str.len()
    d["purebred"] = (df.Breed2 == 0).astype(float)
    d["mixed"] = (df.Breed1 != df.Breed2).astype(float)
    d["colors"] = (df[["Color1", "Color2", "Color3"]] > 0).sum(1)
    d["health_care"] = sum((df[c] == 1).astype(int) for c in
                           ["Vaccinated", "Dewormed", "Sterilized"])
    d["unknown_care"] = sum((df[c] == 3).astype(int) for c in
                            ["Vaccinated", "Dewormed", "Sterilized"])
    d["free"] = (df.Fee == 0).astype(float)
    d["baby"] = (df.Age <= 2).astype(float)
    d["senior"] = (df.Age >= 60).astype(float)
    d["photo_x_desc"] = d.photo * d.desc_words
    d["age_x_type"] = d.age * df.Type
    for c in CATS:
        for v in TOP[c]:
            d[f"{c}={v}"] = (df[c] == v).astype(float)
    d["rescuer_freq"] = np.log1p(df.RescuerID.map(RESCUER_FREQ).fillna(0) * len(tr))
    return d


def auc(s, y):
    o = np.argsort(s); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    ss = s[o]; i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and ss[j + 1] == ss[i]:
            j += 1
        if j > i:
            r[o[i:j + 1]] = r[o[i:j + 1]].mean()
        i = j + 1
    return float((r[y == 1].sum() - (y == 1).sum() * ((y == 1).sum() + 1) / 2)
                 / ((y == 1).sum() * (y == 0).sum()))


Xtr, Xdv = feats(tr), feats(dv)
ytr = (tr.AdoptionSpeed >= 3).astype(float).values
ydv = (dv.AdoptionSpeed >= 3).astype(float).values
mu, sd = Xtr.mean(), Xtr.std().replace(0, 1)
Ztr, Zdv = ((Xtr - mu) / sd).values, ((Xdv - mu) / sd).values
w, b = np.zeros(Ztr.shape[1]), 0.0
for _ in range(800):
    p = 1 / (1 + np.exp(-(Ztr @ w + b))); g = p - ytr
    w -= 0.2 * (Ztr.T @ g / len(ytr) + 0.001 * w); b -= 0.2 * g.mean()

ptr = 1 / (1 + np.exp(-(Ztr @ w + b))); pdv = 1 / (1 + np.exp(-(Zdv @ w + b)))
print(f"train n={len(ytr)} AUC {auc(ptr, ytr):.4f} | dev n={len(ydv)} AUC {auc(pdv, ydv):.4f}")
qs = np.quantile(pdv, np.linspace(0, 1, 11))
deciles = []
for i in range(10):
    m = (pdv >= qs[i]) & (pdv <= qs[i + 1] if i == 9 else pdv < qs[i + 1])
    deciles.append({"pred": round(float(pdv[m].mean()), 3),
                    "actual": round(float(ydv[m].mean()), 3), "n": int(m.sum())})
    print(f"dev decile{i+1} pred={deciles[-1]['pred']} actual={deciles[-1]['actual']} n={m.sum()}")
coef = pd.Series(w, index=Xtr.columns).sort_values(key=abs, ascending=False)
print("top drivers:\n", coef.head(10).round(3).to_string())
json.dump({"features": list(Xtr.columns), "mean": mu.tolist(), "std": sd.tolist(),
           "weights": w.tolist(), "bias": float(b), "n_train": int(len(ytr)),
           "n_dev": int(len(ydv)), "train_auc": round(auc(ptr, ytr), 4),
           "dev_auc": round(auc(pdv, ydv), 4), "dev_deciles": deciles,
           "note": "Real PetFinder Adoption Prediction processed mirror of Kaggle "
                   "starter; target AdoptionSpeed>=3 (long-stay); no scraping."},
          open("model-real-v2.json", "w"), indent=2)
print("wrote model-real-v2.json")
