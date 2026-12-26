"""PawDay model: donation-propensity logistic regression, numpy only.
Synthetic data (clearly labelled) until Kaggle starter data is joined by Bara.
No scraping of PetFinder.my. Deterministic seed."""
import json, numpy as np
rng=np.random.default_rng(42)
N=12000
# features: urgency, photo_quality, story_words_norm, days_waiting_norm, engagement, is_dog, age_norm, streak
urg=rng.beta(2,3,N); photo=rng.beta(3,2,N); story=rng.beta(2,2,N); wait=rng.beta(2,4,N)
eng=rng.beta(2,3,N); dog=rng.integers(0,2,N).astype(float); age=rng.beta(2,3,N); streak=rng.beta(1.5,3,N)
X=np.column_stack([urg,photo,story,wait,eng,dog,age,streak])
true=np.array([1.6,1.3,0.7,0.9,1.1,0.25,-0.4,0.8]); logit=-4.0+X@true+0.6*urg*photo
p=1/(1+np.exp(-logit)); y=(rng.random(N)<p).astype(float)
# amount for donors (USD), lognormal shifted by urgency/engagement
amount=np.where(y==1, np.exp(rng.normal(1.6+0.5*urg+0.3*eng,0.55,N)), 0)
idx=rng.permutation(N); tr,te=idx[:9000],idx[9000:]
mu,sd=X[tr].mean(0),X[tr].std(0); Z=(X-mu)/sd
def train(Z,y,l2=1e-3,epochs=600,lr=0.15):
    w=np.zeros(Z.shape[1]); b=0.0
    for _ in range(epochs):
        pr=1/(1+np.exp(-(Z@w+b))); g=pr-y
        w-=lr*(Z.T@g/len(y)+l2*w); b-=lr*g.mean()
    return w,b
w,b=train(Z[tr],y[tr])
def auc(s,y):
    o=np.argsort(s); r=np.empty(len(s)); r[o]=np.arange(1,len(s)+1)
    # average ranks for ties (rare with floats)
    return (r[y==1].sum()- (y==1).sum()*((y==1).sum()+1)/2)/((y==1).sum()*(y==0).sum())
for name,ix in [("train",tr),("test",te)]:
    pr=1/(1+np.exp(-(Z[ix]@w+b)))
    print(name, "AUC",round(float(auc(pr,y[ix])),4),"base_rate",round(float(y[ix].mean()),4),
          "pred_mean",round(float(pr.mean()),4),"avg_donation_usd",round(float(amount[ix][y[ix]==1].mean()),2))
# calibration deciles on test
pr=1/(1+np.exp(-(Z[te]@w+b))); qs=np.quantile(pr,np.linspace(0,1,11))
for i in range(10):
    m=(pr>=qs[i])&(pr<=qs[i+1] if i==9 else pr<qs[i+1])
    print(f"decile{i+1} pred={pr[m].mean():.3f} actual={y[te][m].mean():.3f} n={m.sum()}")
# policy simulation: ask-tier by propensity vs flat $5 ask, on test set (simulated, not real funds)
def policy(pr):
    ask=np.where(pr>0.45,15,np.where(pr>0.25,8,3))
    # conversion decays if ask too high relative to propensity
    conv=p[te]*np.exp(-np.maximum(0,ask-10)/25)
    return float((conv*ask).mean())
print("simulated revenue/visitor flat5",round(float((p[te]*5).mean()),3),"tiered",round(policy(pr),3))
model={"features":["urgency","photo_quality","story","wait","engagement","is_dog","age","streak"],
"mean":mu.tolist(),"std":sd.tolist(),"weights":w.tolist(),"bias":float(b),
"note":"Synthetic-data demo model; retrain on Kaggle starter data after Join. No PetFinder.my scraping."}
json.dump(model,open("model.json","w"),indent=2); print("wrote model.json")
