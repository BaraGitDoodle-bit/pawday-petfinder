# PawDay — Turn a Daily Pet Moment into a Funded Day of Care

## Problem

Shelters are usually given one lonely Donate button and one flat ask. But an
urgent, well-photographed, long-waiting pet with an engaged community converts
very differently from a brand-new listing, and a donor on a 14-day streak behaves
differently from a first-time visitor. A flat ask ignores all of that. At the
other extreme, heavy AI stacks — hosted LLM calls, vector databases, always-on
servers — can cost more per user than the donation they help raise, which is
fatal for small rescues. PawDay is built for the gap in between: enough
intelligence to right-size every ask, at a running cost of essentially zero.

## System

PawDay turns a 30-second daily pet moment into a funded day of food, rescue and
vet care. Each day the donor meets one pet, sees its story, and keeps a streak
for returning. Behind the card, an 8-feature logistic-regression model scores the
pet story: urgency, photo quality, story strength, days waiting, community
engagement, species, age, and the donor's own streak. The predicted donation
propensity selects a right-sized ask — $3, $8 or $15 — and the interface shows
the top drivers behind the recommendation, so shelters can see *why* a story is
expected to convert and what to improve (a better photo, a stronger story).

Everything runs in the browser. The exported coefficients are embedded in a
single static page; moving any slider updates propensity, suggested ask,
expected value and top drivers instantly, with no server round-trip. The demo
checkout is clearly labelled and processes no real payment. In production, the
button plugs into the shelter's own payment link, so funds go directly to the
rescuer and PawDay never holds money.

## Model and validation — honestly labelled

The current demo model is trained on **clearly labelled synthetic data**
(n = 12,000, seed 42; 9,000 train / 3,000 held-out test), generated with known
feature effects so the pipeline, calibration and ask policy could be validated
end to end before access to the official starter data. Held-out test AUC is
**0.678**, and calibration deciles track predicted versus actual donation rate
closely (for example, top decile: 0.496 predicted vs 0.553 actual; bottom
decile: 0.109 vs 0.123). In a policy simulation on the test set, propensity-
tiered asks produce **$1.82 simulated revenue per visitor versus $1.31 for a
flat $5 ask (+39%)**.

These are simulation results on synthetic data, not real funds and not a
real-world performance claim.

Update (26 Dec 2026, after joining): retrained on real PetFinder Adoption
Prediction data (processed mirror of the Kaggle starter; train n = 11,994,
held-out dev n = 2,999; target AdoptionSpeed >= 3, i.e. long-stay). With
richer features (breed/state/colour/care one-hots, description length,
rescuer frequency) the long-stay model reaches **dev AUC 0.688** (train
0.694), up from 0.588 for the 8-feature browser proxy, with calibration
deciles tracking well (bottom decile 0.219 predicted vs 0.247 actual; top
decile 0.795 vs 0.810). Reproducible via `train_model_real.py`. The next step after joining the competition is to
retrain on the official Kaggle starter data with the same honest validation
(held-out AUC, calibration, policy simulation) and update every number in this
writeup, the notebook and the demo. The notebook reproduces the full pipeline
end to end with numpy only, so judges can rerun it exactly.

## Cost per 1,000 users vs funds raised

| Item | Cost per 1,000 users |
|---|---|
| Static hosting (free tier) | $0.00 |
| Model inference (runs in the donor's browser) | $0.00 |
| API keys / model serving / database | $0.00 |
| Domain, amortised (optional) | ~$0.01–$0.10 |
| **Total operating cost** | **≈ $0.00–$0.10** |

Against that, even a conservative 2% conversion at an $8 average gift raises
**$160 per 1,000 users** — roughly three orders of magnitude above operating
cost. Payment-processor fees exist in production but belong to the shelter's own
payment link; they are disclosed here rather than hidden inside a platform fee,
and PawDay itself takes no cut. This is the Budget Deployment case: the model is
small enough to ship to the donor's device, so there is no inference bill to
grow with success.

## Community engagement

The streak is the engagement engine: one pet a day, 30 seconds, a visible run of
funded days. Because the streak is also a model feature, returning donors
gradually receive better-calibrated asks instead of louder ones. Shelters get a
daily, shareable moment rather than a one-off campaign spike, and the top-driver
explanation turns each story into feedback the shelter can act on.

## Safeguards and limitations

PawDay never scrapes or queries live PetFinder.my; demo data is synthetic and
labelled as such in the interface, notebook and this writeup. Production adds
rate limits and verified-engagement weighting before streaks count toward
funding, so streaks cannot be farmed cheaply. Limitations are real: propensity
is not causality, the synthetic demo model must be retrained on starter data
before any performance claim, and shelters must supply honest urgency and photo
inputs — the model can only right-size an ask for the story it is given.

## Summary

A small model, a daily habit, and funded days of care: PawDay right-sizes every
ask with on-device ML, explains itself to shelters, keeps donors returning with
a streak, and costs about $0 per 1,000 users to run.
