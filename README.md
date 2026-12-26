# PawDay — PetFinder.my × Kaggle AI Fur Good

Fresh build 26 Dec 2026. Status: **built locally, NOT submitted, NOT joined.**
Join/accept-rules on Kaggle account `dokumenhilang` is Bara's click (only he clicks Join).

## Verified rules (26 Dec 2026, Kaggle rules + organizer page)
- Total $50,000: Main $20k/$10k/$5k; Category $5k each: Budget Deployment, Community Engagement, Premium Feature. Teams eligible for both.
- Entry/team-merger deadline 21 Feb 2027 23:59 UTC = 22 Feb 06:59 WIB. Final 28 Feb 2027 23:59 UTC = 1 Mar 2027 06:59 WIB. Winners 30 Apr 2027.
- Eligibility: 18+, worldwide except Crimea/DNR/LNR/Cuba/Iran/North Korea + US sanctions. **Indonesia eligible.** No degree. Team max 5, one submission, one account only.
- Deliverables: Writeup ≤1,500 words + cover/screenshots + YouTube ≤3 min + public Kaggle Notebook (end-to-end ML) + live demo link kept online through judging (+ public GitHub if code outside notebook) + cost per 1,000 users vs funds raised.
- Purely digital fundraising; **never scrape/query live PetFinder.my**. AMLT allowed. Winner licence: open source (MIT/Apache + CC BY 4.0). Winner signs eligibility + W-8BEN (foreign).
- Rubric: DS/Modeling 30, Impact/Viability 30, Functionality/UX 20, Cost/Margin 10, Writeup/Video 10. Top-100 shortlist from demo videos first.

Sources: https://www.kaggle.com/competitions/petfinder-ai-fur-good/rules · https://secure.petfinder.my/mobile/kaggle_aifurgood.htm

## PawDay
Daily pet moment + streak → on-device 8-feature logistic regression predicts donation
propensity → tiered ask $3/$8/$15. Static site, $0 inference. Targets Budget Deployment
+ Community Engagement, still eligible for Main Track.

- `index.html` — demo (demo checkout, no real payment)
- `train_model.py` — numpy-only training, synthetic labelled data, seed 42
- `notebook/pawday_model.ipynb` — Kaggle notebook draft (same code)
- `model.json` — exported coefficients embedded in the page
- Results: real-data long-stay model (`train_model_real.py`) dev AUC **0.688** (train 11,994 / held-out dev 2,999, target AdoptionSpeed>=3, calibration deciles in `model-real-v2.json`); synthetic demo sim AUC 0.678, tiered policy $1.82 vs flat $1.31 /visitor. Simulation, not real funds.

## Remaining before submit (gate)
1. ~~Join~~ done 26 Dec 2026 (dokumenhilang); real-data retrain done (dev AUC 0.688).
2. Deploy live demo (static, $0) + public GitHub repo.
3. Record ≤3 min YouTube walkthrough; screenshots/cover.
4. Finalize writeup ≤1,500 words incl. cost/1,000 users.
5. Submit only after Bara approval. Odds honest: category ~3–6%.
