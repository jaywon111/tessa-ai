# Tessa AI

Football predictions tracker with a phone-first web app: sync fixtures, get AI-projected over/under picks with confidence levels, then grade results and track accuracy over time.

## Live app

https://tessa-aii.vercel.app

## What it does

- Best-pick mode: one pick per game, chosen by value score. Model probability, fair odds (1/p), and edge vs real book odds where that exact line has them; otherwise labelled no book odds. Weak fixtures are PASS. Other lines are rejected context, collapsed.
- Top Picks: daily ranking by edge/value score with elite/strong/lean tiers. Accumulator takes best picks only, one per game, with combined probability and risk warning.
- Daily Digest: best picks only, ranked, plus Copy Markdown export
- Accuracy view: best-pick record, flat-1u book ROI (real stored prices only), fair-odds ROI proxy, calibration (predicted vs actual), plus all-lines accuracy for context
- Results grading: pending games get graded as matches finish, manually or on the sync schedule

## Run locally

Static site, no build step:

```
npx serve .        # or any static file server
```

Open the printed URL in a browser.

## Deploy

Deployed on Vercel (`vercel --prod`). The serverless function in `api/` powers the sync/predict endpoint.

## Structure

- `index.html` — the whole app (UI + logic)
- `api/index.js` — serverless endpoint for data sync/prediction
- `sw.js`, `manifest.webmanifest`, `icons/` — PWA shell so it installs to a home screen
- `vercel.json` — deploy config

## Notes

Predictions are statistical projections for entertainment and research, not betting advice.
