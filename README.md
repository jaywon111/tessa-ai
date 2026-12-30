# Tessa AI

Football predictions tracker with a phone-first web app: sync fixtures, get AI-projected over/under picks with confidence levels, then grade results and track accuracy over time.

## Live app

https://tessa-aii.vercel.app

## What it does

- Best-pick mode: one pick per game, chosen by value score. Model probability, fair odds (1/p), and edge vs real book odds where that exact line has them; otherwise labelled no book odds. Weak fixtures are PASS. Other lines are rejected context, collapsed.
- Top Picks: daily ranking by edge/value score with elite/strong/lean tiers. Accumulator takes best picks only, one per game, with combined probability and risk warning.
- Daily Digest: best picks only, ranked, plus Copy Markdown export
- Statistical model: recency-weighted venue form + PitchAPI xG -> expected goals -> Poisson/Dixon-Coles probabilities, blended with market odds and AI confidence, calibrated on settled picks; thin data shrinks toward 50% and weak fixtures PASS
- Odds movement: every sync snapshots bet365 prices (OddsDirect live key or committed snapshot) into blob history; pending picks show market movement in percentage points and settled picks show CLV vs closing price
- Accuracy view: best-pick record, backtest (Brier score, log loss, calibration error, flat-1u book ROI at pick-time prices, max drawdown, avg CLV, by market/line/tier), fair-odds ROI proxy, calibration (predicted vs actual), plus all-lines accuracy for context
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

Predictions are statistical projections for education and research. Not financial or betting advice; probabilities are estimates, not guarantees, and past performance does not predict future results. Never stake money you cannot afford to lose. 18+ where applicable.

Live odds/xG need `ODDS_DIRECT_API_KEY` and `PITCHAPI_API_KEY` set in Vercel env by the owner; without them Tessa uses committed snapshots (odds 48h, xG 14d) refreshed via Muse connectors.

Tests: `node --test api/model.test.js`
