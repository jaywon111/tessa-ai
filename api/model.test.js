// Unit tests for the statistical model, blending, odds movement and backtest.
// Run: node --test api/model.test.js  (stubs express/cors/blob, no network)
const test = require('node:test');
const assert = require('node:assert');
const fs = require('fs');
const os = require('os');
const path = require('path');
const Module = require('module');

// Stub runtime deps so the API module loads without node_modules.
const stubRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'tessa-stubs-'));
const stub = (name, code) => {
    const dir = path.join(stubRoot, name);
    fs.mkdirSync(dir, { recursive: true });
    fs.writeFileSync(path.join(dir, 'package.json'), '{"main":"index.js"}');
    fs.writeFileSync(path.join(dir, 'index.js'), code);
};
stub('express', 'function e(){const a=()=>{};a.use=()=>{};a.get=()=>{};a.all=()=>{};return a;} e.json=()=>((q,r,n)=>n&&n()); module.exports=e;');
stub('cors', 'module.exports=()=>((q,r,n)=>n&&n());');
stub('@vercel/blob', 'module.exports={put:async()=>{},list:async()=>({blobs:[]})};');
Module.globalPaths.push(stubRoot);
process.env.NODE_PATH = stubRoot;
Module._initPaths();

const t = require('./index.js')._test;

test('poisson probabilities are sane and ordered', () => {
    const p = t.modelProbabilities(1.6, 1.1);
    assert.ok(p.over['1.5'] > p.over['2.5'] && p.over['2.5'] > p.over['3.5']);
    assert.ok(p.over['2.5'] > 0.45 && p.over['2.5'] < 0.58);
    assert.ok(p.btts_yes > 0.45 && p.btts_yes < 0.65);
    const low = t.modelProbabilities(0.7, 0.6);
    assert.ok(low.over['2.5'] < 0.25);
});

test('blend weights stats/market/ai and shrinks on thin data', () => {
    const rich = t.blendProbability({ stats: 0.6, market: 0.55, ai: 0.7, quality: 1 });
    const thin = t.blendProbability({ stats: 0.6, market: 0.55, ai: 0.7, quality: 0 });
    assert.ok(rich > 0.58 && rich < 0.62);
    assert.ok(thin < rich && thin > 0.5);
    assert.strictEqual(t.blendProbability({}), null);
});

test('calibration nudges toward settled reality only with enough history', () => {
    const settled = Array.from({ length: 40 }, (_, i) => ({
        confidence_score: 70, result: i < 20 ? 'won' : 'lost',
    }));
    const adjusted = t.calibrateProbability(0.7, settled);
    assert.ok(adjusted < 0.7 && adjusted >= 0.59);
    assert.strictEqual(t.calibrateProbability(0.7, settled.slice(0, 5)), 0.7);
});

test('buildMatchModel uses form+xg, no future leakage', () => {
    const mk = (id, home, away, hg, ag, date) => ({
        id, utcDate: date, competition: { code: 'PL' },
        homeTeam: { id: home, name: `Team${home}` }, awayTeam: { id: away, name: `Team${away}` },
        score: { fullTime: { home: hg, away: ag } },
    });
    const finished = [];
    for (let i = 0; i < 10; i++) {
        finished.push(mk(i, 1, 3, 3, 1, `2026-11-${String(i + 1).padStart(2, '0')}T15:00:00Z`));
        finished.push(mk(100 + i, 4, 2, 0, 0, `2026-11-${String(i + 1).padStart(2, '0')}T18:00:00Z`));
    }
    // A future result must not change the model for an earlier kickoff.
    finished.push(mk(999, 1, 2, 0, 9, '2027-06-01T15:00:00Z'));
    const match = mk(500, 1, 2, null, null, '2026-12-01T15:00:00Z');
    match.score = { fullTime: { home: null, away: null } };
    const xg = { teams: {
        Team1: { matches: [{ date: '2026-11-20', xg_for: 2.4, xg_against: 0.8, shots: 18, big_chances: 3 }] },
        Team2: { matches: [{ date: '2026-11-20', xg_for: 0.6, xg_against: 2.2, shots: 7, big_chances: 0 }] },
    } };
    const model = t.buildMatchModel(match, finished, xg);
    assert.ok(model.lambda_home > model.lambda_away);
    assert.ok(model.probabilities.projected_total > 2.4 && model.probabilities.over['1.5'] > 0.65);
    assert.ok(model.data_quality > 0.5);
    assert.strictEqual(model.xg_weight, 0.55);
});

test('odds movement: history records and pending picks update', () => {
    const odds = imp => ({
        source: 'oddsdirect-bet365-live', fetched_at: '2026-12-30T00:00:00Z',
        totals: { '2.5': { implied_over_pct: imp, implied_under_pct: 100 - imp, best_over: 2.0, best_under: 1.9 } },
        btts: null,
    });
    const data = { generated_at: '2026-12-30T12:00:00Z', source: 'oddsdirect-bet365-live', events: [{
        league: 'PL', fixture_id: '42', home: 'Alpha', away: 'Beta',
        commence: '2027-01-02T15:00:00Z', status: 'scheduled',
        totals: odds(58).totals, btts: null,
    }] };
    const rec = t.recordOddsHistory({ fixtures: {} }, data);
    assert.strictEqual(rec.recorded, 1);
    const picks = [{
        api_id: 1, home_team: 'Alpha', away_team: 'Beta', game_time: '2027-01-02T15:00:00Z',
        market: 'OU', line: 2.5, pick: 'Over', result: 'pending', odds: odds(52),
    }];
    assert.strictEqual(t.updatePendingOdds(picks, data, rec.history), 1);
    assert.strictEqual(picks[0].odds_movement.implied_pp, 6);
    const enriched = t.enrichPick({ ...picks[0], confidence_score: 60, blended_probability: 60 });
    assert.strictEqual(enriched.odds_movement_pp, 6);
    assert.strictEqual(enriched.odds_movement_label, 'market steaming toward pick');
});

test('backtest metrics: brier, roi, drawdown, clv', () => {
    const pick = (id, result, odds, closing) => ({
        id, api_id: id, market: 'OU', line: 2.5, pick: 'Over', result, is_resolved: true,
        game_time: `2026-12-${String(id).padStart(2, '0')}T15:00:00Z`,
        confidence_score: 65, blended_probability: 65,
        odds: { totals: { '2.5': { implied_over_pct: 55, implied_under_pct: 45, best_over: odds, best_under: 2.1 } } },
        closing_odds: closing ? { totals: { '2.5': { implied_over_pct: 58, implied_under_pct: 42, best_over: closing, best_under: 2.0 } } } : null,
    });
    const bt = t.computeBacktest([pick(1, 'won', 2.0, 1.9), pick(2, 'lost', 2.0, null), pick(3, 'lost', 2.0, null)]);
    assert.strictEqual(bt.best_pick.n, 3);
    assert.strictEqual(bt.best_pick.wins, 1);
    assert.ok(bt.best_pick.brier > 0.3 && bt.best_pick.brier < 0.45);
    assert.strictEqual(bt.best_pick.profit_units, -1);
    assert.strictEqual(bt.best_pick.max_drawdown_units, 2);
    assert.ok(bt.best_pick.avg_clv_pct > 5);
    assert.ok(bt.note.includes('Not financial advice'));
    assert.ok(t.DISCLAIMER.includes('not financial or betting advice'));
});

test('bzzoiro consensus odds summarise to no-vig totals/btts', () => {
    const { totals, btts } = t.summarizeBzzoiroOdds({
        over_15_goals: 1.25, under_15_goals: 3.6,
        over_25_goals: 1.9, under_25_goals: 1.9,
        over_35_goals: null, under_35_goals: 1.4,
        btts_yes: 1.8, btts_no: 2.0,
    });
    assert.strictEqual(totals['2.5'].implied_over_pct, 50);
    assert.ok(totals['1.5'].implied_over_pct > 70);
    assert.strictEqual(totals['3.5'], undefined); // one-sided market dropped
    assert.ok(btts.implied_yes_pct > 50 && btts.best_yes === 1.8);
});

test('bzzoiro prediction normalises 0-100 probs and expected goals', () => {
    const pr = t.bzzoiroPrediction({
        over_under: { prob_over_15: 87.5, prob_over_25: 72.8, prob_over_35: 53.1 },
        btts: { prob_yes: 44.9 },
        expected_goals: { home: 2.98, away: 0.82 },
    });
    assert.ok(Math.abs(pr.over['2.5'] - 0.728) < 1e-9);
    assert.ok(Math.abs(pr.btts_yes - 0.449) < 1e-9);
    assert.strictEqual(pr.expected_total, 3.8);
    assert.ok(t.bzzoiroLine({ prediction: pr }).includes('P(over2.5)=73%'));
});

test('blend uses bzzoiro as a fourth signal, absent = old behaviour', () => {
    const base = { stats: 0.6, market: 0.55, ai: 0.6, quality: 1 };
    const without = t.blendProbability(base);
    const withBz = t.blendProbability({ ...base, bzzoiro: 0.8 });
    assert.ok(withBz > without);
    const against = t.blendProbability({ ...base, bzzoiro: 0.3 });
    assert.ok(against < without);
});
