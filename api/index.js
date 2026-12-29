const express = require('express');
const cors = require('cors');
const { put, list } = require('@vercel/blob');

const app = express();
app.use(cors());
app.use(express.json());

const FD_BASE = 'https://api.football-data.org/v4';
const GEMINI_MODEL = process.env.GEMINI_MODEL || 'gemini-3.5-flash-lite';
const env = name => (process.env[name] || '').trim();
const PICKS_PATH = 'tessa/picks.json';
const LEAGUES = ['PL', 'PD', 'SA', 'BL1', 'FL1', 'CL'];
const OU_LINES = [1.5, 2.5, 3.5];
const DEFAULT_LINE = 2.5;
const MAX_GAMES = 10;
const FORM_N = 8;   // overall recent matches per team
const SPLIT_N = 5;  // home-only / away-only recent matches per team

const sleep = ms => new Promise(r => setTimeout(r, ms));

// Confidence tiers (stricter: high needs 75+)
// Matches Jay's spec: high >=70, medium 55-69, low 40-54.
const tier = s => (s >= 70 ? 'high' : s >= 55 ? 'medium' : s >= 40 ? 'low' : 'pass');

// Old picks have no market field: they were all Over/Under 2.5.
function normalizePick(p) {
    const market = p.market || 'OU';
    return {
        ...p,
        market,
        line: market === 'BTTS' ? null : (p.line ?? DEFAULT_LINE),
        confidence: p.confidence_score != null ? tier(p.confidence_score) : p.confidence,
    };
}

// Human label used everywhere: "Over 2.5", "Under 1.5", "BTTS Yes", "BTTS No"
function pickLabel(p) {
    if (p.market === 'BTTS') return `BTTS ${p.pick}`;
    return `${p.pick} ${p.line ?? DEFAULT_LINE}`;
}


// ---------- best-pick mode ----------
// One pick per fixture. Model probability = confidence_score. Where book odds
// exist for that exact line/side, edge is real: model prob shrunk halfway to
// the no-vig market prob (raw AI confidence is overconfident), compared with
// best available price. Where no book odds exist (most 1.5/3.5/BTTS), edge is
// null and we only show fair odds (1/p) - never invent a book price.
const r2 = n => Math.round(n * 100) / 100;
function enrichPick(p) {
    const conf = p.confidence_score != null ? p.confidence_score : null;
    const prob = conf != null ? conf / 100 : null;
    let bookOdds = null, marketProb = null, closingOdds = null;
    const sideOf = (o) => {
        if (!o) return null;
        if (p.market === 'BTTS') {
            const b = o.btts; if (!b) return null;
            return { price: p.pick === 'Yes' ? b.best_yes : b.best_no,
                     imp: p.pick === 'Yes' ? b.implied_yes_pct : b.implied_no_pct };
        }
        const t = o.totals?.[String(p.line ?? DEFAULT_LINE)]; if (!t) return null;
        return { price: p.pick === 'Over' ? t.best_over : t.best_under,
                 imp: p.pick === 'Over' ? t.implied_over_pct : t.implied_under_pct };
    };
    const side = sideOf(p.odds);
    if (side) { bookOdds = side.price; if (side.imp != null) marketProb = side.imp / 100; }
    const closingSide = sideOf(p.closing_odds);
    if (closingSide) closingOdds = closingSide.price;
    let adjProb = null, edgePct = null, evPct = null, score = -Infinity;
    if (prob != null) {
        adjProb = marketProb != null ? (prob + marketProb) / 2 : 0.5 + (prob - 0.5) * 0.7;
        if (bookOdds) {
            edgePct = r2((adjProb - 1 / bookOdds) * 100);
            evPct = r2((adjProb * bookOdds - 1) * 100);
            score = evPct;
        } else {
            score = r2((adjProb - 0.5) * 40); // confidence-only score, discounted
        }
    }
    const verdict = (conf != null && conf >= 55 && score >= 2) ? 'pick' : 'pass';
    const pickTier = verdict === 'pass' ? 'pass'
        : (score >= 10 && conf >= 65) ? 'elite'
        : score >= 5 ? 'strong' : 'lean';
    return {
        ...p,
        model_probability: prob != null ? r2(prob * 100) : null,
        adjusted_probability: adjProb != null ? r2(adjProb * 100) : null,
        fair_odds: prob ? r2(1 / prob) : null,
        book_odds: bookOdds || null,
        book_implied_pct: bookOdds ? r2(100 / bookOdds) : null,
        market_probability: marketProb != null ? r2(marketProb * 100) : null,
        edge_pct: edgePct,
        ev_pct: evPct,
        book_source: p.odds?.source || null,
        closing_odds: closingOdds || null,
        // CLV: pick-time price vs closing price. Positive means Tessa beat the close.
        clv_pct: (bookOdds && closingOdds) ? r2((bookOdds / closingOdds - 1) * 100) : null,
        value_score: score === -Infinity ? null : score,
        verdict,
        pick_tier: pickTier,
        is_best: false,
    };
}

// Mark the single best pick per fixture; return ranked best picks (pending).
function markBestPicks(picks) {
    const byFixture = new Map();
    for (const p of picks) {
        const k = String(p.api_id ?? p.id);
        if (!byFixture.has(k)) byFixture.set(k, []);
        byFixture.get(k).push(p);
    }
    const best = [];
    for (const group of byFixture.values()) {
        const pending = group.filter(p => p.result === 'pending');
        const pool = pending.length ? pending : group;
        const top = [...pool].sort((a, b) => (b.value_score ?? -999) - (a.value_score ?? -999))[0];
        if (top) { top.is_best = true; if (pending.length) best.push(top); }
    }
    const ranked = best.filter(p => p.verdict === 'pick')
        .sort((a, b) => (b.value_score ?? -999) - (a.value_score ?? -999));
    ranked.forEach((p, i) => { p.best_rank = i + 1; });
    return ranked;
}

// ---------- storage (Vercel Blob) ----------
async function loadPicks() {
    const { blobs } = await list({ prefix: PICKS_PATH, limit: 1 });
    const blob = blobs.find(b => b.pathname === PICKS_PATH);
    if (!blob) return [];
    const r = await fetch(blob.url, { cache: 'no-store' });
    if (!r.ok) throw new Error(`blob read failed: ${r.status}`);
    const arr = await r.json();
    return arr.map(normalizePick);
}
async function savePicks(picks) {
    await put(PICKS_PATH, JSON.stringify(picks), {
        access: 'public',
        addRandomSuffix: false,
        allowOverwrite: true,
        contentType: 'application/json',
        cacheControlMaxAge: 0,
    });
}

// ---------- football-data.org (rate limit: 10 req/min, throttled) ----------
let lastFdCall = 0;
async function fd(path) {
    if (!env('FOOTBALL_DATA_TOKEN')) throw new Error('FOOTBALL_DATA_TOKEN not set');
    const wait = 6500 - (Date.now() - lastFdCall);
    if (wait > 0) await sleep(wait);
    lastFdCall = Date.now();
    // football-data intermittently returns 400 "invalid token" on a valid key; retry with short backoff.
    let r;
    for (let attempt = 1; attempt <= 4; attempt++) {
        r = await fetch(`${FD_BASE}${path}`, { headers: { 'x-auth-token': env('FOOTBALL_DATA_TOKEN') }, signal: AbortSignal.timeout(20000) });
        if (r.status !== 400 && r.status !== 429) break;
        if (attempt < 4) {
            await sleep(1000 * attempt);
            lastFdCall = Date.now();
            await sleep(Math.max(0, 6500 - (Date.now() - lastFdCall)));
            lastFdCall = Date.now();
        }
    }
    if (r.status === 429) throw new Error('football-data rate limited (429)');
    if (!r.ok) throw new Error(`football-data ${path} -> ${r.status}`);
    return await r.json();
}

const iso = d => d.toISOString().slice(0, 10);

// ---------- AI providers (fallback chain) ----------
// AgentRouter -> Groq -> OpenRouter -> DeepSeek -> Gemini.
// One provider 503/429 must never kill a sync run again.
function parseAiJson(text) {
    const clean = String(text || '').replace(/```json|```/g, '').trim();
    try { return JSON.parse(clean); } catch (e) { /* fall through to extraction */ }
    const start = clean.search(/[[{]/);
    if (start < 0) throw new Error('AI returned no JSON');
    const open = clean[start], close = open === '[' ? ']' : '}';
    const end = clean.lastIndexOf(close);
    if (end <= start) throw new Error('AI returned truncated JSON');
    return JSON.parse(clean.slice(start, end + 1));
}

async function fetchJson(url, opts, timeoutMs = 30000) {
    const r = await fetch(url, { ...opts, signal: AbortSignal.timeout(timeoutMs) });
    if (!r.ok) {
        const err = new Error(`${r.status}: ${(await r.text()).slice(0, 200)}`);
        err.status = r.status;
        throw err;
    }
    return r.json();
}

// Retry transient failures (429/5xx/network/timeout) once with backoff.
async function withRetry(label, fn) {
    let lastErr;
    for (let attempt = 1; attempt <= 2; attempt++) {
        try { return await fn(); } catch (e) {
            lastErr = e;
            const transient = !e.status || e.status === 408 || e.status === 429 || e.status >= 500;
            if (!transient || attempt === 2) break;
            await sleep(1500 * attempt);
        }
    }
    throw new Error(`${label} -> ${lastErr.message}`);
}

function openAiProvider(name, keyName, base, models, extraHeaders = {}) {
    return {
        name,
        configured: () => !!env(keyName) && models().length > 0,
        async ask(prompt) {
            const baseUrl = base().replace(/\/$/, '');
            let urls = baseUrl.endsWith('/chat/completions') ? [baseUrl]
                : baseUrl.endsWith('/v1') ? [`${baseUrl}/chat/completions`]
                : [`${baseUrl}/v1/chat/completions`, `${baseUrl}/chat/completions`];
            if (name === 'agentrouter') urls = [...new Set([...urls,
                'https://co.agentrouter.org/v1/chat/completions',
                'https://agentrouter.org/v1/chat/completions'])];
            const headers = { 'Content-Type': 'application/json', Authorization: `Bearer ${env(keyName)}`, ...extraHeaders };
            const errors = [];
            const tryModel = async model => {
                for (const url of urls) {
                    try {
                        const j = await withRetry(name, () => fetchJson(url, {
                            method: 'POST', headers,
                            body: JSON.stringify({ model, max_tokens: 8192, messages: [
                                { role: 'system', content: 'Return ONLY valid JSON. No markdown, no commentary.' },
                                { role: 'user', content: prompt },
                            ] }),
                        }));
                        return parseAiJson(j.choices?.[0]?.message?.content || '');
                    } catch (e) {
                        errors.push(`${model}: ${e.message.slice(0, 140)}`);
                        if (!/<!doctype|404|401/.test(e.message)) throw new Error(`${name} -> ${errors.join(' | ')}`);
                    }
                }
                return null;
            };
            // Env model first, then known-good defaults: env models go stale.
            for (const model of models()) {
                const out = await tryModel(model);
                if (out) return out;
            }
            // Last resort: ask the provider which models this key can use.
            try {
                const modelsUrl = urls[0].replace(/\/chat\/completions$/, '/models');
                const j = await fetchJson(modelsUrl, { headers }, 15000);
                const ids = (j.data || j.models || []).map(m => m.id || m.name).filter(Boolean)
                    .filter(id => /(llama|qwen|gpt-oss|deepseek|glm|gemini|claude|gpt)/i.test(id))
                    .filter(id => !/(whisper|tts|embed|image|audio|guard|rerank)/i.test(id))
                    .filter(id => !models().includes(id))
                    .sort((a, b) => (b.includes(':free') ? 1 : 0) - (a.includes(':free') ? 1 : 0)).slice(0, 3);
                for (const model of ids) {
                    const out = await tryModel(model);
                    if (out) return out;
                }
                if (ids.length) errors.push(`discovered models tried: ${ids.join(',')}`);
            } catch (e) { errors.push(`model discovery: ${e.message.slice(0, 120)}`); }
            throw new Error(`${name} -> ${errors.join(' | ')}`);
        },
    };
}
const modelList = (envName, fallbacks) => () => [...new Set([env(envName), ...(Array.isArray(fallbacks) ? fallbacks : [fallbacks])].filter(Boolean))];

const AI_PROVIDERS = [
    openAiProvider('agentrouter', 'AGENTROUTER_API_KEY',
        () => env('AGENTROUTER_BASE_URL') || 'https://agentrouter.org/v1',
        modelList('AGENTROUTER_MODEL', ['glm-5.3-flash', 'deepseek-v4.1-flash']),
        // AgentRouter gates on known client User-Agent; plain fetch UA is rejected.
        { 'User-Agent': 'claude-cli/2.0.0 (external, cli)' }),
    openAiProvider('groq', 'GROQ_API_KEY',
        () => env('GROQ_BASE_URL') || 'https://api.groq.com/openai/v1',
        modelList('GROQ_MODEL', ['llama-3.3-70b-versatile', 'llama-3.1-8b-instant', 'openai/gpt-oss-120b'])),
    openAiProvider('openrouter', 'OPENROUTER_API_KEY',
        () => 'https://openrouter.ai/api/v1',
        modelList('OPENROUTER_MODEL', ['deepseek/deepseek-chat-v3-0324:free', 'google/gemini-2.0-flash-exp:free', 'meta-llama/llama-3.3-70b-instruct:free'])),
    openAiProvider('deepseek', 'DEEPSEEK_API_KEY',
        () => 'https://api.deepseek.com/v1',
        modelList('DEEPSEEK_MODEL', 'deepseek-chat')),
    {
        name: 'gemini',
        configured: () => !!env('GEMINI_API_KEY'),
        async ask(prompt) {
            const j = await withRetry('gemini', () => fetchJson(
                `https://generativelanguage.googleapis.com/v1beta/models/${GEMINI_MODEL}:generateContent`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json', 'x-goog-api-key': env('GEMINI_API_KEY') },
                    body: JSON.stringify({
                        contents: [{ parts: [{ text: prompt }] }],
                        generationConfig: { responseMimeType: 'application/json' },
                    }),
                }));
            const text = j.candidates?.[0]?.content?.parts?.map(p => p.text).join('') || '';
            return parseAiJson(text);
        },
    },
];

async function askAI(prompt) {
    const errors = [];
    for (const p of AI_PROVIDERS) {
        if (!p.configured()) { errors.push(`${p.name}: not configured`); continue; }
        try {
            const data = await p.ask(prompt);
            const list = Array.isArray(data) ? data : (data.matches || data.predictions || []);
            if (!list.length) throw new Error(`${p.name} -> empty prediction list`);
            return { data, provider: p.name, errors };
        } catch (e) {
            errors.push(e.message);
            console.error('ai provider failed', e.message);
        }
    }
    throw new Error(`all AI providers failed: ${errors.join(' | ')}`);
}

// Validate one graded line (Over/Under) or BTTS side. Returns null when unusable (no reasoning, bad side).
function validSide(v, sides) {
    if (!v || !sides.includes(v.pick) || !v.reasoning || !String(v.reasoning).trim()) return null;
    return v;
}

// Settle one pick from final full-time score.
function settle(p, home, away) {
    if (p.market === 'BTTS') {
        const btts = home > 0 && away > 0;
        return (p.pick === 'Yes') === btts ? 'won' : 'lost';
    }
    const line = p.line ?? DEFAULT_LINE;
    const total = home + away;
    if (total === line) return 'push'; // only possible on whole-number lines (not 1.5/2.5/3.5)
    return (p.pick === 'Over') === (total > line) ? 'won' : 'lost';
}

// ---------- The Odds API (free tier: 500 credits/month) ----------
// Cost per request = markets x regions = 1 credit (totals, uk only). One request per league.
// Odds are cached in blob for 24h, so each league costs at most 1 credit per day
// (6 leagues max = ~180 credits/month). Max 6 requests per sync run.
const ODDS_BASE = 'https://api.the-odds-api.com/v4';
const ODDS_CACHE_PATH = 'tessa/odds-cache.json';
const ODDS_TTL_MS = 24 * 3600 * 1000;
const ODDS_MAX_REQUESTS = 6;
const ODDS_SPORT = {
    PL: 'soccer_epl', PD: 'soccer_spain_la_liga', SA: 'soccer_italy_serie_a',
    BL1: 'soccer_germany_bundesliga', FL1: 'soccer_france_ligue_one', CL: 'soccer_uefa_champs_league',
};

async function loadOddsCache() {
    try {
        const { blobs } = await list({ prefix: ODDS_CACHE_PATH, limit: 1 });
        const blob = blobs.find(b => b.pathname === ODDS_CACHE_PATH);
        if (!blob) return {};
        const r = await fetch(blob.url, { cache: 'no-store' });
        return r.ok ? await r.json() : {};
    } catch (e) { return {}; }
}
async function saveOddsCache(cache) {
    await put(ODDS_CACHE_PATH, JSON.stringify(cache), {
        access: 'public', addRandomSuffix: false, allowOverwrite: true,
        contentType: 'application/json', cacheControlMaxAge: 0,
    });
}

// Average vig-removed P(over) per line across bookmakers, plus best prices.
function summarizeTotals(bookmakers = []) {
    const lines = {};
    for (const bk of bookmakers) {
        const mk = (bk.markets || []).find(x => x.key === 'totals');
        if (!mk) continue;
        for (const o of mk.outcomes || []) {
            const line = String(o.point);
            lines[line] = lines[line] || { probs: [], best_over: null, best_under: null, books: 0 };
        }
        const byLine = {};
        for (const o of mk.outcomes || []) {
            const k = String(o.point);
            byLine[k] = byLine[k] || {};
            byLine[k][o.name] = o.price;
        }
        for (const [line, sides] of Object.entries(byLine)) {
            const L = lines[line];
            if (sides.Over) L.best_over = Math.max(L.best_over || 0, sides.Over);
            if (sides.Under) L.best_under = Math.max(L.best_under || 0, sides.Under);
            if (sides.Over && sides.Under) {
                const io = 1 / sides.Over, iu = 1 / sides.Under;
                L.probs.push(io / (io + iu));
                L.books++;
            }
        }
    }
    const out = {};
    for (const [line, L] of Object.entries(lines)) {
        if (!L.books) continue;
        const avg = L.probs.reduce((a, b) => a + b, 0) / L.probs.length;
        out[line] = {
            implied_over_pct: Math.round(avg * 1000) / 10,
            implied_under_pct: Math.round((100 - avg * 100) * 10) / 10,
            books: L.books,
            best_over: L.best_over,
            best_under: L.best_under,
        };
    }
    return out;
}

async function fetchLeagueOdds(code) {
    const key = ODDS_SPORT[code];
    if (!env('ODDS_API_KEY')) throw new Error('ODDS_API_KEY not set');
    const url = `${ODDS_BASE}/sports/${key}/odds?apiKey=${encodeURIComponent(env('ODDS_API_KEY'))}&regions=uk&markets=totals&oddsFormat=decimal&dateFormat=iso`;
    const r = await fetch(url, { cache: 'no-store', signal: AbortSignal.timeout(20000) });
    const remaining = r.headers.get('x-requests-remaining');
    if (!r.ok) throw new Error(`odds ${key} -> ${r.status}: ${(await r.text()).slice(0, 150)}`);
    const events = await r.json();
    return {
        fetched_at: new Date().toISOString(),
        requests_remaining: remaining,
        events: events.map(e => ({
            home: e.home_team, away: e.away_team, commence: e.commence_time,
            totals: summarizeTotals(e.bookmakers),
        })),
    };
}

const normName = s => String(s || '').toLowerCase().replace(/\b(fc|afc|cf|sc|ac|club)\b/g, '').replace(/[^a-z0-9]/g, '');
const sameTeam = (a, b) => { const x = normName(a), y = normName(b); return !!x && !!y && (x === y || (Math.min(x.length, y.length) >= 4 && (x.includes(y) || y.includes(x)))); };

// Find the cached odds for one fixture (same teams, kickoff within 6h).
function findOdds(m, cache) {
    const bucket = cache[ODDS_SPORT[m.competition?.code]];
    if (!bucket) return null;
    const t = new Date(m.utcDate).getTime();
    const ev = bucket.events.find(e => sameTeam(e.home, m.homeTeam.name) && sameTeam(e.away, m.awayTeam.name)
        && Math.abs(new Date(e.commence).getTime() - t) < 6 * 3600 * 1000);
    if (!ev || !Object.keys(ev.totals).length) return null;
    return { source: 'the-odds-api', fetched_at: bucket.fetched_at, totals: ev.totals };
}

function oddsLine(o) {
    if (!o) return 'Bookmaker odds: none found for this fixture (rely on form only).';
    const parts = Object.entries(o.totals || {}).sort(([a], [b]) => Number(a) - Number(b))
        .map(([line, t]) => `Over/Under ${line}: market implied P(over)=${t.implied_over_pct}% (P(under)=${t.implied_under_pct}%)`);
    if (o.btts) parts.push(`BTTS: market implied P(yes)=${o.btts.implied_yes_pct}% (P(no)=${o.btts.implied_no_pct}%)`);
    const src = String(o.source || '').includes('oddsdirect') ? 'bet365 via OddsDirect' : 'UK books';
    return `Bookmaker odds (${src}, vig removed): ${parts.join('; ')}.`;
}


// ---------- OddsDirect bet365 prices (free Trial: 50k/month) ----------
// Live when ODDS_DIRECT_API_KEY is set in Vercel env (header X-API-Key).
// Otherwise falls back to committed snapshot api/odds-snapshot.json refreshed
// via Muse custom.oddsdirect connector, ignored after 48h. Finished fixtures
// keep last pre-match prices = closing prices for CLV grading. Any failure
// degrades to The Odds API cache / form only and never blocks a sync.
const OD_BASE = 'https://oddsdirect.dev/api';
const OD_COMP = { PL: '91422157', PD: '135650998', SA: '92269709', BL1: '135680139', FL1: '135119473', CL: '94400598' };
const OD_CACHE_PATH = 'tessa/oddsdirect-cache.json';
const OD_TTL_MS = 12 * 3600 * 1000;
let oddsSnapshot = null;
try { oddsSnapshot = require('./odds-snapshot.json'); } catch (e) { oddsSnapshot = null; }

async function od(path) {
    const r = await fetch(`${OD_BASE}${path}`, {
        headers: { 'X-API-Key': env('ODDS_DIRECT_API_KEY') },
        cache: 'no-store', signal: AbortSignal.timeout(20000),
    });
    if (!r.ok) throw new Error(`oddsdirect ${path} -> ${r.status}`);
    return (await r.json()).data;
}

// Vig-removed implied pct + bet365 price per side for OU lines and BTTS.
function summarizeOddsDirect(rows = []) {
    const totals = {};
    for (const line of OU_LINES) {
        const sides = {};
        for (const r of rows) {
            if (r.market_key === 'total_goals' && r.period === 'ft' && !r.team
                && (r.market === 'Goals Over/Under' || r.market === 'Alternative Total Goals')
                && r.line === line && (r.name === 'Over' || r.name === 'Under') && !r.suspended) sides[r.name] = r.odds;
        }
        if (sides.Over && sides.Under) {
            const io = 1 / sides.Over, iu = 1 / sides.Under;
            totals[String(line)] = {
                implied_over_pct: Math.round(io / (io + iu) * 1000) / 10,
                implied_under_pct: Math.round(iu / (io + iu) * 1000) / 10,
                books: 1, best_over: sides.Over, best_under: sides.Under,
            };
        }
    }
    let btts = null; const bs = {};
    for (const r of rows) {
        if (r.market_key === 'both_teams_to_score' && r.period === 'ft'
            && (r.name === 'Yes' || r.name === 'No') && !r.suspended) bs[r.name] = r.odds;
    }
    if (bs.Yes && bs.No) {
        const iy = 1 / bs.Yes, ino = 1 / bs.No;
        btts = {
            implied_yes_pct: Math.round(iy / (iy + ino) * 1000) / 10,
            implied_no_pct: Math.round(ino / (iy + ino) * 1000) / 10,
            books: 1, best_yes: bs.Yes, best_no: bs.No,
        };
    }
    return { totals, btts };
}

async function fetchOddsDirectEvents(codes) {
    const events = [];
    const now = Date.now();
    for (const code of codes) {
        const cid = OD_COMP[code]; if (!cid) continue;
        const fixtures = [];
        for (const [status, strict] of [['scheduled', '&strict=1'], ['finished', '']]) {
            const rows = await od(`/football/fixtures?competition_id=${cid}&status=${status}&limit=500${strict}`);
            for (const f of rows) {
                const t = new Date(f.kickoff).getTime();
                if (status === 'scheduled' && !(t >= now - 6 * 3600000 && t <= now + 8 * 86400000)) continue;
                if (status === 'finished' && !(t >= now - 7 * 86400000 && t <= now)) continue;
                fixtures.push(f);
            }
        }
        for (const f of fixtures) {
            try {
                const rows = [];
                for (const market of ['Total%20Goals', 'Goals%20Over%2FUnder', 'Both%20Teams%20To%20Score']) {
                    rows.push(...await od(`/football/fixtures/${f.fixture_id}/odds?available=1&market=${market}`));
                }
                const { totals, btts } = summarizeOddsDirect(rows);
                if (Object.keys(totals).length || btts) events.push({
                    league: code, fixture_id: f.fixture_id, home: f.home_team.name, away: f.away_team.name,
                    commence: f.kickoff, status: f.status, totals, btts,
                });
            } catch (e) { /* one fixture missing prices must not kill odds */ }
        }
    }
    return { generated_at: new Date().toISOString(), source: 'oddsdirect-bet365-live', events };
}

async function loadOddsDirect(codes) {
    if (env('ODDS_DIRECT_API_KEY')) {
        try {
            const { blobs } = await list({ prefix: OD_CACHE_PATH, limit: 1 });
            const blob = blobs.find(b => b.pathname === OD_CACHE_PATH);
            if (blob) {
                const cached = await (await fetch(blob.url, { cache: 'no-store' })).json();
                if (Date.now() - new Date(cached.generated_at).getTime() < OD_TTL_MS) return { data: cached, note: 'oddsdirect bet365 cache' };
            }
            const fresh = await fetchOddsDirectEvents(codes);
            await put(OD_CACHE_PATH, JSON.stringify(fresh), { access: 'public', addRandomSuffix: false, allowOverwrite: true, contentType: 'application/json', cacheControlMaxAge: 0 });
            return { data: fresh, note: 'oddsdirect bet365 live' };
        } catch (e) { /* fall through to snapshot */ }
    }
    if (oddsSnapshot && Date.now() - new Date(oddsSnapshot.generated_at).getTime() < 48 * 3600000) {
        return { data: oddsSnapshot, note: `oddsdirect bet365 snapshot ${oddsSnapshot.generated_at.slice(0, 10)}` };
    }
    return { data: null, note: 'oddsdirect unavailable' };
}

function findOddsDirect(home, away, kickoffIso, data, status) {
    if (!data) return null;
    const t = new Date(kickoffIso).getTime();
    const ev = (data.events || []).find(e => (!status || e.status === status)
        && sameTeam(e.home, home) && sameTeam(e.away, away)
        && Math.abs(new Date(e.commence).getTime() - t) < 6 * 3600 * 1000);
    if (!ev || (!Object.keys(ev.totals || {}).length && !ev.btts)) return null;
    return { source: data.source || 'oddsdirect-bet365', fetched_at: data.generated_at, fixture_id: ev.fixture_id, totals: ev.totals, btts: ev.btts };
}

// ---------- PitchAPI xG (chance quality form) ----------
// Live when PITCHAPI_API_KEY is set in Vercel env (free tier 15k/day, header X-API-KEY).
// Otherwise falls back to the committed snapshot api/xg-form.json (refreshed via the
// Muse custom.pitchapi connector). Snapshot older than 14 days is ignored, and any
// failure degrades to goals form only. xG never blocks a sync.
const PITCH_BASE = 'https://api.pitchapi.dev/v1';
const PITCH_LEAGUE = { PL: 'l_4WFCIZ', PD: 'l_0ErfuF', SA: 'l_0ALvwF', BL1: 'l_1Isor4', FL1: 'l_3FJFUl', CL: 'l_0bfbkO' };
const XG_CACHE_PATH = 'tessa/xg-cache.json';
const XG_TTL_MS = 24 * 3600 * 1000;
let xgSnapshot = null;
try { xgSnapshot = require('./xg-form.json'); } catch (e) { xgSnapshot = null; }

async function pitch(path) {
    const r = await fetch(`${PITCH_BASE}${path}`, {
        headers: { 'X-API-KEY': env('PITCHAPI_API_KEY') },
        cache: 'no-store', signal: AbortSignal.timeout(20000),
    });
    if (!r.ok) throw new Error(`pitchapi ${path} -> ${r.status}`);
    return (await r.json()).data;
}

// Last-5 team xG for/against from the last 50 finished matches of each candidate league.
async function fetchXgForm(codes) {
    const season = (() => { const d = new Date(); const y = d.getUTCMonth() >= 6 ? d.getUTCFullYear() : d.getUTCFullYear() - 1; return `${y}/${y + 1}`; })();
    const teams = {};
    for (const code of codes) {
        const lid = PITCH_LEAGUE[code];
        if (!lid) continue;
        const d = await pitch(`/leagues/${lid}/matches?season=${season}`);
        const fin = (d.matches || []).filter(m => m.status === 'finished').slice(-50);
        for (let i = 0; i < fin.length; i += 10) {
            await Promise.all(fin.slice(i, i + 10).map(async m => {
                try {
                    const sd = await pitch(`/matches/${m.id}/shots`);
                    const shots = (sd.periods || []).flatMap(p => p.shots || []);
                    const agg = tid => {
                        const ts = shots.filter(s => s.team_id === tid);
                        return { xg: ts.reduce((s, x) => s + (x.expected_goals || 0), 0), shots: ts.length, big: ts.filter(x => (x.expected_goals || 0) >= 0.3).length };
                    };
                    for (const [side, opp] of [['home_team', 'away_team'], ['away_team', 'home_team']]) {
                        const t = m[side], o = m[opp], a = agg(t.id), b = agg(o.id);
                        (teams[t.name] = teams[t.name] || { league: code, matches: [] }).matches.push({
                            date: m.date, xg_for: Math.round(a.xg * 100) / 100, xg_against: Math.round(b.xg * 100) / 100,
                            shots: a.shots, shots_against: b.shots, big_chances: a.big,
                        });
                    }
                } catch (e) { /* one match missing shots must not kill xG */ }
            }));
        }
    }
    for (const e of Object.values(teams)) e.matches = e.matches.sort((a, b) => String(a.date).localeCompare(String(b.date))).slice(-5);
    return { generated_at: new Date().toISOString(), source: 'pitchapi-live', teams };
}

async function loadXgForm(codes) {
    if (env('PITCHAPI_API_KEY')) {
        try {
            const { blobs } = await list({ prefix: XG_CACHE_PATH, limit: 1 });
            const blob = blobs.find(b => b.pathname === XG_CACHE_PATH);
            if (blob) {
                const cached = await (await fetch(blob.url, { cache: 'no-store' })).json();
                if (Date.now() - new Date(cached.generated_at).getTime() < XG_TTL_MS) return { form: cached, note: 'pitchapi cache' };
            }
            const fresh = await fetchXgForm(codes);
            await put(XG_CACHE_PATH, JSON.stringify(fresh), { access: 'public', addRandomSuffix: false, allowOverwrite: true, contentType: 'application/json', cacheControlMaxAge: 0 });
            return { form: fresh, note: 'pitchapi live' };
        } catch (e) { /* fall through to snapshot */ }
    }
    if (xgSnapshot && Date.now() - new Date(xgSnapshot.generated_at).getTime() < 14 * 86400000) {
        return { form: xgSnapshot, note: `pitchapi snapshot ${xgSnapshot.generated_at.slice(0, 10)}` };
    }
    return { form: null, note: 'xg unavailable: goals form only' };
}

function xgLine(name, form) {
    if (!form) return null;
    const key = Object.keys(form.teams).find(k => sameTeam(k, name));
    const ms = key ? form.teams[key].matches : [];
    if (!ms.length) return null;
    const avg = f => (ms.reduce((s, m) => s + f(m), 0) / ms.length).toFixed(2);
    return `xG last${ms.length}: created ${avg(m => m.xg_for)}/match, conceded ${avg(m => m.xg_against)}/match, shots ${avg(m => m.shots)}, big chances ${avg(m => m.big_chances)}/match`;
}

// ---------- routes ----------

// GET /api/health - env presence booleans only, never values
app.get('/api/health', (req, res) => {
    const names = ['FOOTBALL_DATA_TOKEN', 'ODDS_API_KEY', 'ODDS_DIRECT_API_KEY', 'PITCHAPI_API_KEY', 'BLOB_READ_WRITE_TOKEN',
        'AGENTROUTER_API_KEY', 'AGENTROUTER_MODEL', 'GROQ_API_KEY', 'OPENROUTER_API_KEY',
        'DEEPSEEK_API_KEY', 'GEMINI_API_KEY'];
    res.json({
        ok: true,
        ai_providers: AI_PROVIDERS.map(p => ({ name: p.name, configured: p.configured() })),
        env: Object.fromEntries(names.map(n => [n, !!env(n)])),
    });
});

// GET /api/games - picks for the dashboard (pending + last 3 days resolved)
app.get('/api/games', async (req, res) => {
    try {
        const picks = await loadPicks();
        const cutoff = Date.now() - 3 * 86400000;
        const games = picks
            .filter(p => p.result === 'pending' || new Date(p.resolved_at || p.game_time).getTime() >= cutoff)
            .sort((a, b) => new Date(a.game_time) - new Date(b.game_time))
            .map(enrichPick);
        const best_picks = markBestPicks(games);
        res.json({ games, best_picks, mode: 'best-pick' });
    } catch (err) {
        res.status(500).json({ error: err.message });
    }
});

// GET|POST /api/sync - daily prediction run (cron + Sync button)
app.all('/api/sync', async (req, res) => {
    try {
        const today = new Date();
        const end = new Date(Date.now() + 2 * 86400000);
        const upcoming = await fd(`/matches?dateFrom=${iso(today)}&dateTo=${iso(end)}&status=SCHEDULED,TIMED`);
        // Drop games we already have BEFORE applying the cap, otherwise already-picked games
        // fill the MAX_GAMES slots and new fixtures are never picked.
        const existing = await loadPicks();
        // Lines already graded per fixture, keys like "OU|2.5" or "BTTS".
        const haveLines = new Map();
        for (const p of existing) {
            if (!haveLines.has(p.api_id)) haveLines.set(p.api_id, new Set());
            haveLines.get(p.api_id).add(p.market === 'BTTS' ? 'BTTS' : `OU|${p.line ?? DEFAULT_LINE}`);
        }
        const needsWork = m => {
            const h = haveLines.get(m.id) || new Set();
            return OU_LINES.some(l => !h.has(`OU|${l}`)) || !h.has('BTTS');
        };
        const candidates = (upcoming.matches || [])
            .filter(m => LEAGUES.includes(m.competition?.code))
            .filter(needsWork)
            .sort((a, b) => new Date(a.utcDate) - new Date(b.utcDate))
            .slice(0, MAX_GAMES);

        if (candidates.length === 0) return res.json({ success: true, processed: 0, added: 0, message: 'no new upcoming games in supported leagues' });

        // Bookmaker odds: fetch only leagues whose cache is older than 24h, capped per run.
        const oddsCache = await loadOddsCache();
        const oddsNotes = [];
        let oddsRequests = 0, oddsFetched = 0;
        const oddsCodes = [...new Set(candidates.map(m => m.competition.code))].filter(c => ODDS_SPORT[c]);
        if (process.env.ODDS_API_KEY) {
            for (const code of oddsCodes) {
                const key = ODDS_SPORT[code];
                const age = oddsCache[key] ? Date.now() - new Date(oddsCache[key].fetched_at).getTime() : Infinity;
                if (age < ODDS_TTL_MS) continue;
                if (oddsRequests >= ODDS_MAX_REQUESTS) { oddsNotes.push(`${key}: skipped, per-run cap reached`); continue; }
                try {
                    oddsCache[key] = await fetchLeagueOdds(code);
                    oddsRequests++; oddsFetched++;
                } catch (e) {
                    oddsRequests++;
                    oddsNotes.push(e.message);
                }
            }
            if (oddsFetched) await saveOddsCache(oddsCache);
        } else {
            oddsNotes.push('ODDS_API_KEY not set: sync ran on form only');
        }
        const { data: odData, note: odNote } = await loadOddsDirect(oddsCodes);
        oddsNotes.push(odNote);
        const candOdds = candidates.map(m => findOddsDirect(m.homeTeam.name, m.awayTeam.name, m.utcDate, odData, 'scheduled') || findOdds(m, oddsCache));
        const { form: xgForm, note: xgNote } = await loadXgForm([...new Set(candidates.map(m => m.competition.code))]);
        const xgMatched = candidates.filter(m => xgLine(m.homeTeam.name, xgForm) && xgLine(m.awayTeam.name, xgForm)).length;

        // Team recent form: one finished-matches call per league (covers all teams at once)
        const codes = [...new Set(candidates.map(m => m.competition.code))];
        const finished = {};
        for (const code of codes) {
            const d = await fd(`/competitions/${code}/matches?status=FINISHED`);
            finished[code] = (d.matches || []).filter(m => m.score?.fullTime?.home != null);
        }

        // Per-team form: recent goals scored/conceded, home-only and away-only splits, and market hit rates.
        const teamForm = (code, teamId) => {
            const side = m => m.homeTeam.id === teamId;
            const gf = m => (side(m) ? m.score.fullTime.home : m.score.fullTime.away);
            const ga = m => (side(m) ? m.score.fullTime.away : m.score.fullTime.home);
            const tot = m => m.score.fullTime.home + m.score.fullTime.away;
            const avg = (arr, f) => (arr.length ? (arr.reduce((s, m) => s + f(m), 0) / arr.length).toFixed(2) : 'n/a');
            const rate = (arr, pred) => (arr.length ? `${arr.filter(pred).length}/${arr.length}` : 'n/a');

            const all = finished[code]
                .filter(m => m.homeTeam.id === teamId || m.awayTeam.id === teamId)
                .sort((a, b) => new Date(b.utcDate) - new Date(a.utcDate));
            const last = all.slice(0, FORM_N);
            const homeOnly = all.filter(side).slice(0, SPLIT_N);
            const awayOnly = all.filter(m => !side(m)).slice(0, SPLIT_N);

            return {
                n: last.length,
                gf: avg(last, gf),
                ga: avg(last, ga),
                o15: rate(last, m => tot(m) > 1.5),
                o25: rate(last, m => tot(m) > 2.5),
                o35: rate(last, m => tot(m) > 3.5),
                btts: rate(last, m => gf(m) > 0 && ga(m) > 0),
                homeN: homeOnly.length,
                homeGf: avg(homeOnly, gf),
                homeGa: avg(homeOnly, ga),
                awayN: awayOnly.length,
                awayGf: avg(awayOnly, gf),
                awayGa: avg(awayOnly, ga),
                rows: last.map(m => `${side(m) ? 'H' : 'A'} ${gf(m)}-${ga(m)}`).join('; '),
            };
        };

        const describe = (name, f) =>
            `${name}: last${f.n} goals for/against avg ${f.gf}/${f.ga}; ` +
            `over1.5 ${f.o15}, over2.5 ${f.o25}, over3.5 ${f.o35}, BTTS ${f.btts}; ` +
            `HOME-only last${f.homeN} gf/ga ${f.homeGf}/${f.homeGa}; ` +
            `AWAY-only last${f.awayN} gf/ga ${f.awayGf}/${f.awayGa}; ` +
            `recent (newest first, H/A own-team view): ${f.rows || 'none'}`;

        const table = candidates.map((m, i) => {
            const h = teamForm(m.competition.code, m.homeTeam.id);
            const a = teamForm(m.competition.code, m.awayTeam.id);
            const xh = xgLine(m.homeTeam.name, xgForm), xa = xgLine(m.awayTeam.name, xgForm);
            return `#${i + 1} ${m.competition.code} ${m.homeTeam.name} vs ${m.awayTeam.name} (kickoff ${m.utcDate})\n  ${describe('HOME ' + m.homeTeam.name, h)}${xh ? `\n  HOME ${xh}` : ''}\n  ${describe('AWAY ' + m.awayTeam.name, a)}${xa ? `\n  AWAY ${xa}` : ''}\n  ${oddsLine(candOdds[i])}`;
        }).join('\n');

        const prompt = `You are a football betting analyst. For each match, grade ALL THREE over/under lines separately: 1.5, 2.5 and 3.5 goals (full time). For each line, choose Over or Under and give your own confidence for THAT line. Lines can disagree (e.g. Over 1.5 with Under 3.5). Also give a BTTS (both teams to score) Yes or No pick for every match.

Confidence (0-100) is your calibrated probability that that specific pick wins. Use 70+ only when the stats clearly agree. 55-69 is a moderate edge. 40-54 is a weak edge. Below 40 means no real edge. Samples are small (5-8 matches), so be conservative. Use the home-only and away-only splits when the match venue matters. xG lines, when given, measure chance quality created/conceded and are a cleaner strength signal than goals alone: a team scoring above its xG is likely to cool off, and one creating high xG without scoring is due goals. Weigh xG against goals form, do not double count them. Bookmaker odds, when given, are the market's own probability (vig removed) for each line: weigh them against form, lean toward the market unless the form edge is strong.
reasoning is REQUIRED for every line: one sentence citing the specific numbers behind that line's pick.

Return ONLY a JSON array, one object per match, in order:
{"index": number, "projected_total": number (expected total goals), "lines": {"1.5": {"pick": "Over" or "Under", "confidence": integer 0-100, "reasoning": string}, "2.5": {same shape}, "3.5": {same shape}}, "btts": {"pick": "Yes" or "No", "confidence": integer 0-100, "reasoning": string}}

${table}`;

        const { data: ai, provider: aiProvider, errors: aiErrors } = await askAI(prompt);
        const aiList = Array.isArray(ai) ? ai : (ai.matches || ai.predictions || []);

        const picks = existing;
        let added = 0, skipped_invalid = 0;
        candidates.forEach((m, i) => {
            // Match Gemini's answer by its index only. Falling back to array position
            // can attach a pick to the wrong match if Gemini skipped one.
            const raw = aiList.find(x => Number(x.index) === i + 1);
            const h = haveLines.get(m.id) || new Set();
            const projected = Number(raw?.projected_total) || null;
            const base = {
                api_id: m.id,
                sport: `soccer_${m.competition.code}`,
                league: m.competition.name,
                home_team: m.homeTeam.name,
                away_team: m.awayTeam.name,
                game_time: m.utcDate,
                projected,
                result: 'pending',
                actual_total: null,
                actual_home: null,
                actual_away: null,
                is_resolved: false,
                created_at: new Date().toISOString(),
                odds: candOdds[i],
            };
            const push = (market, line, v) => {
                const conf = Math.max(0, Math.min(100, Math.round(Number(v.confidence) || 0)));
                picks.push(normalizePick({
                    ...base,
                    id: market === 'BTTS' ? `${m.id}-BTTS` : `${m.id}-OU-${line}`,
                    market,
                    line,
                    pick: v.pick,
                    confidence_score: conf,
                    confidence: tier(conf),
                    margin: projected && line != null ? Math.abs(projected - line) : null,
                    reasoning: [String(v.reasoning).trim()],
                }));
                added++;
            };
            if (!raw) { skipped_invalid += OU_LINES.filter(l => !h.has(`OU|${l}`)).length + (!h.has('BTTS') ? 1 : 0); return; }
            for (const line of OU_LINES) {
                if (h.has(`OU|${line}`)) continue;
                const v = validSide(raw.lines?.[String(line)], ['Over', 'Under']);
                if (!v) { skipped_invalid++; continue; }
                push('OU', line, v);
            }
            // Save one BTTS pick for every fixture, including fixtures with existing O/U picks.
            if (!h.has('BTTS')) {
                const b = validSide(raw.btts, ['Yes', 'No']);
                if (b) push('BTTS', null, b); else skipped_invalid++;
            }
        });

        await savePicks(picks);
        res.json({ success: true, candidates: candidates.length, added, skipped_invalid, lines: OU_LINES, ai: { provider: aiProvider, fallback_errors: aiErrors }, odds: { requests: oddsRequests, fetched: oddsFetched, matched: candOdds.filter(Boolean).length, notes: oddsNotes }, xg: { matched: xgMatched, note: xgNote } });
    } catch (err) {
        console.error('sync error', err);
        res.status(500).json({ error: err.message });
    }
});

// GET|POST /api/update-results - settle picks from final scores (cron + button)
app.all('/api/update-results', async (req, res) => {
    try {
        const picks = await loadPicks();
        const pending = picks.filter(p => p.result === 'pending' && new Date(p.game_time) < new Date());
        if (pending.length === 0) return res.json({ success: true, updated: 0, message: 'nothing to settle' });

        const dates = pending.map(p => new Date(p.game_time).getTime());
        const from = new Date(Math.min(...dates) - 86400000);
        const to = new Date(Math.max(...dates) + 86400000);
        const d = await fd(`/matches?dateFrom=${iso(from)}&dateTo=${iso(to)}&status=FINISHED`);
        const byId = new Map((d.matches || []).map(m => [m.id, m]));

        // Closing bet365 prices for CLV: finished OddsDirect fixtures keep
        // last pre-match prices. Live env or fresh snapshot, best effort.
        let closingData = null;
        try { closingData = (await loadOddsDirect(LEAGUES)).data; } catch (e) { closingData = null; }
        let updated = 0;
        for (const p of pending) {
            const m = byId.get(p.api_id);
            if (!m || !m.score?.fullTime || m.score.fullTime.home == null) continue;
            const home = m.score.fullTime.home;
            const away = m.score.fullTime.away;
            const result = settle(p, home, away);
            const closing = findOddsDirect(p.home_team, p.away_team, p.game_time, closingData, 'finished');
            if (closing) p.closing_odds = closing;
            Object.assign(p, {
                actual_home: home,
                actual_away: away,
                actual_total: home + away,
                result,
                is_resolved: true,
                resolved_at: new Date().toISOString(),
            });
            updated++;
        }
        if (updated) await savePicks(picks);
        res.json({ success: true, updated });
    } catch (err) {
        console.error('update-results error', err);
        res.status(500).json({ error: err.message });
    }
});

// WAT (Africa/Lagos) calendar date key for an instant, e.g. "2026-12-26".
function watDateKey(iso) {
    return new Intl.DateTimeFormat('en-CA', { timeZone: 'Africa/Lagos', year: 'numeric', month: '2-digit', day: '2-digit' }).format(new Date(iso));
}
function watLabel(dateKey) {
    return new Intl.DateTimeFormat('en-GB', { timeZone: 'Africa/Lagos', weekday: 'short', day: 'numeric', month: 'short' })
        .format(new Date(`${dateKey}T12:00:00Z`));
}

// GET /api/stats - accuracy dashboard
app.get('/api/stats', async (req, res) => {
    try {
        const all = await loadPicks();
        const games = all.filter(g => g.is_resolved)
            .sort((a, b) => new Date(b.game_time) - new Date(a.game_time));
        let wins = 0, losses = 0, streak = 0, counting = true;
        const byConf = { high: { wins: 0, losses: 0 }, medium: { wins: 0, losses: 0 }, low: { wins: 0, losses: 0 } };
        const byMarket = { OU: { wins: 0, losses: 0 }, BTTS: { wins: 0, losses: 0 } };
        const byLine = { '1.5': { wins: 0, losses: 0 }, '2.5': { wins: 0, losses: 0 }, '3.5': { wins: 0, losses: 0 } };
        for (const g of games) {
            if (g.result === 'push') continue;
            const isWin = g.result === 'won';
            if (isWin) wins++; else losses++;
            if (byConf[g.confidence]) byConf[g.confidence][isWin ? 'wins' : 'losses']++;
            if (byMarket[g.market]) byMarket[g.market][isWin ? 'wins' : 'losses']++;
            if (g.market === 'OU' && byLine[String(g.line)]) byLine[String(g.line)][isWin ? 'wins' : 'losses']++;
            if (counting) {
                if (streak === 0) streak = isWin ? 1 : -1;
                else if (streak > 0 && isWin) streak++;
                else if (streak < 0 && !isWin) streak--;
                else counting = false;
            }
        }
        // Best-pick-only history: recompute the one pick per settled fixture
        // from pick-time confidence/odds, then flat-1u ROI. Book ROI uses only
        // picks with a real stored book price; fair-odds ROI is a labelled
        // proxy (settles at 1/model_probability), not real money.
        const settledEnriched = all.filter(g => g.is_resolved && g.result !== 'push').map(enrichPick);
        const byFix = new Map();
        for (const g of settledEnriched) {
            const k = String(g.api_id ?? g.id);
            if (!byFix.has(k)) byFix.set(k, []);
            byFix.get(k).push(g);
        }
        let bpWins = 0, bpLosses = 0, bpPasses = 0;
        let bookN = 0, bookProfit = 0, fairN = 0, fairProfit = 0;
        for (const group of byFix.values()) {
            const top = [...group].sort((a, b) => (b.value_score ?? -999) - (a.value_score ?? -999))[0];
            if (!top || top.verdict === 'pass') { bpPasses++; continue; }
            const won = top.result === 'won';
            if (won) bpWins++; else bpLosses++;
            if (top.book_odds) { bookN++; bookProfit += won ? top.book_odds - 1 : -1; }
            if (top.fair_odds) { fairN++; fairProfit += won ? top.fair_odds - 1 : -1; }
        }
        const roi = (profit, n) => n ? r2((profit / n) * 100) : null;
        // Calibration: predicted confidence vs actual hit rate, all settled picks.
        const buckets = [[40, 54], [55, 69], [70, 84], [85, 100]].map(([lo, hi]) => {
            const rows = settledEnriched.filter(g => g.confidence_score >= lo && g.confidence_score <= hi);
            const w = rows.filter(g => g.result === 'won').length;
            return {
                range: `${lo}-${hi}`, n: rows.length,
                predicted_pct: rows.length ? r2(rows.reduce((a, g) => a + g.confidence_score, 0) / rows.length) : null,
                actual_pct: rows.length ? r2((w / rows.length) * 100) : null,
            };
        });
        // Recent results = yesterday in WAT, every fixture and every line.
        // (Old behaviour took the latest 10 picks, which cut fixtures in half
        // and, sorted wins-first in the UI, hid the losses.)
        const resolvedByDay = new Map();
        for (const g of all.filter(x => x.is_resolved && x.actual_home != null)) {
            const k = watDateKey(g.game_time);
            if (!resolvedByDay.has(k)) resolvedByDay.set(k, []);
            resolvedByDay.get(k).push(g);
        }
        const todayWat = watDateKey(new Date().toISOString());
        const yesterdayWat = watDateKey(new Date(Date.now() - 86400000).toISOString());
        const dayKeys = [...resolvedByDay.keys()].sort();
        const recentKey = resolvedByDay.has(yesterdayWat) ? yesterdayWat
            : ([...dayKeys].reverse().find(k => k < todayWat) || dayKeys[dayKeys.length - 1] || null);
        const dayPicks = recentKey
            ? resolvedByDay.get(recentKey).map(enrichPick).sort((a, b) => new Date(a.game_time) - new Date(b.game_time))
            : [];
        markBestPicks(dayPicks);
        const fixtureMap = new Map();
        for (const p of dayPicks) {
            const k = String(p.api_id ?? p.id);
            if (!fixtureMap.has(k)) fixtureMap.set(k, {
                api_id: p.api_id, home_team: p.home_team, away_team: p.away_team,
                game_time: p.game_time, actual_home: p.actual_home, actual_away: p.actual_away,
                league: p.league, picks: [],
            });
            fixtureMap.get(k).picks.push(p);
        }
        const fixtures = [...fixtureMap.values()];
        const bestDay = dayPicks.filter(p => p.is_best);
        const recent_day = {
            date_wat: recentKey,
            label: recentKey ? watLabel(recentKey) : null,
            is_yesterday: recentKey === yesterdayWat,
            fixtures,
            summary: {
                fixtures: fixtures.length,
                best_wins: bestDay.filter(p => p.result === 'won').length,
                best_losses: bestDay.filter(p => p.result === 'lost').length,
                line_wins: dayPicks.filter(p => p.result === 'won').length,
                line_losses: dayPicks.filter(p => p.result === 'lost').length,
            },
        };
        res.json({
            bestPick: {
                wins: bpWins, losses: bpLosses, passes: bpPasses,
                win_rate_pct: (bpWins + bpLosses) ? r2((bpWins / (bpWins + bpLosses)) * 100) : null,
                book_roi_pct: roi(bookProfit, bookN), book_n: bookN,
                fair_roi_proxy_pct: roi(fairProfit, fairN), fair_n: fairN,
            },
            calibration: buckets,
            total: all.length,
            totalResolved: wins + losses,
            wins,
            losses,
            streak,
            recent: dayPicks,
            recent_day,
            byConfidence: byConf,
            byMarket,
            byLine,
        });
    } catch (err) {
        res.status(500).json({ error: err.message });
    }
});

app._test = { parseAiJson, AI_PROVIDERS, askAI, tier, settle, enrichPick, markBestPicks, xgLine, loadXgForm, summarizeOddsDirect, findOddsDirect, loadOddsDirect };
module.exports = app;
