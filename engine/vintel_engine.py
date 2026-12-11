"""VINTEL scoring engine (independent of the front end).

Usage:  python3 vintel_engine.py <input catalog.json> <output data.json> [params.json]

Input  : the normalized catalog the ingestion step produces (one record per retailer product,
         with each source's raw observation attached).
Output : data.json the app reads: wine records with VINTEL Score, confidence, evaluation
         breakdown, price/discount/value fields, rankings and algorithmic Picks, plus a model
         report (fitted parameters, source weights, diagnostics) for the methodology and admin pages.

Everything the model does is set by params.json, which is versioned. Same input + same params
give the same output (no randomness), so every published ranking is reproducible.

Model in one paragraph
  Each wine has a hidden quality q, prior N(0,1). Each source s reports z_s = lam_s*q + e_s, where z_s
  is the wine's rating converted to a common 0-1 scale and then standardized against that source's
  own distribution (so a strict critic and a generous shopper base become comparable), lam_s is the
  source's reliability (learned from how well sources agree with each other, capped so no source is
  "the truth"), and e_s is source-specific taste plus sampling noise (noise shrinks with more reviews).
  The posterior for q is normal: precision = 1 + sum(lam^2/var), mean = sum(lam*z/var)/precision.
  VINTEL Score = 5.5 + 1.5*posterior mean (clamped 1-10). Confidence = 100*(1 - posterior variance),
  i.e. how much of the uncertainty about the wine the evidence has removed. They are separate numbers:
  thin evidence keeps a wine near the middle with LOW confidence; it never pushes it down.
"""
import json, math, sys, re, hashlib, unicodedata
from datetime import date
from statistics import NormalDist

HERE = __file__.rsplit('/', 1)[0] if '/' in __file__ else '.'
SRC, OUT = sys.argv[1], sys.argv[2]
P = json.load(open(sys.argv[3] if len(sys.argv) > 3 else HERE + '/params.json'))
M = P['model']
RAW = json.load(open(SRC))
W = RAW['wines']

def mean(xs):
    xs = list(xs); return sum(xs) / len(xs) if xs else 0.0
def corr(a, b):
    ma, mb = mean(a), mean(b)
    sab = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    d = math.sqrt(sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b))
    return sab / d if d else 0.0

# ------------------------------------------------------------------ normalization layer
def unit(x, scale):            # any rating system -> 0..1
    s = P['scales'][scale]; return (x - s['min']) / (s['max'] - s['min'])

# Source adapters: how each source's observation is read from the catalog record.
ADAPT = {
    'cc': lambda w: (w['v']['r'], w['v']['n'], None) if w.get('v') else None,
    'rs': lambda w: (w['bcr'], w['bcn'], None) if w.get('bcr') and w.get('bcn') else None,
    'pc': lambda w: (w['critic'], 1, w.get('criticBy') or 'Unnamed critic') if w.get('critic') else None,
}
CRITIC_ALIAS = {"Robert Parker's Wine Advocate": 'Wine Advocate'}
SOURCES = [s for s in P['sources'] if s['enabled']]

fit = {'sources': {}}
obs = {s['key']: {} for s in SOURCES}       # sku -> dict(z, nv, raw, n, by)
for s in SOURCES:
    rows = []
    for w in W:
        o = ADAPT[s['key']](w)
        if o and o[1] >= s['min_n']:
            rows.append((w['sku'], unit(o[0], s['scale']), o))
    if not rows: continue
    if s['kind'] == 'community':
        # var(observed mean) = var(true) + tau^2/n. tau^2 from the slope of squared deviation on 1/n
        # (method of moments); true-score spread from well-reviewed wines.
        mu = mean(u for _, u, _ in rows)
        xs = [1 / o[1] for _, _, o in rows]; ys = [(u - mu) ** 2 for _, u, _ in rows]
        mx, my = mean(xs), mean(ys)
        sxx = sum((x - mx) ** 2 for x in xs)
        floor = (0.05 ** 0.5 / 4) ** 2
        tau2 = max(floor, sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx) if sxx else floor
        big = [(u, o[1]) for _, u, o in rows if o[1] >= 30] or [(u, o[1]) for _, u, o in rows]
        mub = mean(u for u, _ in big)
        vt = max(1e-4, mean((u - mub) ** 2 for u, _ in big) - tau2 * mean(1 / n for _, n in big))
        sd = math.sqrt(vt)
        for k, u, o in rows:
            obs[s['key']][k] = dict(z=(u - mub) / sd, nv=tau2 / o[1] / vt, raw=o[0], n=o[1], by=None)
        fit['sources'][s['key']] = dict(n_wines=len(rows), mean_raw=round(mub * 4 + 1, 3) if s['scale'] == 'stars5' else round(mub, 4),
                                        true_sd_raw=round(sd * 4, 3), review_noise_raw=round(math.sqrt(tau2) * 4, 3))
    else:
        # critics: each critic centred on their own average (shrunk toward the pool when they have
        # few scores), then standardized. Corrects for critics who habitually score high or low.
        allm = mean(u for _, u, _ in rows)
        by = {}
        for _, u, o in rows: by.setdefault(CRITIC_ALIAS.get(o[2], o[2]), []).append(u)
        K = M['critic_shrink_k']
        off = {c: (sum(v) + K * allm) / (len(v) + K) - allm for c, v in by.items()}
        adj = [(k, u - off[CRITIC_ALIAS.get(o[2], o[2])], o) for k, u, o in rows]
        sd = math.sqrt(mean((u - allm) ** 2 for _, u, _ in adj)) or 1
        for k, u, o in adj:
            obs[s['key']][k] = dict(z=(u - allm) / sd, nv=0.0, raw=o[0], n=1, by=CRITIC_ALIAS.get(o[2], o[2]))
        fit['sources'][s['key']] = dict(n_wines=len(rows), mean_raw=round(allm * 50 + 50, 2), sd_raw=round(sd * 50, 2),
            critic_offsets={c: round(o * 50, 2) for c, o in sorted(off.items(), key=lambda x: -len(by[x[0]])) if len(by[c]) >= 5})

# ------------------------------------------------------------------ source reliability (loadings)
keys = [s['key'] for s in SOURCES if obs[s['key']]]
def rel(key, skus):
    return 1 / (1 + mean(obs[key][k]['nv'] for k in skus))
rho, npair = {}, {}
fit['agreement'] = {}
for i, a in enumerate(keys):
    for b in keys[i + 1:]:
        both = [k for k in obs[a] if k in obs[b]]
        if len(both) < 20: continue
        r = corr([obs[a][k]['z'] for k in both], [obs[b][k]['z'] for k in both])
        rt = max(0.05, min(0.98, r / math.sqrt(rel(a, both) * rel(b, both))))
        rho[(a, b)] = rho[(b, a)] = rt; npair[(a, b)] = npair[(b, a)] = len(both)
        fit['agreement'][f'{a}~{b}'] = dict(r=round(r, 3), noise_corrected=round(rt, 3), shared_wines=len(both))
lam = {k: 0.6 for k in keys}
if len(keys) >= 3:
    for _ in range(500):
        for a in keys:
            num = den = 0.0
            for b in keys:
                if (a, b) in rho:
                    num += npair[(a, b)] * rho[(a, b)] * lam[b]; den += npair[(a, b)] * lam[b] ** 2
            lam[a] = min(M['loading_cap'], max(M['loading_floor'], num / den)) if den else 0.6
elif len(keys) == 2 and (keys[0], keys[1]) in rho:      # two sources: split agreement evenly
    for k in keys: lam[k] = min(M['loading_cap'], math.sqrt(rho[(keys[0], keys[1])]))
fit['reliability'] = {k: round(v, 3) for k, v in lam.items()}

# ------------------------------------------------------------------ posterior with outlier control
def posterior(sku, m0=0.0, v0=1.0, skip=None, mult=None):
    Pp, S, used = 1 / v0, m0 / v0, []
    for k in keys:
        o = obs[k].get(sku)
        if not o or k == skip: continue
        L = lam[k]; var = ((1 - L * L) + o['nv']) * ((mult or {}).get(k, 1))
        Pp += L * L / var; S += L * o['z'] / var; used.append(k)
    return S / Pp, 1 / Pp, used

def evaluate(sku, m0=0.0, v0=1.0):
    """Posterior, with any source that disagrees sharply with all the others down-weighted."""
    m, v, used = posterior(sku, m0, v0)
    mult, flags = {}, []
    if len(used) >= 2:
        for k in used:
            mo, vo, uo = posterior(sku, m0, v0, skip=k)
            if not uo or vo > 0.5: continue      # only test against other evidence that is itself solid
            o = obs[k][sku]; L = lam[k]
            pred_var = (1 - L * L) + o['nv'] + L * L * vo
            zres = (o['z'] - L * mo) / math.sqrt(pred_var)
            if abs(zres) > M['outlier_z']:
                mult[k] = M['outlier_var_mult']; flags.append(k)
        if mult: m, v, used = posterior(sku, m0, v0, mult=mult)
    return m, v, used, mult, flags

to10 = lambda x: round(min(10.0, max(1.0, M['score_centre'] + M['score_per_sd'] * x)), 2)
def conf_level(c):
    for t, lab in M['confidence_levels']:
        if c >= t: return lab
    return 'Insufficient'

# ------------------------------------------------------------------ identification layer
def tc(s):
    small = {'de', 'du', 'des', 'la', 'le', 'les', 'di', 'del', 'della', 'da', 'do', 'dos', 'y', 'e', 'et', 'and', 'of', 'the', 'en', 'sur', 'von', 'van'}
    keep = {'IGT', 'DOC', 'DOCG', 'AOC', 'IGP', 'VQA', 'BC', 'USA', 'NV', 'XO', 'II', 'III', 'IV', 'VSOP', 'DO', 'GSM', 'IPA'}
    out = []
    for i, t in enumerate(s.split(' ')):
        if t.upper() in keep: out.append(t.upper()); continue
        low = t.lower()
        if i and low in small: out.append(low); continue
        out.append('-'.join(p[:1].upper() + p[1:] for p in low.split('-')))
    s = ' '.join(out)
    return re.sub(r"(\w)'(\w)", lambda m: m.group(1) + "'" + m.group(2).lower() if len(m.group(1)) > 1 else m.group(0), s).replace("D'", "d'").replace(" L'", " l'")

APPELLATIONS = {   # appellation/region prefix in the retailer's product name -> (appellation, region)
 'PESSAC LEOGNAN': ('Pessac-Léognan', 'Bordeaux'), 'MARGAUX': ('Margaux', 'Bordeaux'), 'PAUILLAC': ('Pauillac', 'Bordeaux'),
 'ST JULIEN': ('Saint-Julien', 'Bordeaux'), 'ST ESTEPHE': ('Saint-Estèphe', 'Bordeaux'), 'ST EMILION': ('Saint-Émilion', 'Bordeaux'),
 'POMEROL': ('Pomerol', 'Bordeaux'), 'HAUT MEDOC': ('Haut-Médoc', 'Bordeaux'), 'MEDOC': ('Médoc', 'Bordeaux'),
 'BORDEAUX SUPERIEUR': ('Bordeaux Supérieur', 'Bordeaux'), 'BORDEAUX': ('Bordeaux', 'Bordeaux'), 'SAUTERNES': ('Sauternes', 'Bordeaux'),
 'GRAVES': ('Graves', 'Bordeaux'), 'LALANDE DE POMEROL': ('Lalande-de-Pomerol', 'Bordeaux'), 'LISTRAC': ('Listrac-Médoc', 'Bordeaux'),
 'MOULIS': ('Moulis-en-Médoc', 'Bordeaux'), 'CASTILLON': ('Castillon Côtes de Bordeaux', 'Bordeaux'),
 'BOURGOGNE': ('Bourgogne', 'Burgundy'), 'CHABLIS': ('Chablis', 'Burgundy'), 'MACON': ('Mâcon', 'Burgundy'), 'POUILLY FUISSE': ('Pouilly-Fuissé', 'Burgundy'),
 'BEAUJOLAIS': ('Beaujolais', 'Beaujolais'), 'MORGON': ('Morgon', 'Beaujolais'), 'FLEURIE': ('Fleurie', 'Beaujolais'),
 'MEURSAULT': ('Meursault', 'Burgundy'), 'GEVREY CHAMBERTIN': ('Gevrey-Chambertin', 'Burgundy'), 'NUITS ST GEORGES': ('Nuits-Saint-Georges', 'Burgundy'),
 'CHATEAUNEUF DU PAPE': ('Châteauneuf-du-Pape', 'Rhône'), 'COTES DU RHONE': ('Côtes du Rhône', 'Rhône'), 'GIGONDAS': ('Gigondas', 'Rhône'),
 'VACQUEYRAS': ('Vacqueyras', 'Rhône'), 'CROZES HERMITAGE': ('Crozes-Hermitage', 'Rhône'), 'HERMITAGE': ('Hermitage', 'Rhône'),
 'CROZES': ('Crozes-Hermitage', 'Rhône'), 'ST JOSEPH': ('Saint-Joseph', 'Rhône'), 'COTE ROTIE': ('Côte-Rôtie', 'Rhône'), 'VENTOUX': ('Ventoux', 'Rhône'),
 'VAUCLUSE': ('Vaucluse', 'Rhône'), 'LUBERON': ('Luberon', 'Rhône'), 'COSTIERES DE NIMES': ('Costières de Nîmes', 'Rhône'),
 'BANDOL': ('Bandol', 'Provence'), 'COTES DE PROVENCE': ('Côtes de Provence', 'Provence'), 'PROVENCE': ('Provence', 'Provence'),
 'LANGUEDOC': ('Languedoc', 'Languedoc-Roussillon'), 'MINERVOIS': ('Minervois', 'Languedoc-Roussillon'), 'CORBIERES': ('Corbières', 'Languedoc-Roussillon'),
 'ROUSSILLON': ('Roussillon', 'Languedoc-Roussillon'), 'PAYS D OC': ("Pays d'Oc", 'Languedoc-Roussillon'), 'PAYS DOC': ("Pays d'Oc", 'Languedoc-Roussillon'),
 'SANCERRE': ('Sancerre', 'Loire'), 'POUILLY FUME': ('Pouilly-Fumé', 'Loire'), 'VOUVRAY': ('Vouvray', 'Loire'), 'MUSCADET': ('Muscadet', 'Loire'), 'CHINON': ('Chinon', 'Loire'),
 'ALSACE': ('Alsace', 'Alsace'), 'CHAMPAGNE': ('Champagne', 'Champagne'), 'CAHORS': ('Cahors', 'South West France'),
 'BAROLO': ('Barolo', 'Piedmont'), 'BARBARESCO': ('Barbaresco', 'Piedmont'), 'LANGHE': ('Langhe', 'Piedmont'), 'BARBERA D ALBA': ("Barbera d'Alba", 'Piedmont'),
 'BARBERA D ASTI': ("Barbera d'Asti", 'Piedmont'), 'PIEMONTE': ('Piemonte', 'Piedmont'), 'GAVI': ('Gavi', 'Piedmont'), 'ROERO': ('Roero', 'Piedmont'),
 'BRUNELLO DI MONTALCINO': ('Brunello di Montalcino', 'Tuscany'), 'ROSSO DI MONTALCINO': ('Rosso di Montalcino', 'Tuscany'),
 'VINO NOBILE DI MONTEPULCIANO': ('Vino Nobile di Montepulciano', 'Tuscany'), 'CHIANTI CLASSICO': ('Chianti Classico', 'Tuscany'), 'CHIANTI': ('Chianti', 'Tuscany'),
 'BOLGHERI': ('Bolgheri', 'Tuscany'), 'TOSCANA': ('Toscana', 'Tuscany'), 'MAREMMA': ('Maremma', 'Tuscany'), 'MORELLINO': ('Morellino di Scansano', 'Tuscany'),
 'AMARONE': ('Amarone della Valpolicella', 'Veneto'), 'VALPOLICELLA': ('Valpolicella', 'Veneto'), 'SOAVE': ('Soave', 'Veneto'), 'VENETO': ('Veneto', 'Veneto'),
 'PROSECCO': ('Prosecco', 'Veneto'), 'TREVISO': ('Treviso', 'Veneto'), 'DELLE VENEZIE': ('delle Venezie', 'Veneto'), 'RIPASSO': ('Valpolicella Ripasso', 'Veneto'),
 'ABRUZZO': ('Abruzzo', 'Abruzzo'), 'MONTEPULCIANO D ABRUZZO': ("Montepulciano d'Abruzzo", 'Abruzzo'), 'PUGLIA': ('Puglia', 'Puglia'), 'SALENTO': ('Salento', 'Puglia'),
 'PRIMITIVO DI MANDURIA': ('Primitivo di Manduria', 'Puglia'), 'SICILIA': ('Sicilia', 'Sicily'), 'ETNA': ('Etna', 'Sicily'), 'LAZIO': ('Lazio', 'Lazio'),
 'CAMPANIA': ('Campania', 'Campania'), 'TAURASI': ('Taurasi', 'Campania'), 'SARDEGNA': ('Sardegna', 'Sardinia'), 'ALTO ADIGE': ('Alto Adige', 'Trentino-Alto Adige'),
 'TRENTINO': ('Trentino', 'Trentino-Alto Adige'), 'FRIULI': ('Friuli', 'Friuli-Venezia Giulia'), 'UMBRIA': ('Umbria', 'Umbria'), 'MARCHE': ('Marche', 'Marche'),
 'RIOJA': ('Rioja', 'Rioja'), 'RIBERA DEL DUERO': ('Ribera del Duero', 'Castilla y León'), 'TORO': ('Toro', 'Castilla y León'), 'RUEDA': ('Rueda', 'Castilla y León'),
 'BIERZO': ('Bierzo', 'Castilla y León'), 'PRIORAT': ('Priorat', 'Catalonia'), 'MONTSANT': ('Montsant', 'Catalonia'), 'CAVA': ('Cava', 'Catalonia'),
 'RIAS BAIXAS': ('Rías Baixas', 'Galicia'), 'JUMILLA': ('Jumilla', 'Murcia'), 'CALATAYUD': ('Calatayud', 'Aragón'), 'CAMPO DE BORJA': ('Campo de Borja', 'Aragón'),
 'DOURO': ('Douro', 'Douro'), 'ALENTEJO': ('Alentejo', 'Alentejo'), 'DAO': ('Dão', 'Dão'), 'VINHO VERDE': ('Vinho Verde', 'Minho'), 'LISBOA': ('Lisboa', 'Lisboa'),
 'MOSEL': ('Mosel', 'Mosel'), 'RHEINHESSEN': ('Rheinhessen', 'Rheinhessen'), 'PFALZ': ('Pfalz', 'Pfalz'), 'NAHE': ('Nahe', 'Nahe'), 'RHEINGAU': ('Rheingau', 'Rheingau'),
 'MENDOZA': ('Mendoza', 'Mendoza'), 'UCO VALLEY': ('Uco Valley', 'Mendoza'), 'SALTA': ('Salta', 'Salta'), 'PATAGONIA': ('Patagonia', 'Patagonia'),
 'MAIPO': ('Maipo Valley', 'Central Valley'), 'COLCHAGUA': ('Colchagua Valley', 'Central Valley'), 'CASABLANCA': ('Casablanca Valley', 'Aconcagua'),
 'NAPA': ('Napa Valley', 'California'), 'NAPA VALLEY': ('Napa Valley', 'California'), 'SONOMA': ('Sonoma', 'California'), 'PASO ROBLES': ('Paso Robles', 'California'),
 'CALIFORNIA': ('California', 'California'), 'WASHINGTON': ('Washington', 'Washington'), 'COLUMBIA VALLEY': ('Columbia Valley', 'Washington'), 'OREGON': ('Oregon', 'Oregon'),
 'WILLAMETTE': ('Willamette Valley', 'Oregon'), 'BAROSSA': ('Barossa Valley', 'South Australia'), 'MCLAREN VALE': ('McLaren Vale', 'South Australia'),
 'COONAWARRA': ('Coonawarra', 'South Australia'), 'CLARE VALLEY': ('Clare Valley', 'South Australia'), 'MARGARET RIVER': ('Margaret River', 'Western Australia'),
 'YARRA VALLEY': ('Yarra Valley', 'Victoria'), 'MARLBOROUGH': ('Marlborough', 'Marlborough'), 'CENTRAL OTAGO': ('Central Otago', 'Central Otago'),
 'HAWKES BAY': ("Hawke's Bay", "Hawke's Bay"), 'STELLENBOSCH': ('Stellenbosch', 'Western Cape'), 'SWARTLAND': ('Swartland', 'Western Cape'),
 'OKANAGAN': ('Okanagan Valley', 'British Columbia'), 'NIAGARA': ('Niagara Peninsula', 'Ontario'),
}
APP_KEYS = sorted(APPELLATIONS, key=len, reverse=True)
GRAPE_HEADS = {'CABERNET SAUVIGNON', 'SAUVIGNON BLANC', 'CHARDONNAY', 'PINOT NOIR', 'PINOT GRIGIO', 'PINOT GRIS', 'MERLOT', 'MALBEC', 'SHIRAZ', 'SYRAH',
 'RIESLING', 'ZINFANDEL', 'CARMENERE', 'TEMPRANILLO', 'SANGIOVESE', 'GRENACHE', 'GAMAY', 'VIOGNIER', 'CHENIN BLANC', 'MOSCATO', 'ROSE', 'RED', 'WHITE',
 'CABERNET FRANC', 'GEWURZTRAMINER', 'PINOTAGE', 'PETITE SIRAH', 'TORRONTES', 'BONARDA', 'NEBBIOLO', 'BARBERA', 'PRIMITIVO', 'MONTEPULCIANO', 'NERO D AVOLA',
 'GARNACHA', 'MENCIA', 'ALBARINO', 'VERDEJO', 'GRUNER VELTLINER', 'TANNAT', 'RED BLEND', 'WHITE BLEND', 'MERITAGE', 'SPARKLING', 'PROSECCO', 'PORT', 'SAKE'}
def norm_key(s):
    s = unicodedata.normalize('NFKD', s).encode('ascii', 'ignore').decode().upper().replace("'", ' ')
    return re.sub(r'\s+', ' ', re.sub(r'[^A-Z0-9 ]', ' ', s)).strip()

def identify(w):
    name = w['name']
    vin = None
    m = re.search(r'\b(19[5-9]\d|20[0-3]\d)\b', name)
    if m: vin = int(m.group(1))
    base = re.sub(r'\s*\b(19[5-9]\d|20[0-3]\d)\b', '', name).strip()
    left, _, right = base.partition(' - ')
    lk = norm_key(left)
    app = reg = None
    for k in APP_KEYS:
        if lk == k or lk.startswith(k + ' '):
            app, reg = APPELLATIONS[k]; break
    prod, prod_src = None, None
    if w.get('v') and w['v'].get('winery') and (w['v'].get('conf') or 0) >= 0.86:
        prod, prod_src = w['v']['winery'], 'matched'
    elif right and not app and lk not in GRAPE_HEADS and not any(lk.startswith(g + ' ') for g in GRAPE_HEADS):
        prod, prod_src = tc(left), 'parsed'
    grape = w.get('grape') or ''
    if grape.upper() in ('NOT APPLICABLE', 'OTHER GRAPE VARIETY', 'OTHER BLEND', ''): grape = None
    if grape: grape = tc(grape.replace(' / ', ' / ')) if grape.isupper() else grape
    typ = (w.get('type') or 'Other Wine').replace(' Wine', '')
    typ = {'Rose': 'Rosé', 'Ice': 'Icewine'}.get(typ, typ)
    disp = tc(base.replace(' - ', ' · ')) if ' - ' in base else tc(base)
    key = f"{norm_key(base)}|{vin or 'NV'}|{w.get('vol')}"
    wid = 'VT' + hashlib.sha1(key.encode()).hexdigest()[:8].upper()
    return dict(id=wid, name=disp, prod=prod, prodSrc=prod_src, ctry=w.get('country') or None, app=app, reg=reg,
                vin=vin, grape=grape, type=typ, vol=w.get('vol'), abv=None)

TYPE_GROUP = {'Red': 'red', 'White': 'white', 'Sparkling': 'sparkling', 'Rosé': 'rose', 'Port': 'fortified', 'Sherry': 'fortified',
              'Icewine': 'sweet', 'Vermouth': 'fortified', 'Sake': 'other', 'Other': 'other'}

# ------------------------------------------------------------------ evaluate every wine
recs = []
for w in W:
    r = identify(w)
    m, v, used, mult, flags = evaluate(w['sku'])
    r['_m'], r['_v'], r['_sku'] = m, v, w['sku']
    r['src'] = w
    ev, nev = [], 0
    if used:
        precs = {}
        for k in used:
            L = lam[k]; o = obs[k][w['sku']]
            precs[k] = L * L / (((1 - L * L) + o['nv']) * mult.get(k, 1))
        tot = 1 + sum(precs.values())
        for k in used:
            o = obs[k][w['sku']]; s = next(x for x in SOURCES if x['key'] == k)
            nev += o['n']
            ev.append(dict(s=k, raw=o['raw'], scale=P['scales'][s['scale']]['label'], n=o['n'], by=o['by'],
                           pos=to10(o['z']),   # where this source alone places the wine, on the 1-10 axis
                           w=round(100 * precs[k] / tot, 1), out=k in flags))
    r['ev'] = ev; r['nev'] = nev; r['nsrc'] = len(used)
    if used:
        c = round(100 * (1 - v), 0)
        if len(used) == 1: c = min(c, M['single_source_conf_cap'])   # agreement between evaluators can't be checked
        sd = math.sqrt(v)
        r['score'] = to10(m); r['lo'] = to10(m - sd); r['hi'] = to10(m + sd)
        r['conf'] = int(c); r['cl'] = conf_level(c)
    else:
        r.update(score=None, lo=None, hi=None, conf=0, cl='Insufficient')
    r['outlier'] = bool(flags)
    recs.append(r)

# ------------------------------------------------------------------ price layer
for r in recs:
    w = r['src']
    vol = w.get('vol') or 0.75
    cur, ref = w.get('sale'), w.get('reg')
    r['price'] = cur; r['ref'] = ref if ref and cur and ref > cur else None
    r['p750'] = round(cur / vol * 0.75, 2) if cur and vol else None
    d = None; dflag = None
    if r['ref']:
        d = round((ref - cur) / ref * 100, 1)
        if d < P['discount']['min_pct']: d = None
        elif d > P['discount']['check_above_pct']: dflag = 'check'
    r['disc'] = d; r['discFlag'] = dflag; r['save'] = round(ref - cur, 2) if r['ref'] else None
    r['retailer'] = 'BC Liquor Stores'; r['stores'] = w.get('stores') or 0; r['saleEnds'] = w.get('end')
    r['currency'] = 'CAD'; r['ship'] = None
    r['hist'] = ([dict(d='before 2026-11-22', p=ref, k='regular')] if r['ref'] else []) + [dict(d='2026-11-22', p=cur, k='sale' if r['ref'] else 'current')]
    r['updated'] = '2026-11-23'

# ------------------------------------------------------------------ duplicate resolution
# The same wine (same label, vintage and bottle size) can be listed under several retailer SKUs.
# Merge them into one wine with several offers; keep the best-evidenced evaluation.
groups_ = {}
for r in recs: groups_.setdefault(r['id'], []).append(r)
merged, dups = [], []
for k, g in groups_.items():
    rep = max(g, key=lambda r: (r['conf'], r['nev']))
    offers = sorted([dict(sku=r['_sku'], retailer=r['retailer'], price=r['price'], ref=r['ref'], disc=r['disc'], p750=r['p750'],
                          stores=r['stores'], ends=r['saleEnds'], currency='CAD') for r in g], key=lambda o: o['price'] or 1e9)
    best = offers[0]
    rep['offers'] = offers
    for f in ('price', 'ref', 'disc', 'p750'): rep[f] = best[f]
    rep['discFlag'] = next((r['discFlag'] for r in g if r['_sku'] == best['sku']), None)
    rep['save'] = round(best['ref'] - best['price'], 2) if best['ref'] else None
    rep['stores'] = sum(o['stores'] for o in offers)
    rep['_sku'] = best['sku']
    rep['hist'] = ([dict(d='before 2026-11-22', p=best['ref'], k='regular')] if best['ref'] else []) + [dict(d='2026-11-22', p=best['price'], k='sale' if best['ref'] else 'current')]
    if len(g) > 1:
        dups.append(dict(id=k, skus=[r['_sku'] for r in g], names=[r['name'] for r in g], prices=[r['price'] for r in g],
                         eval_differs=len(set((r['score'], r['nev']) for r in g)) > 1))
    merged.append(rep)
n_products = len(recs)
recs = merged

# ------------------------------------------------------------------ value model
# Expected quality = a + b*ln(price per 750 ml) + category effect + country effect (shrunk).
# Fit on wines whose quality is well measured; Value = posterior quality under a price-aware prior
# minus that expectation, so a cheap wine with few reviews can't look like a steal.
fitset = [r for r in recs if r['score'] is not None and r['_v'] < M['value_fit_max_post_var'] and r['p750']]
groups = sorted(set(TYPE_GROUP.get(r['type'], 'other') for r in recs))
def X(r): return math.log(max(r['p750'], 1))
# alternating fit: slope + category intercepts, then country deviations
cat_int = {g: 0.0 for g in groups}; ctry_eff = {}; b = 0.5
for _ in range(50):
    ys = [r['_m'] - cat_int[TYPE_GROUP.get(r['type'], 'other')] - ctry_eff.get(r['ctry'], 0) for r in fitset]
    xs = [X(r) for r in fitset]; mx = mean(xs)
    b = sum((x - mx) * (y - mean(ys)) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    for g in groups:
        rs = [r for r in fitset if TYPE_GROUP.get(r['type'], 'other') == g]
        cat_int[g] = mean(r['_m'] - b * X(r) - ctry_eff.get(r['ctry'], 0) for r in rs) if len(rs) >= 8 else None
    allint = mean(v for v in cat_int.values() if v is not None)
    cat_int = {g: (v if v is not None else allint) for g, v in cat_int.items()}
    bench = {g for g in groups if sum(1 for r in fitset if TYPE_GROUP.get(r['type'], 'other') == g) >= 8}
    K = M['value_country_shrink_k']; by = {}
    for r in fitset: by.setdefault(r['ctry'], []).append(r['_m'] - b * X(r) - cat_int[TYPE_GROUP.get(r['type'], 'other')])
    ctry_eff = {c: sum(v) / (len(v) + K) for c, v in by.items()}
expect = lambda r: b * X(r) + cat_int[TYPE_GROUP.get(r['type'], 'other')] + ctry_eff.get(r['ctry'], 0)
rv = mean((r['_m'] - expect(r)) ** 2 for r in fitset)
fit['value_model'] = dict(benchmarked_categories=sorted(bench), slope_per_ln_price=round(b, 3), residual_sd=round(math.sqrt(rv), 3), n_fit=len(fitset),
                          category_intercepts={g: round(v, 3) for g, v in cat_int.items()},
                          country_effects={c: round(v, 3) for c, v in sorted(ctry_eff.items(), key=lambda x: -len(by[x[0]])) if len(by[c]) >= 10})
resid = []
for r in recs:
    if r['score'] is None or r['cl'] == 'Insufficient' or not r['p750'] or TYPE_GROUP.get(r['type'], 'other') not in bench:
        r['_vr'] = None; continue
    mu = expect(r)
    mv, vv, _, _, _ = evaluate(r['_sku'], mu, rv)
    r['_vr'] = mv - mu; r['expQ'] = to10(mu)
    resid.append(r['_vr'])
vs = math.sqrt(mean(x * x for x in resid)) or 1
fit['value_model']['value_spread'] = round(vs, 3)
for r in recs:
    r['val'] = to10(r['_vr'] / vs) if r['_vr'] is not None else None

# ------------------------------------------------------------------ rankings
def rank(field, pool, key, rev=True):
    for i, r in enumerate(sorted(pool, key=key, reverse=rev), 1): r[field] = i
ranked = [r for r in recs if r['score'] is not None and r['conf'] >= 25]
rank('rQ', ranked, lambda r: (r['score'], r['conf']))
vpool = [r for r in recs if r['val'] is not None and r['conf'] >= M['value_min_confidence']]
rank('rV', vpool, lambda r: (r['val'], r['score']))
for r in recs:
    r.setdefault('rQ', None); r.setdefault('rV', None)

# ------------------------------------------------------------------ VINTEL Picks (algorithmic)
PK = P['picks']
cand = [r for r in recs if r['score'] is not None and r['score'] >= PK['min_score'] and (r['val'] or 0) >= PK['min_value']
        and r['conf'] >= PK['min_confidence'] and r['stores'] > 0 and (not PK['standard_bottle_only'] or r['vol'] == 0.75)]
nmed = sorted(r['nev'] for r in recs if r['nev'])[len([1 for r in recs if r['nev']]) // 2] if recs else 1
def z(vals):
    m_ = mean(vals); s_ = math.sqrt(mean((x - m_) ** 2 for x in vals)) or 1; return lambda x: (x - m_) / s_
zs, zv, zd = z([r['score'] for r in cand]), z([r['val'] for r in cand]), z([r['disc'] or 0 for r in cand])
for r in cand:
    disc_ = 1.0 if r['nev'] < nmed else 0.0      # "under the radar": fewer evaluations than the median wine, yet reliable
    wt = PK['weights']
    r['_pick'] = wt['score'] * zs(r['score']) + wt['value'] * zv(r['val']) + wt['discount'] * zd(r['disc'] or 0) + wt['discovery'] * disc_
picks, perc, perg = [], {}, {}
byid_ = {r['id']: r for r in recs}
for r in sorted(cand, key=lambda r: -r['_pick']):
    if len(picks) >= PK['max']: break
    c, g = r['ctry'], r['grape'] or r['type']
    if any(byid_[i]['name'] == r['name'] for i in picks): continue     # one vintage per label
    if perc.get(c, 0) >= PK['max_per_country'] or perg.get(g, 0) >= PK['max_per_grape']: continue
    if r['p750'] > PK['premium_above'] and sum(1 for i in picks if byid_[i]['p750'] > PK['premium_above']) >= PK['max_premium']: continue
    perc[c] = perc.get(c, 0) + 1; perg[g] = perg.get(g, 0) + 1
    why = []
    if r['rQ'] and r['rQ'] <= 50: why.append(f"Top {r['rQ']} for quality")
    if r['val'] >= 8: why.append('exceptional quality for its price')
    elif r['val'] >= 7: why.append('strong quality for its price')
    if r['disc'] and r['disc'] >= 15: why.append(f"{r['disc']:.0f}% below regular price")
    if r['nev'] < nmed: why.append('well rated yet little known')
    if r['cl'] == 'High': why.append('high-confidence evaluation')
    r['pick'] = dict(n=len(picks) + 1, why=why or ['balanced quality and price'], kind='algorithm')
    picks.append(r['id'])

# ------------------------------------------------------------------ output
def clean(r):
    keep = ['id', 'name', 'prod', 'prodSrc', 'ctry', 'app', 'reg', 'vin', 'grape', 'type', 'vol', 'abv', 'score', 'lo', 'hi', 'conf', 'cl',
            'nev', 'nsrc', 'ev', 'outlier', 'val', 'expQ', 'rQ', 'rV', 'price', 'ref', 'p750', 'disc', 'discFlag', 'save', 'currency', 'ship',
            'retailer', 'stores', 'saleEnds', 'hist', 'updated', 'pick', 'offers']
    o = {k: r.get(k) for k in keep if r.get(k) is not None}
    o['sku'] = r['_sku']
    return o


meta = dict(
    generated=date.today().isoformat(), collected=max(s['collected'] for s in SOURCES),
    algorithm=dict(name=P['algorithm'], version=P['version'], released=P['released'], changelog=P['changelog']),
    params=dict(model=M, picks=PK, discount=P['discount'], freshness_days=P['freshness_days'], scales=P['scales']),
    sources=[dict(key=s['key'], label=s['label'], type=s['type'], scale=P['scales'][s['scale']]['label'], provenance=s['provenance'],
                  collected=s['collected'], min_n=s['min_n'], wines=len(obs[s['key']]), reliability=fit['reliability'].get(s['key'])) for s in SOURCES],
    retailers=[dict(name='BC Liquor Stores', region='British Columbia, Canada', currency='CAD', wines=len(recs), collected='2026-11-23',
                    feed='Public sale listing (JSON), fetched slowly at about 1 request per 8 s')],
    model=fit, picks=picks,
    diagnostics=dict(products=n_products, wines=len(recs), scored=sum(1 for r in recs if r['score'] is not None),
                     by_confidence={lab: sum(1 for r in recs if r['cl'] == lab) for _, lab in M['confidence_levels']},
                     outliers=sum(1 for r in recs if r['outlier']), duplicate_ids=dups,
                     no_producer=sum(1 for r in recs if not r['prod']), no_appellation=sum(1 for r in recs if not r['app']),
                     disc_flagged=sum(1 for r in recs if r['discFlag']), no_ratings=[r['name'] for r in recs if r['score'] is None][:60]),
)
json.dump(dict(meta=meta, wines=[clean(r) for r in recs]), open(OUT, 'w'), separators=(',', ':'), ensure_ascii=False)
d = meta['diagnostics']
print(json.dumps(dict(reliability=fit['reliability'], agreement=fit['agreement'], value=fit['value_model'],
                      conf=d['by_confidence'], outliers=d['outliers'], dups=len(dups), picks=len(picks),
                      noprod=d['no_producer'], noapp=d['no_appellation']), indent=1, ensure_ascii=False))
