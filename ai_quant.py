"""Pinehurst browser-only research dashboard. No broker order submission.
Stock paper engine and futures research rules retained from the previous release.
"""
from __future__ import annotations
import argparse, contextlib, dataclasses, hashlib, io, json, math, os, re, sqlite3, time, urllib.request
from pathlib import Path
import numpy as np
import pandas as pd
import exchange_calendars as xc
from filelock import FileLock, Timeout

@dataclasses.dataclass(frozen=True)
class Rules:
    version: str = 'PINEHURST-SWING-1.0-research'
    capital: float = 50000.
    fast: float = .34
    slow: float = .055
    rail_mult: float = 1.35
    confirm: int = 5
    min_hold: int = 26
    cooldown: int = 13
    max_positions: int = 10
    max_weight: float = .15
    sector_cap: float = .25
    correlation_cap: float = .80
    risk_per_trade: float = .005
    daily_loss: float = .02
    weekly_loss: float = .04
    drawdown: float = .10
    min_price: float = 10.
    min_dollar_volume: float = 20_000_000.
    min_score: float = 75.
    max_extension_atr: float = 3.
    stop_atr: float = 2.5
    trail_atr: float = 3.
    max_entry_gap: float = .015
    fee_bps: float = 5.
    slip_bps: float = 10.
    daily_coverage: float = .80
    shortlist: int = 50
    finalists: int = 20
    lag_seconds: int = 90
    bar_age_minutes: int = 22
    warmup: int = 260

R = Rules()
RULE_JSON = json.dumps(dataclasses.asdict(R), sort_keys=True, separators=(',', ':'))
RULE_ID = hashlib.sha256(RULE_JSON.encode()).hexdigest()[:16]
DB_PATH = Path(os.environ.get('PINEHURST_DB', str(Path.home()/'.pinehurst_autotrader'/'paper.sqlite3'))).expanduser()
CAL = xc.get_calendar('XNYS')
BAR = pd.Timedelta(minutes=15)
UTC = 'UTC'

def utc(t=None):
    if t is None: return pd.Timestamp.now(tz=UTC)
    t = pd.Timestamp(t)
    if t.tzinfo is None: raise ValueError('Timezone-aware timestamps required')
    return t.tz_convert(UTC)

def iso(t): return utc(t).isoformat()
def session(t):
    d = pd.Timestamp(utc(t).tz_convert('America/New_York').date())
    if not CAL.is_session(d): return None
    return d, CAL.session_open(d), CAL.session_close(d)

def previous_complete_day(t):
    d = pd.Timestamp(utc(t).tz_convert('America/New_York').date())
    if CAL.is_session(d):
        # Wait 30 minutes after close before daily bar can be used.
        if utc(t) >= CAL.session_close(d) + pd.Timedelta(minutes=30): return d
        return CAL.previous_session(d)
    return CAL.date_to_session(d, direction='previous')

def latest_bar(t):
    s = session(t)
    if s is None: return None
    _, o, c = s
    cut = min(utc(t)-pd.Timedelta(seconds=R.lag_seconds), c)
    n = int((cut-o)//BAR)
    if n < 1: return None
    return o + (n-1)*BAR

def next_open(t):
    t = utc(t); s = session(t)
    if s:
        d,o,c = s
        if t < o: return o
        n = int((t-o)//BAR)+1
        if o+n*BAR < c: return o+n*BAR
        return CAL.session_open(CAL.next_session(d))
    d = CAL.date_to_session(pd.Timestamp(t.tz_convert('America/New_York').date()), direction='next')
    return CAL.session_open(d)

def db(path=DB_PATH):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    c=sqlite3.connect(str(path), timeout=30, isolation_level=None)
    c.row_factory=sqlite3.Row
    c.execute('PRAGMA journal_mode=WAL'); c.execute('PRAGMA synchronous=FULL'); c.execute('PRAGMA busy_timeout=30000')
    c.executescript('''
    CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY,value TEXT NOT NULL);
    CREATE TABLE IF NOT EXISTS positions(symbol TEXT PRIMARY KEY,sector TEXT,qty INTEGER,entry REAL,entry_time TEXT,stop REAL,peak REAL,entry_fee REAL,rule_id TEXT);
    CREATE TABLE IF NOT EXISTS orders(id TEXT PRIMARY KEY,symbol TEXT,side TEXT,qty INTEGER,signal_bar TEXT,created TEXT,scheduled TEXT,reference REAL,stop_distance REAL,sector TEXT,reason TEXT,status TEXT,fill REAL,fill_time TEXT,fee REAL,rule_id TEXT);
    CREATE TABLE IF NOT EXISTS decisions(symbol TEXT,bar TEXT,rule_id TEXT,decision TEXT,reason TEXT,PRIMARY KEY(symbol,bar,rule_id));
    CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY AUTOINCREMENT,time TEXT,kind TEXT,detail TEXT);
    CREATE TABLE IF NOT EXISTS bars(symbol TEXT,ts TEXT,o REAL,h REAL,l REAL,c REAL,v REAL,PRIMARY KEY(symbol,ts));
    CREATE TABLE IF NOT EXISTS ranks(day TEXT,symbol TEXT,rank INTEGER,score REAL,adv REAL,price REAL,trend INTEGER,rs REAL,vol REAL,PRIMARY KEY(day,symbol));
    CREATE TABLE IF NOT EXISTS rank_meta(day TEXT PRIMARY KEY,total INTEGER,covered INTEGER,eligible INTEGER,source TEXT,regime INTEGER,created TEXT);
    CREATE TABLE IF NOT EXISTS daily_returns(day TEXT,symbol TEXT,returns_json TEXT,PRIMARY KEY(day,symbol));
    CREATE TABLE IF NOT EXISTS candidates(bar TEXT,symbol TEXT,rank INTEGER,score REAL,sector TEXT,status TEXT,reason TEXT,PRIMARY KEY(bar,symbol));
    CREATE TABLE IF NOT EXISTS nav(time TEXT PRIMARY KEY,equity REAL,cash REAL);
    CREATE TABLE IF NOT EXISTS trades(id TEXT PRIMARY KEY,symbol TEXT,qty INTEGER,entry REAL,exit REAL,entry_time TEXT,exit_time TEXT,pnl REAL,reason TEXT,rule_id TEXT);
    CREATE TABLE IF NOT EXISTS cooldown(symbol TEXT PRIMARY KEY,exit_time TEXT);
    CREATE TABLE IF NOT EXISTS metadata(symbol TEXT PRIMARY KEY,sector TEXT,earnings TEXT,checked TEXT,eligible INTEGER);
    ''')
    try:
        with tx(c):
            old=get(c,'rule_id')
            if old and old!=RULE_ID: raise RuntimeError('Strategy version mismatch. Use a new database; never alter existing positions or history.')
            if not old:
                put(c,'rule_id',RULE_ID); put(c,'rules',RULE_JSON); put(c,'cash',R.capital); put(c,'paused',1); put(c,'peak_nav',R.capital)
        return c
    except BaseException:
        c.close(); raise

@contextlib.contextmanager
def tx(c):
    c.execute('BEGIN IMMEDIATE')
    try: yield; c.execute('COMMIT')
    except BaseException: c.execute('ROLLBACK'); raise

def get(c,k,default=None):
    r=c.execute('SELECT value FROM meta WHERE key=?',(k,)).fetchone()
    return r[0] if r else default

def put(c,k,v): c.execute('INSERT OR REPLACE INTO meta VALUES(?,?)',(k,str(v)))
def event(c,kind,detail,t=None): c.execute('INSERT INTO events(time,kind,detail) VALUES(?,?,?)',(iso(utc(t)),kind,str(detail)))
def rows(c,q,args=()): return [dict(x) for x in c.execute(q,args).fetchall()]
def pause(c,on=True):
    with tx(c):
        put(c,'paused',int(on)); event(c,'ENTRY_PAUSE' if on else 'ENTRY_RESUME','Local paper only; protective exits remain enabled')
        if on: c.execute("UPDATE orders SET status='CANCELLED' WHERE side='BUY' AND status='PENDING'")

def directory_symbols(df, col):
    """Filter exchange symbols before Yahoo download. Nasdaq integrated -A/-B
    suffixes are preferred shares; ordinary common classes use .A/.B."""
    required={col,'ETF','Test Issue','Security Name'}
    if not required.issubset(df.columns): raise RuntimeError('Exchange directory schema changed')
    df=df[(df['ETF']=='N')&(df['Test Issue']=='N')]
    names=df['Security Name'].fillna('').str.lower()
    df=df[~names.str.contains(r'\bwarrants?\b|\brights?\b|\bunits?\b|preferr?ed|preference shares|depositary shares|acquisition corp|\bspac\b|exchange.traded|closed.end fund|\bnotes?\b|\bbonds?\b',regex=True)]
    if 'Financial Status' in df: df=df[df['Financial Status']=='N']
    # Reject hyphenated Nasdaq preferred suffixes, but preserve common .A/.B etc.
    # Also inspect the ACT / CQS fields where available, independently of name.
    if 'ACT Symbol' in df:
        df=df[~df['ACT Symbol'].fillna('').str.contains(r'\$',regex=True)]
    if 'CQS Symbol' in df:
        df=df[~df['CQS Symbol'].fillna('').str.contains(r'^[A-Z]{1,5}p',regex=True)]
    result=set()
    for x in df[col].dropna():
        x=str(x).strip()
        if re.fullmatch(r'[A-Z]{1,5}(?:\.[A-Z])?',x): result.add(x.replace('.','-'))
    return result

def directory():
    """Broad exchange directory with pre-download security-type filtering."""
    all_syms=set()
    for file,col in [('nasdaqlisted.txt','Symbol'),('otherlisted.txt','NASDAQ Symbol')]:
        u='https://www.nasdaqtrader.com/dynamic/SymDir/'+file
        req=urllib.request.Request(u,headers={'User-Agent':'PinehurstResearch/1.0'})
        with urllib.request.urlopen(req,timeout=30) as f: df=pd.read_csv(io.BytesIO(f.read()),sep='|',dtype=str)
        all_syms.update(directory_symbols(df,col))
    if len(all_syms)<1000: raise RuntimeError('Broad exchange universe incomplete; no new entries')
    print(f'Exchange universe: {len(all_syms):,} candidate symbols after security-type screening',flush=True)
    return sorted(all_syms)

def fetch(symbols,interval,period):
    import yfinance as yf
    out={}; symbols=sorted(set(symbols))
    for i in range(0,len(symbols),50):
        batch=symbols[i:i+50]
        try:
            raw=yf.download(batch,period=period,interval=interval,group_by='ticker',auto_adjust=False,prepost=False,progress=False,threads=4,timeout=20)
            for sym in batch:
                try:
                    if isinstance(raw.columns,pd.MultiIndex):
                        d=raw[sym] if sym in raw.columns.get_level_values(0) else raw.xs(sym,level=1,axis=1)
                    else: d=raw if len(batch)==1 else None
                    if d is None: continue
                    d=d.rename(columns=str.lower).rename(columns={'adj close':'adj_close'})
                    d=d[['open','high','low','close','volume']+(['adj_close'] if 'adj_close' in d else [])].dropna(subset=['open','high','low','close','volume'])
                    if len(d): out[sym]=d.sort_index()
                except (KeyError,ValueError): continue
        except Exception as e: print('Data batch failed:',str(e)[:180],flush=True)
        _report_progress(f'Stocks {interval}: {min(i+len(batch),len(symbols)):,}/{len(symbols):,} attempted; {len(out):,} with data')
        if len(symbols)>100:
            print(f'Data scan: {min(i+len(batch),len(symbols)):,}/{len(symbols):,} attempted; {len(out):,} with data',flush=True)
            time.sleep(.15)
    return out

def daily_clean(d,t):
    d=d.copy(); idx=pd.DatetimeIndex(d.index)
    if idx.tz is not None: idx=idx.tz_convert('America/New_York').tz_localize(None)
    d.index=idx.normalize(); d=d[~d.index.duplicated(keep='first')].sort_index()
    d=d.loc[d.index<=previous_complete_day(t)]
    return d

def rank_daily(data,universe,t):
    target=previous_complete_day(t); bench=daily_clean(data['SPY'],t)
    if len(bench)<210 or bench.index[-1]!=target: raise RuntimeError('SPY daily data incomplete')
    b=bench.get('adj_close',bench.close).dropna(); regime=bool(b.iloc[-1]>b.ewm(span=100,adjust=False).mean().iloc[-1] and b.ewm(span=20,adjust=False).mean().iloc[-1]>b.ewm(span=50,adjust=False).mean().iloc[-1])
    br=b.iloc[-1]/b.iloc[-64]-1; rec=[]; hist={}; covered=0
    for sym in universe:
        if sym not in data: continue
        d=daily_clean(data[sym],t)
        if len(d)==0 or d.index[-1]!=target: continue
        covered+=1
        p=d.get('adj_close',d.close).dropna()
        if len(p)<210 or not np.isfinite(p.iloc[-1]) or p.iloc[-1]<=0: continue
        adv=float((d.close*d.volume).tail(20).median()); price=float(d.close.iloc[-1])
        if price<R.min_price or adv<R.min_dollar_volume: continue
        r=p.pct_change().dropna(); v=float(r.tail(63).std()*np.sqrt(252))
        if not np.isfinite(v) or v<=0: continue
        mom63=float(p.iloc[-1]/p.iloc[-64]-1); mom126=float(p.iloc[-1]/p.iloc[-127]-1)
        ema20=p.ewm(span=20,adjust=False).mean().iloc[-1]; ema50=p.ewm(span=50,adjust=False).mean().iloc[-1]; ema200=p.ewm(span=200,adjust=False).mean().iloc[-1]
        trend=int(p.iloc[-1]>ema50>ema200 and ema20>ema50 and mom63>0 and mom63>br)
        quality=float(r.tail(63).mean()/r.tail(63).std())
        rec.append(dict(symbol=sym,adv=adv,price=price,trend=trend,rs=mom63-br,vol=v,mom63=mom63,mom126=mom126,persistence=quality,trend_strength=float(ema50/ema200-1),volume=float((d.close*d.volume).tail(5).median()/adv)))
        hist[sym]=r.tail(126).to_json(date_format='iso')
    if covered/max(len(universe),1)<R.daily_coverage: raise RuntimeError(f'Daily coverage {covered}/{len(universe)} below {R.daily_coverage:.0%}; no new entries')
    if not rec: raise RuntimeError('No liquid securities with sufficient history')
    a=pd.DataFrame(rec)
    factors={'rs':.25,'mom63':.15,'mom126':.15,'persistence':.15,'trend_strength':.15,'volume':.05,'vol':.10}
    a['score']=sum(w*a[k].rank(pct=True,ascending=k!='vol') for k,w in factors.items())*100
    a=a.sort_values(['score','symbol'],ascending=[False,True]); a['rank']=np.arange(1,len(a)+1)
    return a,hist,covered,regime

def ensure_ranks(c,t,universe_file=None):
    day=str(previous_complete_day(t).date())
    source_key=('directory-v1' if not universe_file else hashlib.sha256(Path(universe_file).read_bytes()).hexdigest())
    with tx(c):
        if get(c,'universe_key') not in (None,source_key): raise RuntimeError('Universe changed. Use a separate database for the new research configuration.')
        put(c,'universe_key',source_key)
    if c.execute('SELECT 1 FROM rank_meta WHERE day=?',(day,)).fetchone(): return day
    if universe_file:
        data=pd.read_csv(universe_file); universe=sorted(set(data['symbol'].astype(str).str.upper().str.replace('.','-',regex=False)))
        if not universe or any(not re.fullmatch(r'[A-Z]{1,5}(?:-[A-Z])?',x) for x in universe): raise ValueError('Invalid universe CSV symbols')
        source='User-provided universe CSV (not necessarily broad)'
    else: universe=directory(); source='Nasdaq Trader exchange directories (preferred-suffix filter v2)'
    universe=[s for s in universe if s!='SPY']
    a,hist,covered,regime=rank_daily(fetch(universe+['SPY'],'1d','1y'),universe,t)
    with tx(c):
        if c.execute('SELECT 1 FROM rank_meta WHERE day=?',(day,)).fetchone(): return day
        c.executemany('INSERT INTO ranks VALUES(?,?,?,?,?,?,?,?,?)',[(day,x.symbol,int(x.rank),float(x.score),float(x.adv),float(x.price),int(x.trend),float(x.rs),float(x.vol)) for x in a.itertuples()])
        c.executemany('INSERT INTO daily_returns VALUES(?,?,?)',[(day,s,h) for s,h in hist.items()])
        c.execute('INSERT INTO rank_meta VALUES(?,?,?,?,?,?,?)',(day,len(universe),covered,len(a),source,int(regime),iso(utc())))
        event(c,'RANK_SNAPSHOT',f'{covered}/{len(universe)} data coverage; {len(a)} liquid candidates; regime={regime}')
    return day

def clean_intraday(d,t):
    idx=pd.DatetimeIndex(d.index)
    if idx.tz is None: raise ValueError('Intraday timestamps must be timezone-aware')
    d=d.copy(); d.index=idx.tz_convert(UTC); d=d[~d.index.duplicated(keep='first')].sort_index()
    d=d.loc[d.index+BAR<=utc(t)-pd.Timedelta(seconds=R.lag_seconds)]
    valid=(d[['open','high','low','close']]>0).all(axis=1)&(d.high>=d[['open','close','low']].max(axis=1))&(d.low<=d[['open','close','high']].min(axis=1))&(d.volume>=0)
    d=d.loc[valid]
    ok=[]
    for dt in d.index:
        s=session(dt); ok.append(bool(s and s[1]<=dt and dt+BAR<=s[2] and (dt-s[1])%BAR==pd.Timedelta(0)))
    return d.loc[ok,['open','high','low','close','volume']]

def archive(c,sym,d):
    # First observed completed bar wins. Later provider revisions cannot rewrite it.
    last=c.execute('SELECT max(ts) FROM bars WHERE symbol=?',(sym,)).fetchone()[0]
    if last: d=d.loc[d.index>utc(last)]
    c.executemany('INSERT OR IGNORE INTO bars VALUES(?,?,?,?,?,?,?)',[(sym,iso(t),*map(float,v)) for t,v in zip(d.index,d[['open','high','low','close','volume']].to_numpy())])
    a=pd.read_sql_query('SELECT ts,o,h,l,c,v FROM bars WHERE symbol=? ORDER BY ts',c,params=(sym,))
    if a.empty: return pd.DataFrame(columns=['open','high','low','close','volume'])
    a.index=pd.to_datetime(a.pop('ts'),utc=True); return a.rename(columns=dict(o='open',h='high',l='low',c='close',v='volume'))

def complete_groups(d,n):
    """Session-anchored full 1h / 4h groups; short end-of-session stubs omitted."""
    records=[]
    for _,g in d.groupby(d.index.tz_convert('America/New_York').date):
        s=session(g.index[0]); o=s[1]
        for _,b in g.groupby((g.index-o)//(BAR*n)):
            if len(b)==n and (b.index[-1]-b.index[0])==BAR*(n-1) and (b.index[0]-o)%(BAR*n)==pd.Timedelta(0): records.append((b.index[-1]+BAR,float(b.close.iloc[-1])))
    return pd.Series(dict(records),dtype=float).sort_index()

def rail_features(d):
    """Causal adaptive scalar filter and ATR rail, independent of legacy optimizer.
    No backward fill, no future bars, no symbol-dependent tuned settings.
    """
    p=d.close.astype(float); prev=p.shift(1)
    tr=pd.concat([d.high-d.low,(d.high-prev).abs(),(d.low-prev).abs()],axis=1).max(axis=1)
    atr=tr.ewm(alpha=1/14,adjust=False).mean()
    centers=[]; rails=[]; states=[]; center=float(p.iloc[0]); rail=center-R.rail_mult*float(atr.iloc[0]); bullish=True
    for price,a in zip(p,atr):
        old=center; gain=R.slow+(R.fast-R.slow)*min(1.,abs(price-center)/max(3*a,1e-9)); center+=gain*(price-center)
        if bullish:
            if price<rail: bullish=False; rail=center+R.rail_mult*a
            else: rail=max(rail,center-R.rail_mult*a)
        else:
            if price>rail: bullish=True; rail=center-R.rail_mult*a
            else: rail=min(rail,center+R.rail_mult*a)
        centers.append(center); rails.append(rail); states.append(bullish)
    f=pd.DataFrame({'center':centers,'rail':rails,'bull':states,'atr':atr},index=p.index)
    slope=f.center.diff().ewm(span=5,adjust=False).mean()
    f['entry']=((p>f.rail)&f.bull&(slope>0)&((p-f.center)/atr.clip(lower=1e-9)<=R.max_extension_atr)).rolling(R.confirm).sum().eq(R.confirm)
    f['exit']=((p<f.rail)&~f.bull&(slope<0)).rolling(R.confirm).sum().eq(R.confirm)
    return f

def assess(d):
    if len(d)<R.warmup: return None
    # A recent missing exchange bar is a data failure, not a valid signal.
    last=d.index[-1]; recent=CAL.sessions_in_range(pd.Timestamp(d.index[0].tz_convert('America/New_York').date()),pd.Timestamp(last.tz_convert('America/New_York').date()))[-5:]
    required=[]
    for day in recent:
        start=CAL.session_open(day); end=min(CAL.session_close(day)-BAR,last)
        required.extend(pd.date_range(start,end,freq=BAR))
    if not set(required).issubset(set(d.index)): return None
    # Corporate-action/price-discontinuity safeguard; manual review rather than fake fills.
    if (d.open.div(d.close.shift()).sub(1).abs().tail(26)>.30).any(): return None
    f=rail_features(d); h=complete_groups(d,4); q=complete_groups(d,16)
    if len(h)<35 or len(q)<25: return None
    def bullish(p): return bool(p.iloc[-1]>p.ewm(span=20,adjust=False).mean().iloc[-1] and p.ewm(span=10,adjust=False).mean().iloc[-1]>p.ewm(span=20,adjust=False).mean().iloc[-1])
    x=f.iloc[-1]; return dict(price=float(d.close.iloc[-1]),atr=float(x.atr),rail=float(x.rail),entry=bool(x.entry),exit=bool(x.exit),hour=bullish(h),four=bullish(q))

def get_metadata(c,sym,t,sector_map=None):
    saved=c.execute('SELECT * FROM metadata WHERE symbol=?',(sym,)).fetchone()
    if saved and utc(t)-utc(saved['checked'])<pd.Timedelta(hours=20): return dict(saved)
    import yfinance as yf
    sector=''; earnings=''; eligible=0
    try:
        tick=yf.Ticker(sym); info=tick.info; sector=str(info.get('sector') or (sector_map or {}).get(sym,'')).strip(); eligible=int(info.get('quoteType')=='EQUITY' and bool(sector))
        # Unknown calendar does not certify no event. Block new entries on unknown status.
        cal=tick.calendar
        dates=cal.get('Earnings Date',[]) if isinstance(cal,dict) else []
        if not isinstance(dates,(list,tuple)): dates=[dates]
        upcoming=sorted(str(pd.Timestamp(x).date()) for x in dates if x is not None and not pd.isna(x) and pd.Timestamp(x).date()>=utc(t).tz_convert('America/New_York').date())
        if upcoming: earnings=upcoming[0]
    except Exception: pass
    c.execute('INSERT OR REPLACE INTO metadata VALUES(?,?,?,?,?)',(sym,sector,earnings,iso(t),eligible))
    return dict(symbol=sym,sector=sector,earnings=earnings,eligible=eligible,checked=iso(t))

def exposure_corr(c,day,sym,others):
    if not others: return 0.
    vals={}
    for s in [sym]+list(others):
        r=c.execute('SELECT returns_json FROM daily_returns WHERE day=? AND symbol=?',(day,s)).fetchone()
        if not r: return float('inf')
        vals[s]=pd.read_json(io.StringIO(r[0]),typ='series'); vals[s].index=pd.to_datetime(vals[s].index,utc=True)
    a=pd.concat(vals,axis=1).dropna()
    if len(a)<60: return float('inf')
    corr=a.corr()[sym].drop(sym)
    return float(corr.max()) if corr.notna().all() else float('inf')

def queue(c,symbol,side,qty,bar,t,ref,distance,sector,reason):
    key=hashlib.sha256(f'{RULE_ID}|{symbol}|{side}|{iso(bar)}'.encode()).hexdigest()[:24]
    if qty<1: return False
    if c.execute("SELECT 1 FROM orders WHERE symbol=? AND status='PENDING'",(symbol,)).fetchone(): return False
    cur=c.execute('INSERT OR IGNORE INTO orders VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',(key,symbol,side,qty,iso(bar),iso(t),iso(next_open(t)),ref,distance,sector,reason,'PENDING',None,None,None,RULE_ID))
    if cur.rowcount: event(c,'ORDER_PROPOSAL',f'{side} {qty} {symbol}: {reason}',t)
    return bool(cur.rowcount)

def mark(c,frames,expected=None):
    cash=float(get(c,'cash')); val=cash; exp={}; complete=True
    for p in rows(c,'SELECT * FROM positions'):
        d=frames.get(p['symbol']); fresh=d is not None and len(d)>0 and (expected is None or d.index[-1]==expected)
        if not fresh: complete=False
        px=float(d.close.iloc[-1]) if d is not None and len(d)>0 else float(p['entry'])
        value=px*p['qty']; val+=value; exp[p['sector']]=exp.get(p['sector'],0)+value
    return val,cash,exp,complete

def fill_pending(c,frames,t,expected,allow_buy):
    for o in rows(c,"SELECT * FROM orders WHERE status='PENDING' ORDER BY CASE side WHEN 'SELL' THEN 0 ELSE 1 END,created,id"):
        sym=o['symbol']; d=frames.get(sym); scheduled=utc(o['scheduled'])
        if o['side']=='BUY' and not allow_buy:
            c.execute("UPDATE orders SET status='CANCELLED' WHERE id=?",(o['id'],)); continue
        if utc(t)<scheduled+BAR+pd.Timedelta(seconds=R.lag_seconds): continue
        if d is None or scheduled not in d.index or utc(t)>scheduled+BAR+pd.Timedelta(minutes=10):
            if o['side']=='BUY': c.execute("UPDATE orders SET status='EXPIRED' WHERE id=?",(o['id'],)); event(c,'ORDER_EXPIRED',sym,t)
            else:
                # Never fabricate a fill at a missed bar. Reschedule the protective exit.
                c.execute('UPDATE orders SET scheduled=? WHERE id=?',(iso(next_open(t)),o['id'])); event(c,'EXIT_RETRY',sym,t)
            continue
        earlier=d.loc[d.index<scheduled,'close']
        if len(earlier) and abs(float(d.loc[scheduled,'open'])/float(earlier.iloc[-1])-1)>.30:
            c.execute("UPDATE orders SET status='REVIEW_REQUIRED' WHERE id=?",(o['id'],)); put(c,'paused',1); event(c,'CORPORATE_ACTION_REVIEW',sym,t); continue
        raw=float(d.loc[scheduled,'open']); qty=int(o['qty']); px=raw*(1+(1 if o['side']=='BUY' else -1)*R.slip_bps/10000); fee=px*qty*R.fee_bps/10000; cash=float(get(c,'cash'))
        if o['side']=='BUY':
            # Value holdings at the scheduled opening, not the later candle close.
            nav=cash; exposure={}; complete=True
            for held in rows(c,'SELECT * FROM positions'):
                hd=frames.get(held['symbol'])
                if hd is None or scheduled not in hd.index: complete=False; break
                value=float(hd.loc[scheduled,'open'])*held['qty']; nav+=value; exposure[held['sector']]=exposure.get(held['sector'],0)+value
            reason=None
            if not complete: reason='missing portfolio opening marks'
            elif abs(raw/o['reference']-1)>R.max_entry_gap: reason='entry gap limit'
            elif c.execute('SELECT 1 FROM positions WHERE symbol=?',(sym,)).fetchone(): reason='already held'
            elif c.execute('SELECT count(*) FROM positions').fetchone()[0]>=R.max_positions: reason='position cap'
            elif px*qty+fee>cash or px*qty>nav*R.max_weight or exposure.get(o['sector'],0)+px*qty>nav*R.sector_cap: reason='cash/weight/sector limit'
            elif qty*o['stop_distance']>nav*R.risk_per_trade: reason='risk budget'
            if reason:
                c.execute("UPDATE orders SET status='REJECTED' WHERE id=?",(o['id'],)); event(c,'FILL_REJECT',f'{sym}: {reason}',t); continue
            c.execute('INSERT INTO positions VALUES(?,?,?,?,?,?,?,?,?)',(sym,o['sector'],qty,px,iso(scheduled),px-o['stop_distance'],px,fee,RULE_ID)); put(c,'cash',cash-px*qty-fee)
        else:
            p=c.execute('SELECT * FROM positions WHERE symbol=?',(sym,)).fetchone()
            if not p or p['qty']!=qty:
                c.execute("UPDATE orders SET status='REJECTED' WHERE id=?",(o['id'],)); put(c,'paused',1); event(c,'RECONCILE_ERROR',sym,t); continue
            pnl=(px-p['entry'])*qty-fee-p['entry_fee']; put(c,'cash',cash+px*qty-fee)
            c.execute('INSERT INTO trades VALUES(?,?,?,?,?,?,?,?,?,?)',(o['id'],sym,qty,p['entry'],px,p['entry_time'],iso(scheduled),pnl,o['reason'],RULE_ID)); c.execute('DELETE FROM positions WHERE symbol=?',(sym,)); c.execute('INSERT OR REPLACE INTO cooldown VALUES(?,?)',(sym,iso(scheduled)))
        c.execute("UPDATE orders SET status='FILLED',fill=?,fill_time=?,fee=? WHERE id=?",(px,iso(scheduled),fee,o['id'])); event(c,'SIMULATED_FILL',f'{o["side"]} {qty} {sym} @ {px:.4f}',t)

def elapsed_bars(a,b):
    a,b=utc(a),utc(b); count=0
    for day in CAL.sessions_in_range(pd.Timestamp(a.tz_convert('America/New_York').date()),pd.Timestamp(b.tz_convert('America/New_York').date())):
        o=CAL.session_open(day); e=CAL.session_close(day)
        lo=max(o,a); hi=min(e,b+BAR)
        count+=max(0,int((hi-lo)//BAR))
    return count

def risk_state(c,nav,t):
    day=utc(t).tz_convert('America/New_York').date(); week=day-pd.Timedelta(days=day.weekday())
    for k,period in [('day',str(day)),('week',str(week))]:
        if get(c,k+'_period')!=period:
            prev=c.execute('SELECT equity FROM nav ORDER BY time DESC LIMIT 1').fetchone()
            put(c,k+'_period',period); put(c,k+'_base',float(prev[0]) if prev else nav)
    peak=max(float(get(c,'peak_nav',nav)),nav); put(c,'peak_nav',peak)
    daily=nav/float(get(c,'day_base'))-1; weekly=nav/float(get(c,'week_base'))-1; dd=nav/peak-1
    if daily<=-R.daily_loss or weekly<=-R.weekly_loss or dd<=-R.drawdown:
        put(c,'paused',1); event(c,'RISK_PAUSE',f'Day {daily:.2%}, week {weekly:.2%}, drawdown {dd:.2%}',t)
    return daily,weekly,dd

def cycle(c,universe_file=None):
    start=utc(); s=session(start); expected=latest_bar(start)
    if not s or not expected or start>s[2]+pd.Timedelta(minutes=5) or start-(expected+BAR)>pd.Timedelta(minutes=R.bar_age_minutes): return 'Outside current completed-bar window'
    if get(c,'last_bar')==iso(expected): return 'Already processed this completed bar'
    day=str(previous_complete_day(start).date()); rank_error=''
    # Rank refresh can be slow; separate premarket refresh recommended. Never backdate signals.
    try: ensure_ranks(c,start,universe_file)
    except Exception as e: rank_error=str(e); event(c,'RANK_ERROR',rank_error)
    ranks=rows(c,'SELECT * FROM ranks WHERE day=? AND trend=1 AND score>=? ORDER BY rank LIMIT ?',(day,R.min_score,R.shortlist))
    rm=c.execute('SELECT * FROM rank_meta WHERE day=?',(day,)).fetchone(); held=rows(c,'SELECT * FROM positions'); pending=rows(c,"SELECT * FROM orders WHERE status='PENDING'")
    # Only the best 20 daily candidates receive intraday evaluation; always include holdings & orders.
    shortlist=ranks[:R.finalists]; symbols={x['symbol'] for x in shortlist+held+pending}|{'SPY'}
    # Bootstrap 50d once; fetch incremental 5d afterward; immutable stored bars accumulate.
    boot=[x for x in symbols if c.execute('SELECT count(*) FROM bars WHERE symbol=?',(x,)).fetchone()[0]<R.warmup]
    raw=fetch(boot,'15m','50d') if boot else {}; raw.update(fetch(set(symbols)-set(boot),'15m','5d'))
    # Fetch metadata outside DB write transaction; no optimizer or UI dependencies.
    metadata={}
    if not rank_error and rm and rm['regime'] and get(c,'paused')=='0':
        for x in shortlist:
            sym=x['symbol']; metadata[sym]=get_metadata(c,sym,utc())
    now=utc(); expected_now=latest_bar(now)
    if expected_now is None or now-(expected_now+BAR)>pd.Timedelta(minutes=R.bar_age_minutes) or session(now)!=s or now>s[2]+pd.Timedelta(minutes=5): return 'Data retrieval finished too late; no decisions'
    if get(c,'last_bar')==iso(expected_now): return 'Already processed this completed bar'
    expected=expected_now; frames={}; features={}
    with tx(c):
        for sym,d in raw.items():
            d=clean_intraday(d,now); frames[sym]=archive(c,sym,d)
            if len(frames[sym]) and frames[sym].index[-1]==expected: features[sym]=assess(frames[sym])
        nav,cash,exp,complete=mark(c,frames,expected)
        bench=features.get('SPY'); session_open=s[1]; session_close=s[2]
        gate_reasons=[]
        if rank_error or not rm: gate_reasons.append('Daily ranking unavailable: '+(rank_error or 'missing snapshot'))
        elif not rm['regime']: gate_reasons.append('Daily SPY regime not bullish')
        if get(c,'paused')!='0': gate_reasons.append('Simulated buys paused')
        if not complete: gate_reasons.append('Held-position price unavailable')
        if not bench: gate_reasons.append('SPY completed-bar data/warm-up unavailable')
        elif not (bench['hour'] and bench['four']): gate_reasons.append('SPY 1H/4H trend not bullish')
        if not session_open+pd.Timedelta(minutes=60)<=now<session_close-pd.Timedelta(minutes=45): gate_reasons.append('Outside strategy entry hours')
        allow_buy=not gate_reasons
        # Simulated order was authorized before its scheduled opening. Do not use
        # the later bar's trend to decide whether its opening fill was profitable.
        fill_pending(c,frames,now,expected,get(c,'paused')=='0')
        nav,cash,exp,complete=mark(c,frames,expected)
        if complete:
            risk_state(c,nav,now); c.execute('INSERT OR IGNORE INTO nav VALUES(?,?,?)',(iso(expected+BAR),nav,cash))
        if get(c,'paused')=='1': c.execute("UPDATE orders SET status='CANCELLED' WHERE side='BUY' AND status='PENDING'")
        for p in rows(c,'SELECT * FROM positions'):
            sym=p['symbol']; f=features.get(sym)
            if not f:
                event(c,'STALE_POSITION',f'{sym}: no fresh completed-bar assessment; manual review required',now); continue
            if c.execute('SELECT 1 FROM decisions WHERE symbol=? AND bar=? AND rule_id=?',(sym,iso(expected),RULE_ID)).fetchone(): continue
            price=f['price']; peak=max(p['peak'],price); stop=max(p['stop'],peak-R.trail_atr*f['atr']); bars=elapsed_bars(p['entry_time'],expected)
            # close-confirmed protective exit overrides min-hold; no fictitious intrabar stop fill.
            reason='Protective stop breach' if price<=p['stop'] else ('Confirmed trend deterioration' if bars>=R.min_hold and f['exit'] and not f['hour'] else '')
            c.execute('UPDATE positions SET peak=?,stop=? WHERE symbol=?',(peak,stop,sym))
            if reason: queue(c,sym,'SELL',p['qty'],expected,now,price,0,p['sector'],reason)
            c.execute('INSERT OR IGNORE INTO decisions VALUES(?,?,?,?,?)',(sym,iso(expected),RULE_ID,'SELL' if reason else 'HOLD',reason or 'Thesis intact / minimum hold'))
        open_positions=rows(c,'SELECT * FROM positions'); pend_buys=rows(c,"SELECT * FROM orders WHERE status='PENDING' AND side='BUY'")
        exposure=dict(exp); reserved=0.; occupied={p['symbol'] for p in open_positions+pend_buys}
        for o in pend_buys:
            value=o['qty']*o['reference']*(1+R.max_entry_gap+(.002)); reserved+=value; exposure[o['sector']]=exposure.get(o['sector'],0)+value
        for x in shortlist:
            sym=x['symbol']; f=features.get(sym); m=metadata.get(sym,{}); sector=m.get('sector',''); status='WAIT'; reason=''
            if sym in occupied: status='HELD / PENDING'; reason='Already allocated'
            elif not allow_buy or get(c,'paused')!='0': reason='; '.join(gate_reasons) or 'Risk circuit breaker paused entries'
            elif not f: reason='Missing fresh data or warmup'
            elif not m.get('eligible') or not m.get('earnings'): reason='Security type/sector/earnings calendar unavailable'
            elif (pd.Timestamp(m['earnings']).date()-now.tz_convert('America/New_York').date()).days<=3: reason='Earnings within 3 days'
            elif not (f['entry'] and f['hour'] and f['four']): reason='Multi-timeframe/rail confirmation not met'
            elif len(occupied)>=R.max_positions: reason='Position limit'
            elif (cd:=c.execute('SELECT exit_time FROM cooldown WHERE symbol=?',(sym,)).fetchone()) and elapsed_bars(cd[0],expected)<=R.cooldown: reason='Cooldown active'
            elif exposure_corr(c,day,sym,occupied)>R.correlation_cap: reason='Correlation limit / missing overlap'
            elif c.execute('SELECT 1 FROM decisions WHERE symbol=? AND bar=? AND rule_id=?',(sym,iso(expected),RULE_ID)).fetchone(): reason='Bar already processed'
            else:
                distance=max(R.stop_atr*f['atr'],.02*f['price']); worst=f['price']*(1+R.max_entry_gap+.002)
                budget=min(nav*R.max_weight,nav*R.sector_cap-exposure.get(sector,0),cash-reserved)
                qty=max(0,int(min(budget/worst,nav*R.risk_per_trade/distance)))
                if qty and queue(c,sym,'BUY',qty,expected,now,f['price'],distance,sector,'Rank + daily/4h/1h/15m confirmation'):
                    status='PAPER ORDER QUEUED'; reason=f'{qty} shares; next eligible bar open'; occupied.add(sym); reserved+=qty*worst; exposure[sector]=exposure.get(sector,0)+qty*worst
                    c.execute('INSERT OR IGNORE INTO decisions VALUES(?,?,?,?,?)',(sym,iso(expected),RULE_ID,'BUY',reason))
                else: reason='Insufficient risk/cash capacity or duplicate order'
            # WAIT on an unavailable data feed is not a final decision. A timely retry
            # may evaluate a bar for the first time; an actual recorded trade is immutable.
            transient=bool(rank_error or not bench or not f or not complete)
            if not transient or status!='WAIT':
                c.execute('INSERT OR IGNORE INTO decisions VALUES(?,?,?,?,?)',(sym,iso(expected),RULE_ID,status,reason))
            c.execute('INSERT INTO candidates VALUES(?,?,?,?,?,?,?) ON CONFLICT(bar,symbol) DO UPDATE SET sector=excluded.sector,status=excluded.status,reason=excluded.reason WHERE candidates.status=\'WAIT\'',(iso(expected),sym,x['rank'],x['score'],sector,status,reason))
        missing=[sym for sym in symbols if not features.get(sym)]
        diagnostics=dict(time=iso(now),expected_close=iso(expected+BAR),rank_error=rank_error,ranked=len(shortlist),assessed=sum(bool(features.get(x['symbol'])) for x in shortlist),gates=gate_reasons,missing=missing)
        put(c,'web_stock_diagnostics',json.dumps(diagnostics))
        put(c,'last_cycle',iso(now))
        # Do not mark an unsuccessful data retrieval as a completed trading bar.
        if not rank_error and rm and not missing and complete: put(c,'last_bar',iso(expected))
        put(c,'last_status','OK' if complete and not rank_error and not missing else 'DATA WARNING: '+(rank_error or ('Missing assessments: '+', '.join(missing))))
        put(c,'fresh_positions',int(complete))
    return f'Processed {iso(expected)}; {len(shortlist)} intraday candidates; {len(occupied)} allocated/pending; {get(c,"last_status")}'


# ===== Independent futures research engine =====
fut_PRODUCTS = (('GC=F', 'Gold', 'Metals', 'gold'), ('MGC=F', 'Micro Gold', 'Metals', 'gold'), ('SI=F', 'Silver', 'Metals', 'silver'), ('SIL=F', 'Micro Silver', 'Metals', 'silver'), ('HG=F', 'Copper', 'Metals', 'copper'), ('MHG=F', 'Micro Copper', 'Metals', 'copper'), ('PL=F', 'Platinum', 'Metals', 'platinum'), ('PA=F', 'Palladium', 'Metals', 'palladium'), ('CL=F', 'WTI Crude Oil', 'Energy', 'wti'), ('MCL=F', 'Micro WTI', 'Energy', 'wti'), ('BZ=F', 'Brent Crude Oil', 'Energy', 'brent'), ('NG=F', 'Natural Gas', 'Energy', 'natgas'), ('MNG=F', 'Micro Natural Gas', 'Energy', 'natgas'), ('RB=F', 'RBOB Gasoline', 'Energy', 'gasoline'), ('HO=F', 'ULSD / Heating Oil', 'Energy', 'heatingoil'), ('ES=F', 'E-mini S&P 500', 'Equity indexes', 'sp500'), ('MES=F', 'Micro S&P 500', 'Equity indexes', 'sp500'), ('NQ=F', 'E-mini Nasdaq 100', 'Equity indexes', 'nasdaq'), ('MNQ=F', 'Micro Nasdaq 100', 'Equity indexes', 'nasdaq'), ('YM=F', 'E-mini Dow', 'Equity indexes', 'dow'), ('MYM=F', 'Micro Dow', 'Equity indexes', 'dow'), ('RTY=F', 'E-mini Russell 2000', 'Equity indexes', 'russell'), ('M2K=F', 'Micro Russell 2000', 'Equity indexes', 'russell'), ('NKD=F', 'Nikkei 225 USD', 'Equity indexes', 'nikkei'), ('VX=F', 'VIX Futures', 'Volatility', 'vix'), ('BTC=F', 'Bitcoin Futures', 'Crypto', 'bitcoin'), ('MBT=F', 'Micro Bitcoin', 'Crypto', 'bitcoin'), ('ETH=F', 'Ether Futures', 'Crypto', 'ether'), ('MET=F', 'Micro Ether', 'Crypto', 'ether'), ('SOL=F', 'Solana Futures', 'Crypto', 'sol'), ('MSL=F', 'Micro Solana', 'Crypto', 'sol'), ('XRP=F', 'XRP Futures', 'Crypto', 'xrp'), ('MXP=F', 'Micro XRP', 'Crypto', 'xrp'), ('MAV=F', 'Micro Avalanche', 'Crypto', 'avax'), ('LNK=F', 'Chainlink Futures', 'Crypto', 'link'), ('XLM=F', 'Lumens Futures', 'Crypto', 'xlm'), ('ZC=F', 'Corn', 'Agriculture', 'corn'), ('ZW=F', 'Chicago Wheat', 'Agriculture', 'wheat'), ('KE=F', 'KC Wheat', 'Agriculture', 'kcwheat'), ('ZS=F', 'Soybeans', 'Agriculture', 'soybeans'), ('ZM=F', 'Soybean Meal', 'Agriculture', 'soymeal'), ('ZL=F', 'Soybean Oil', 'Agriculture', 'soyoil'), ('ZO=F', 'Oats', 'Agriculture', 'oats'), ('ZR=F', 'Rough Rice', 'Agriculture', 'rice'), ('KC=F', 'Coffee', 'Soft commodities', 'coffee'), ('SB=F', 'Sugar', 'Soft commodities', 'sugar'), ('CC=F', 'Cocoa', 'Soft commodities', 'cocoa'), ('CT=F', 'Cotton', 'Soft commodities', 'cotton'), ('OJ=F', 'Orange Juice', 'Soft commodities', 'orangejuice'), ('LE=F', 'Live Cattle', 'Livestock', 'cattle'), ('GF=F', 'Feeder Cattle', 'Livestock', 'feeder'), ('HE=F', 'Lean Hogs', 'Livestock', 'hogs'), ('6E=F', 'Euro FX', 'Currencies', 'eur'), ('6J=F', 'Japanese Yen', 'Currencies', 'jpy'), ('6B=F', 'British Pound', 'Currencies', 'gbp'), ('6A=F', 'Australian Dollar', 'Currencies', 'aud'), ('6C=F', 'Canadian Dollar', 'Currencies', 'cad'), ('6S=F', 'Swiss Franc', 'Currencies', 'chf'), ('6N=F', 'New Zealand Dollar', 'Currencies', 'nzd'), ('6M=F', 'Mexican Peso', 'Currencies', 'mxn'), ('DX=F', 'US Dollar Index', 'Currencies', 'dxy'), ('ZT=F', '2-Year Treasury', 'Interest rates', '2y'), ('ZF=F', '5-Year Treasury', 'Interest rates', '5y'), ('ZN=F', '10-Year Treasury', 'Interest rates', '10y'), ('ZB=F', '30-Year Treasury Bond', 'Interest rates', '30y'), ('UB=F', 'Ultra Treasury Bond', 'Interest rates', 'ultrabond'), ('SR3=F', '3-Month SOFR', 'Interest rates', 'sofr'), ('SR1=F', '1-Month SOFR', 'Interest rates', 'sofr1'), ('30Y=F', '30-Year Yield', 'Interest rates', 'yield30'), ('CSC=F', 'Cash-Settled Cheese', 'Livestock', 'cheese'))

@dataclasses.dataclass(frozen=True)
class fut_Rules:
    version: str = 'PINEHURST-FUTURES-1.0-research'
    fast: float = 0.34
    slow: float = 0.055
    rail_mult: float = 1.35
    confirm: int = 5
    warmup: int = 260
    lag_seconds: int = 90
    stale_minutes: int = 22
    min_score: float = 75.0
    max_candidates: int = 10
    max_category: int = 2
    max_extension_atr: float = 3.0
    max_daily_age: int = 4
    daily_min_bars: int = 120
    min_daily_volume: float = 100.0
fut_R = fut_Rules()
fut_RULE_ID = hashlib.sha256(json.dumps([dataclasses.asdict(fut_R), fut_PRODUCTS], sort_keys=True).encode()).hexdigest()[:16]
fut_DB = Path(os.getenv('PINEHURST_FUTURES_DB', str(Path.home() / '.pinehurst_autotrader' / 'futures_research.sqlite3'))).expanduser()
fut_BAR = pd.Timedelta(minutes=15)
fut_COLS = ['open', 'high', 'low', 'close', 'volume']

def fut_utc(t=None):
    t = pd.Timestamp.now(tz='UTC') if t is None else pd.Timestamp(t)
    if t.tzinfo is None:
        raise ValueError('Timezone-aware timestamp required')
    return t.tz_convert('UTC')

def fut_db(path=fut_DB):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(path, timeout=30, isolation_level=None)
    c.row_factory = sqlite3.Row
    c.execute('PRAGMA journal_mode=WAL')
    c.execute('PRAGMA busy_timeout=30000')
    c.executescript('CREATE TABLE IF NOT EXISTS meta(k TEXT PRIMARY KEY,v TEXT);\n    CREATE TABLE IF NOT EXISTS snapshots(id INTEGER PRIMARY KEY AUTOINCREMENT, observed TEXT NOT NULL, payload TEXT NOT NULL);\n    CREATE TABLE IF NOT EXISTS signals(symbol TEXT,bar TEXT,rule TEXT,observed TEXT,status TEXT,detail TEXT,PRIMARY KEY(symbol,bar,rule));')
    # Separate forward-only reference ledger; never infer earlier buys from old WAIT rows.
    c.executescript("""
    CREATE TABLE IF NOT EXISTS model_trades (
        id INTEGER PRIMARY KEY AUTOINCREMENT, symbol TEXT NOT NULL,
        family TEXT NOT NULL, category TEXT NOT NULL,
        entry_time TEXT NOT NULL, entry_bar TEXT NOT NULL, entry_price REAL NOT NULL,
        exit_time TEXT, exit_bar TEXT, exit_price REAL,
        entry_reason TEXT, exit_reason TEXT, rule TEXT NOT NULL,
        UNIQUE(symbol,entry_bar,rule));
    CREATE UNIQUE INDEX IF NOT EXISTS model_one_open_family ON model_trades(family) WHERE exit_time IS NULL;
    """)
    c.execute('INSERT OR IGNORE INTO meta VALUES (?,?)', ('rule', fut_RULE_ID))
    if c.execute("SELECT v FROM meta WHERE k='rule'").fetchone()[0] != fut_RULE_ID:
        c.close()
        raise RuntimeError('Futures research version changed; use a separate futures database.')
    return c

def fut_clean(d, t, intraday):
    if d is None or d.empty or (not set(fut_COLS).issubset(d.columns)):
        return pd.DataFrame(columns=fut_COLS)
    d = d[fut_COLS].copy()
    idx = pd.DatetimeIndex(d.index)
    if intraday:
        if idx.tz is None:
            return pd.DataFrame(columns=fut_COLS)
        d.index = idx.tz_convert('UTC')
        d = d.loc[(d.index + fut_BAR <= fut_utc(t) - pd.Timedelta(seconds=fut_R.lag_seconds)) & (d.index == d.index.floor('15min'))]
    else:
        d.index = idx.tz_localize(None).normalize() if idx.tz is not None else idx.normalize()
        d = d.loc[d.index < pd.Timestamp(fut_utc(t).tz_convert('America/Chicago').date())]
    d = d[~d.index.duplicated(keep='first')].sort_index()
    d = d.replace([np.inf, -np.inf], np.nan).dropna()
    return d.loc[(d[fut_COLS[:4]] > 0).all(axis=1) & (d.volume >= 0) & (d.high >= d[['open', 'close', 'low']].max(axis=1)) & (d.low <= d[['open', 'close', 'high']].min(axis=1))]

def fut_daily_factors(d, t):
    d = fut_clean(d, t, False)
    if len(d) < fut_R.daily_min_bars or (fut_utc(t).tz_convert('America/Chicago').date() - d.index[-1].date()).days > fut_R.max_daily_age:
        return None
    p = d.close
    v = float(d.volume.tail(20).median())
    ret = p.pct_change().dropna()
    vol = float(ret.tail(60).std())
    if v < fut_R.min_daily_volume or not np.isfinite(vol) or vol <= 0:
        return None
    e20 = p.ewm(span=20, adjust=False).mean().iloc[-1]
    e50 = p.ewm(span=50, adjust=False).mean().iloc[-1]
    return dict(daily_date=str(d.index[-1].date()), mom20=float(p.iloc[-1] / p.iloc[-21] - 1), mom60=float(p.iloc[-1] / p.iloc[-61] - 1), persistence=float(ret.tail(60).mean() / vol), trend=float(e20 / e50 - 1), lowvol=-vol, daily_bull=bool(p.iloc[-1] > e20 > e50), median_volume=v)

def fut_group_close(d, n):
    """Full UTC-anchored groups only; exchange breaks are not bridged."""
    g = d.close.groupby(d.index.floor(f'{15 * n}min'))
    last = g.last()
    count = g.count()
    last = last[count == n].copy()
    last.index = last.index + fut_BAR * n
    return last.sort_index()

def fut_rail(d):
    p = d.close
    prev = p.shift()
    tr = pd.concat([d.high - d.low, (d.high - prev).abs(), (d.low - prev).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / 14, adjust=False).mean()
    center = float(p.iloc[0])
    r = center - fut_R.rail_mult * float(atr.iloc[0])
    bull = True
    vals = []
    for px, a in zip(p, atr):
        center += (fut_R.slow + (fut_R.fast - fut_R.slow) * min(1.0, abs(px - center) / max(3 * a, 1e-12))) * (px - center)
        if bull:
            if px < r:
                bull = False
                r = center + fut_R.rail_mult * a
            else:
                r = max(r, center - fut_R.rail_mult * a)
        elif px > r:
            bull = True
            r = center - fut_R.rail_mult * a
        else:
            r = min(r, center + fut_R.rail_mult * a)
        vals.append((center, r, bull))
    f = pd.DataFrame(vals, index=p.index, columns=['center', 'rail', 'bull'])
    f['atr'] = atr
    slope = f.center.diff().ewm(span=5, adjust=False).mean()
    f['entry'] = ((p > f.rail) & f.bull & (slope > 0) & ((p - f.center) / atr.clip(lower=1e-12) <= fut_R.max_extension_atr)).rolling(fut_R.confirm).sum().eq(fut_R.confirm)
    f['exit'] = ((p < f.rail) & ~f.bull & (slope < 0)).rolling(fut_R.confirm).sum().eq(fut_R.confirm)
    return f

def fut_intraday_features(d, t):
    d = fut_clean(d, t, True)
    if d.empty:
        return {'status': 'NO DATA', 'reason': 'No valid timezone-aware completed 15m data'}
    last = d.index[-1] + fut_BAR
    price = float(d.close.iloc[-1])
    base = {'bar': last.isoformat(), 'price': price}
    if fut_utc(t) - last > pd.Timedelta(minutes=fut_R.stale_minutes):
        return dict(base, status='STALE / CLOSED', reason='Latest completed bar too old; no current signal')
    if len(d) < fut_R.warmup:
        return dict(base, status='WARMUP', reason='Insufficient completed bars')
    if not (d.index[-fut_R.confirm:].to_series().diff().iloc[1:] == fut_BAR).all():
        return dict(base, status='WAIT', reason='Recent confirmation window has a gap/session break')
    prev = d.close.shift()
    ar = fut_rail(d)
    prior_atr = ar.atr.shift().clip(lower=1e-12)
    if (((d.open - prev).abs() > 8 * prior_atr) & ((d.open / prev - 1).abs() > 0.02)).tail(26).any():
        return dict(base, status='ROLL / GAP REVIEW', reason='Possible discontinuity; inspect dated contract')
    h = fut_group_close(d, 4)
    q = fut_group_close(d, 16)
    if len(h) < 35 or len(q) < 25:
        return dict(base, status='WARMUP', reason='Insufficient complete 1h/4h blocks')
    if fut_utc(t) - h.index[-1] > pd.Timedelta(hours=2) or fut_utc(t) - q.index[-1] > pd.Timedelta(hours=8):
        return dict(base, status='WAIT', reason='Higher-timeframe bar too old')

    def direction(p):
        a = p.ewm(span=10, adjust=False).mean().iloc[-1]
        b = p.ewm(span=20, adjust=False).mean().iloc[-1]
        return 'Bullish' if p.iloc[-1] > a > b else 'Bearish' if p.iloc[-1] < a < b else 'Mixed'
    hd, qd = (direction(h), direction(q))
    x = ar.iloc[-1]
    if x.entry and hd == qd == 'Bullish':
        status, reason = ('BUY SETUP', 'Confirmed 15m rail + bullish 1h/4h; research only')
    elif x.exit and hd == 'Bearish':
        status, reason = ('EXIT WATCH', 'Confirmed bearish 15m rail + bearish 1h; not an executed sale')
    else:
        status, reason = ('WAIT', 'Multi-timeframe entry/exit conditions not aligned')
    return dict(base, status=status, reason=reason, hour=hd, four_hour=qd, atr=float(x.atr), rail=float(x.rail))

def fut_fetch(symbols, interval, period):
    import yfinance as yf
    out = {}
    symbols = list(symbols)
    for i in range(0, len(symbols), 20):
        batch = symbols[i:i + 20]
        try:
            raw = yf.download(batch, interval=interval, period=period, group_by='ticker', auto_adjust=False, prepost=False, progress=False, threads=4, timeout=20)
            for s in batch:
                try:
                    d = raw[s] if isinstance(raw.columns, pd.MultiIndex) else raw if len(batch) == 1 else None
                    if d is not None:
                        out[s] = d.rename(columns=str.lower)
                except (KeyError, ValueError):
                    continue
        except Exception as exc:
            print('Futures data batch:', str(exc)[:160], flush=True)
        _report_progress(f'Futures {interval}: {min(i + 20, len(symbols))}/{len(symbols)} attempted')
    return out

def fut_build_snapshot(daily, intra, t):
    records = []
    fam = {}
    for s, name, cat, family in fut_PRODUCTS:
        f = fut_daily_factors(daily.get(s), t)
        r = dict(symbol=s, name=name, category=cat, family=family, **fut_intraday_features(intra.get(s), t))
        if f:
            r.update(f)
            fam.setdefault(family, r)
        else:
            r['daily_data'] = 'Unavailable / insufficient / stale'
        records.append(r)
    reps = pd.DataFrame(list(fam.values()))
    scores = {}
    ranks = {}
    if len(reps) >= 10:
        reps['score'] = sum((reps[k].rank(pct=True) * w for k, w in [('mom20', 20), ('mom60', 25), ('persistence', 20), ('trend', 25), ('lowvol', 10)]))
        reps = reps.sort_values(['score', 'symbol'], ascending=[False, True])
        scores = dict(zip(reps.family, reps.score))
        ranks = {f: i + 1 for i, f in enumerate(reps.family)}
    coverage = len(fam) / len(set((x[3] for x in fut_PRODUCTS)))
    enough = coverage >= 0.65 and bool(scores)
    for r in records:
        r['score'] = round(scores[r['family']], 2) if r['family'] in scores else None
        r['rank'] = ranks.get(r['family'])
        r['selected'] = False
        if r['status'] == 'BUY SETUP' and (not enough or not r.get('daily_bull', False) or r['score'] is None or (r['score'] < fut_R.min_score)):
            r['status'] = 'WAIT'
            r['reason'] = 'Daily trend, relative score or universe coverage gate not met'
    snap = {'observed': fut_utc(t).isoformat(), 'coverage': coverage, 'daily_families': len(fam), 'total_families': len(set((x[3] for x in fut_PRODUCTS))), 'total_symbols': len(fut_PRODUCTS), 'records': records, 'coverage_pass': enough}
    fut_select_candidates(snap)
    return snap

def fut_select_candidates(snap):
    selected = []
    seen = set()
    cats = {}
    for r in snap['records']:
        r['selected'] = False
    if snap['coverage_pass']:
        priority = {p[0]: i for i, p in enumerate(fut_PRODUCTS)}
        for r in sorted(snap['records'], key=lambda x: (x['rank'] or 999, priority[x['symbol']])):
            if r['status'] != 'BUY SETUP' or r.get('revision_conflict') or (not r.get('daily_bull')) or (r['score'] is None) or (r['score'] < fut_R.min_score) or (r['family'] in seen) or (cats.get(r['category'], 0) >= fut_R.max_category) or (len(selected) >= fut_R.max_candidates):
                continue
            r['selected'] = True
            selected.append(r['symbol'])
            seen.add(r['family'])
            cats[r['category']] = cats.get(r['category'], 0) + 1
    snap['selected'] = selected

def fut_record_model_trades(c, snap, fresh):
    """Forward-only research ledger, not fills. Reference is the observed closed-bar
    price, not an executable dated contract. Caller owns the snapshot transaction.
    Only newly observed, non-conflicting, fresh decisions may change positions.
    """
    observed = fut_utc(snap['observed'])
    bysym = {r['symbol']: r for r in snap['records']}
    def valid(r):
        if not r or r['symbol'] not in fresh or r.get('revision_conflict'): return False
        try:
            age = observed - fut_utc(r['bar'])
            px = float(r['price'])
            return bool(pd.Timedelta(seconds=fut_R.lag_seconds) <= age <= pd.Timedelta(minutes=fut_R.stale_minutes) and math.isfinite(px) and px > 0)
        except (ValueError, TypeError, KeyError): return False
    actions = {}
    # Existing positions exit only on their own fresh EXIT WATCH signal; WAIT is not SELL.
    for p in rows(c, 'SELECT * FROM model_trades WHERE exit_time IS NULL ORDER BY id'):
        r = bysym.get(p['symbol'])
        if valid(r) and r['status'] == 'EXIT WATCH' and fut_utc(r['bar']) > fut_utc(p['entry_bar']) and observed > fut_utc(p['entry_time']):
            c.execute('UPDATE model_trades SET exit_time=?,exit_bar=?,exit_price=?,exit_reason=? WHERE id=? AND exit_time IS NULL', (observed.isoformat(),r['bar'],float(r['price']),r['reason'],p['id']))
            actions[p['symbol']] = 'SELL'
    held = rows(c, 'SELECT * FROM model_trades WHERE exit_time IS NULL')
    families = {p['family'] for p in held}
    cats = {}
    for p in held: cats[p['category']] = cats.get(p['category'],0)+1
    # Do not replace an exited family with its micro/standard twin on the same scan.
    exited = {bysym[s]['family'] for s,a in actions.items() if a=='SELL'}
    if snap.get('coverage_pass'):
        for sym in snap.get('selected',[]):
            r = bysym.get(sym)
            if not valid(r) or r['status'] != 'BUY SETUP' or r['family'] in families|exited or len(families)>=fut_R.max_candidates or cats.get(r['category'],0)>=fut_R.max_category: continue
            c.execute('INSERT INTO model_trades(symbol,family,category,entry_time,entry_bar,entry_price,entry_reason,rule) VALUES(?,?,?,?,?,?,?,?)', (sym,r['family'],r['category'],observed.isoformat(),r['bar'],float(r['price']),r['reason'],fut_RULE_ID))
            families.add(r['family']); cats[r['category']]=cats.get(r['category'],0)+1; actions[sym]='BUY'
    active = {p['symbol'] for p in rows(c,'SELECT symbol FROM model_trades WHERE exit_time IS NULL')}
    for r in snap['records']:
        r['model_action']=actions.get(r['symbol'],'HOLD' if r['symbol'] in active else 'WAIT')
    snap['model_actions']=actions

def fut_store_snapshot(c, snap):
    c.execute('BEGIN IMMEDIATE')
    try:
        fresh = set()
        for r in snap['records']:
            if 'bar' not in r or r['status'] in ('STALE / CLOSED', 'NO DATA', 'WARMUP'):
                continue
            prior = c.execute('SELECT status,detail FROM signals WHERE symbol=? AND bar=? AND rule=?', (r['symbol'], r['bar'], fut_RULE_ID)).fetchone()
            if prior:
                if r['status'] != prior['status']:
                    r['recomputed_status'] = r['status']
                    r['status'] = prior['status']
                    r['reason'] = prior['detail'] + ' | First observed decision; revised data did not overwrite it'
                    r['revision_conflict'] = True
            else:
                last = c.execute('SELECT max(bar) FROM signals WHERE symbol=? AND rule=?',(r['symbol'],fut_RULE_ID)).fetchone()[0]
                if last is None or fut_utc(r['bar']) > fut_utc(last): fresh.add(r['symbol'])
                c.execute('INSERT INTO signals VALUES(?,?,?,?,?,?)', (r['symbol'], r['bar'], fut_RULE_ID, snap['observed'], r['status'], r['reason']))
        fut_select_candidates(snap)
        for r in snap['records']:
            if r.get('revision_conflict') and r['selected']:
                r['selected'] = False
                snap['selected'].remove(r['symbol'])
        fut_record_model_trades(c, snap, fresh)
        c.execute('INSERT INTO snapshots(observed,payload) VALUES(?,?)', (snap['observed'], json.dumps(snap, allow_nan=False)))
        c.execute('COMMIT')
    except BaseException:
        c.execute('ROLLBACK')
        raise

def fut_scan(c):
    syms = [x[0] for x in fut_PRODUCTS]
    daily = fut_fetch(syms, '1d', '1y')
    intra = fut_fetch(syms, '15m', '50d')
    now = fut_utc()
    snap = fut_build_snapshot(daily, intra, now)
    fut_store_snapshot(c, snap)
    print(f"Futures scan: {snap['daily_families']}/{snap['total_families']} families; {len(snap['selected'])} qualified research candidates", flush=True)
    return snap

# ===== Browser-only orchestration; no Streamlit calls from scan threads =====
import threading

_progress_local = threading.local()

def _report_progress(message):
    callback = getattr(_progress_local, 'callback', None)
    if callback:
        callback(str(message))

def stock_window(t):
    t = utc(t); s = session(t); bar = latest_bar(t)
    return bool(s and bar is not None and t <= s[2] + pd.Timedelta(minutes=5)
                and t - (bar + BAR) <= pd.Timedelta(minutes=R.bar_age_minutes))

def last_regular_bar(t):
    """Latest completed regular-session bar, including weekends and holidays."""
    t = utc(t); bar = latest_bar(t)
    if bar is not None:
        return bar
    day = pd.Timestamp(t.tz_convert('America/New_York').date())
    day = CAL.previous_session(day) if CAL.is_session(day) else CAL.date_to_session(day, direction='previous')
    return CAL.session_close(day) - BAR

def _archived_frame(c, symbol):
    a = pd.read_sql_query('SELECT ts,o,h,l,c,v FROM bars WHERE symbol=? ORDER BY ts', c, params=(symbol,))
    if a.empty:
        return pd.DataFrame(columns=['open','high','low','close','volume'])
    a.index = pd.to_datetime(a.pop('ts'), utc=True)
    return a.rename(columns=dict(o='open', h='high', l='low', c='close', v='volume'))

def stock_preview(c, t, fetch_missing=False):
    """Read-only technical preview. Never creates, queues or fills an order.
    Closed-market previews use last completed regular-session data and are labeled historical.
    """
    target = str(previous_complete_day(t).date())
    meta = c.execute('SELECT * FROM rank_meta WHERE day=?', (target,)).fetchone()
    if meta is None:
        raise RuntimeError('No current daily ranking. Check the data coverage error; no substitute universe is used.')
    ranked = rows(c, 'SELECT * FROM ranks WHERE day=? AND trend=1 AND score>=? ORDER BY rank LIMIT ?', (target,R.min_score,R.finalists))
    expected = last_regular_bar(t)
    symbols = {x['symbol'] for x in ranked} | {'SPY'}
    frames = {s:_archived_frame(c,s) for s in symbols}
    missing = [s for s,d in frames.items() if len(d)<R.warmup or d.index[-1]!=expected]
    if missing and fetch_missing:
        _report_progress('Checking latest completed intraday bars (research only)')
        for s,d in fetch(missing,'15m','50d').items():
            try: frames[s] = clean_intraday(d,t)
            except (ValueError,TypeError): continue
    features = {}
    for s,d in frames.items():
        if len(d) and d.index[-1] == expected:
            features[s] = assess(d)
    bench=features.get('SPY')
    market_ok=bool(meta['regime'] and bench and bench['hour'] and bench['four'])
    current=stock_window(t)
    records=[]
    for x in ranked:
        s=x['symbol']; f=features.get(s); record={'Rank':x['rank'],'Ticker':s,'Score':round(x['score'],2),'Price':None,'Daily':'Bullish','1H':'Unknown','4H':'Unknown','Research signal':'WAIT','Reason':'Insufficient or stale intraday data'}
        if f:
            record.update({'Price':round(f['price'],4),'1H':'Bullish' if f['hour'] else 'Not bullish','4H':'Bullish' if f['four'] else 'Not bullish','Rail':round(f['rail'],4),'ATR':round(f['atr'],4)})
            if f['entry'] and f['hour'] and f['four'] and market_ok:
                record.update({'Research signal':'BUY SETUP','Reason':'Daily rank, market regime and multi-timeframe rail confirmed; execution risk checks still required'})
            elif f['exit'] and not f['hour']:
                record.update({'Research signal':'EXIT WATCH','Reason':'Bearish rail and weak 1H; only an existing position can be sold'})
            else:
                record['Reason']='Market regime not confirmed' if not market_ok else 'Multi-timeframe entry confirmation not met'
        records.append(record)
    # No technical setup constitutes an executed trade. Record separate preview history.
    snapshot={'observed':iso(utc()),'bar':iso(expected+BAR),'day':target,'current':current,'market_ok':market_ok,'records':records,'selected':[r['Ticker'] for r in records if r['Research signal']=='BUY SETUP'][:R.max_positions]}
    c.execute('CREATE TABLE IF NOT EXISTS web_stock_preview(id INTEGER PRIMARY KEY AUTOINCREMENT,payload TEXT NOT NULL)')
    c.execute('INSERT INTO web_stock_preview(payload) VALUES(?)',(json.dumps(snapshot,allow_nan=False),))
    return snapshot

def browser_stock_scan(path=DB_PATH):
    c=db(path)
    try:
        now=utc(); active=stock_window(now)
        _report_progress('Checking stock universe and daily ranking')
        if active:
            result=cycle(c)
            # Even while entries are paused, cycle evaluates current data and protective exits.
            _report_progress(result)
        else:
            ensure_ranks(c,now)
            result='Stock market outside its decision window; research scan only, no orders processed'
        _report_progress('Preparing ranked technical setups')
        now=utc()
        try: snap=stock_preview(c,now,fetch_missing=not active)
        except RuntimeError as exc:
            return f'{result}. DATA WARNING: {exc}'
        return f"{result}. {len(snap['selected'])} technical setups at observation time (not orders)."
    finally:
        c.close()

def browser_futures_scan(path=fut_DB):
    c=fut_db(path)
    try:
        _report_progress('Scanning metals, energy, indexes, crypto, agriculture, currencies and rates')
        snap=fut_scan(c)
        return f"{snap['daily_families']}/{snap['total_families']} underlying markets covered; {len(snap['selected'])} qualified research setups."
    finally:
        c.close()

# ===== Independent, forward-only intraday futures research =====
@dataclasses.dataclass(frozen=True)
class FastFuturesRules:
    version: str = 'PINEHURST-FUTURES-INTRADAY-1.0'
    bar_minutes: int = 5
    confirmation: int = 2
    min_history: int = 100
    observation_lag_seconds: int = 45
    max_age_minutes: int = 7
    max_positions: int = 5
    max_category: int = 2
    min_target_pct: float = .004
    min_stop_pct: float = .0025
    stop_atr: float = 1.0
    reward_risk: float = 1.6
    max_extension_atr: float = 2.0
    max_hold_minutes: int = 60
    min_normal_hold_minutes: int = 10
    cooldown_minutes: int = 10
    round_trip_cost_bps: float = 10.0

FAST = FastFuturesRules()
FAST_ID = hashlib.sha256(json.dumps([dataclasses.asdict(FAST),fut_PRODUCTS],sort_keys=True).encode()).hexdigest()[:16]
FAST_DB = Path(os.getenv('PINEHURST_INTRADAY_FUTURES_DB',str(Path.home()/'.pinehurst_autotrader'/'futures_intraday_v1.sqlite3'))).expanduser()
FAST_BAR = pd.Timedelta(minutes=5)

def fast_db(path=FAST_DB, rule_id=FAST_ID):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    c=sqlite3.connect(path,timeout=30,isolation_level=None); c.row_factory=sqlite3.Row
    c.execute('PRAGMA journal_mode=WAL'); c.execute('PRAGMA busy_timeout=30000')
    c.executescript('''CREATE TABLE IF NOT EXISTS meta(k TEXT PRIMARY KEY,v TEXT);
    CREATE TABLE IF NOT EXISTS snapshots(id INTEGER PRIMARY KEY,observed TEXT NOT NULL,payload TEXT NOT NULL);
    CREATE TABLE IF NOT EXISTS decisions(symbol TEXT,bar TEXT,observed TEXT,action TEXT,reason TEXT,PRIMARY KEY(symbol,bar));
    CREATE TABLE IF NOT EXISTS trades(id INTEGER PRIMARY KEY,symbol TEXT NOT NULL,family TEXT NOT NULL,category TEXT NOT NULL,entry_time TEXT NOT NULL,entry_bar TEXT NOT NULL,entry_price REAL NOT NULL,stop REAL NOT NULL,target REAL NOT NULL,entry_reason TEXT NOT NULL,exit_time TEXT,exit_bar TEXT,exit_price REAL,exit_reason TEXT,UNIQUE(symbol,entry_bar));
    CREATE UNIQUE INDEX IF NOT EXISTS one_open_family ON trades(family) WHERE exit_time IS NULL;''')
    c.execute('INSERT OR IGNORE INTO meta VALUES (?,?)',('rule',rule_id))
    if c.execute("SELECT v FROM meta WHERE k='rule'").fetchone()[0]!=rule_id:
        c.close(); raise RuntimeError('Intraday strategy changed; use a new database to preserve the old ledger.')
    return c

def fast_clean(d,t):
    if d is None or d.empty or not set(fut_COLS).issubset(d.columns): return pd.DataFrame(columns=fut_COLS)
    d=d[fut_COLS].copy(); idx=pd.DatetimeIndex(d.index)
    if idx.tz is None: return pd.DataFrame(columns=fut_COLS)
    d.index=idx.tz_convert('UTC'); d=d.loc[(d.index+FAST_BAR<=utc(t)-pd.Timedelta(seconds=FAST.observation_lag_seconds))&(d.index==d.index.floor('5min'))]
    d=d[~d.index.duplicated(keep='first')].sort_index().replace([np.inf,-np.inf],np.nan).dropna()
    return d.loc[(d[fut_COLS[:4]]>0).all(axis=1)&(d.volume>=0)&(d.high>=d[['open','close','low']].max(axis=1))&(d.low<=d[['open','close','high']].min(axis=1))]

def fast_features(raw,t,spot=False):
    d=fast_clean(raw,t)
    if d.empty: return dict(status='NO DATA',reason='No completed 5-minute data',fresh=False)
    end=d.index[-1]+FAST_BAR; p=d.close; px=float(p.iloc[-1]); base=dict(bar=end.isoformat(),price=px,fresh=False)
    if utc(t)-end>pd.Timedelta(minutes=FAST.max_age_minutes): return dict(base,status='STALE / CLOSED',reason='No fresh 5-minute candle; exchange closed or feed delayed')
    if spot:
        if float(d.volume.iloc[-1])<=0: return dict(base,status='WAIT',reason='No traded volume in latest completed candle')
        base['fresh']=True  # spot protective exits need a fresh price, not a new entry setup
    if len(d)<FAST.min_history: return dict(base,status='WARMUP',reason='Insufficient completed 5-minute history')
    tr=pd.concat([d.high-d.low,(d.high-p.shift()).abs(),(d.low-p.shift()).abs()],axis=1).max(axis=1)
    atr=tr.ewm(alpha=1/14,adjust=False).mean(); a=float(atr.iloc[-1])
    if not math.isfinite(a) or a<=0: return dict(base,status='WAIT',reason='Invalid volatility estimate')
    if (((d.open-p.shift()).abs()>8*atr.shift())&((d.open/p.shift()-1).abs()>.02)).tail(12).any():
        return dict(base,status='REVIEW',reason='Large price gap; no new entry' if spot else 'Possible contract roll or large gap; no reference execution')
    base.update(fresh=True,atr=a)
    e9=p.ewm(span=9,adjust=False).mean(); e21=p.ewm(span=21,adjust=False).mean()
    weak=bool(((p<e9)&(e9.diff()<0)).tail(2).all())
    base['weak']=weak
    if not (d.index[-6:].to_series().diff().iloc[1:]==FAST_BAR).all():
        return dict(base,status='WAIT',reason='Recent candles have a gap; no new entry')
    grouped=p.groupby(p.index.floor('15min')); h=grouped.last()[grouped.count()==3]; h.index=h.index+pd.Timedelta(minutes=15)
    if len(h)<30 or utc(t)-h.index[-1]>pd.Timedelta(minutes=25): return dict(base,status='WAIT',reason='15-minute trend unavailable')
    trend=bool(h.iloc[-1]>h.ewm(span=8,adjust=False).mean().iloc[-1]>h.ewm(span=21,adjust=False).mean().iloc[-1])
    rising=bool(((p>e9)&(e9>e21)&(e9.diff()>0)).tail(FAST.confirmation).all())
    ext=float((p.iloc[-1]-e9.iloc[-1])/a)
    stop_dist=max(FAST.min_stop_pct*px,FAST.stop_atr*a)
    target_dist=max(FAST.min_target_pct*px,FAST.reward_risk*stop_dist)
    score=round(float((p.iloc[-1]-p.iloc[-4])/a+(e9.iloc[-1]-e21.iloc[-1])/a-max(ext,0)*.25),4)
    base.update(score=score,stop=px-stop_dist,target=px+target_dist)
    if not trend: return dict(base,status='WAIT',reason='15-minute direction not bullish')
    if not rising: return dict(base,status='WAIT',reason='Two 5-minute trend confirmations not met')
    if ext>FAST.max_extension_atr: return dict(base,status='WAIT',reason='Price extended; wait for a better entry')
    if target_dist/px<=FAST.round_trip_cost_bps/10000: return dict(base,status='WAIT',reason='Target too small for cost assumption')
    return dict(base,status='SETUP',reason='Bullish 15m trend and two rising 5m candles')

def fast_record(c,snap,entry_allowed=True,force_exit=False,category_cap=None):
    # One transaction, monotonic decision bars. Do not synthesize historical trades.
    now=utc(snap['observed']); bysym={r['symbol']:r for r in snap['records']}; fresh=set(); actions={}; reasons={}
    c.execute('BEGIN IMMEDIATE')
    try:
        for r in snap['records']:
            s=r['symbol']
            if not r.get('fresh') or 'bar' not in r: continue
            age=now-utc(r['bar'])
            if not (pd.Timedelta(seconds=FAST.observation_lag_seconds)<=age<=pd.Timedelta(minutes=FAST.max_age_minutes)): continue
            last=c.execute('SELECT max(bar) FROM decisions WHERE symbol=?',(s,)).fetchone()[0]
            if last is None or utc(r['bar'])>utc(last): fresh.add(s)
        exited=set()
        for p in rows(c,'SELECT * FROM trades WHERE exit_time IS NULL ORDER BY id'):
            s=p['symbol']; r=bysym.get(s)
            if s not in fresh or utc(r['bar'])<=utc(p['entry_bar']): continue
            price=r['price']; age=(utc(r['bar'])-utc(p['entry_bar'])).total_seconds()/60
            reason=None
            if price<=p['stop']: reason='Protective stop (observed close)'
            elif price>=p['target']: reason='Profit target reached (observed close)'
            elif force_exit: reason='Stock session closing / prior-session position (observed close)'
            elif age>=FAST.max_hold_minutes: reason='Time exit: 60-minute holding limit reached'
            elif age>=FAST.min_normal_hold_minutes and r.get('weak'): reason='Short-term trend weakened'
            if reason:
                c.execute('UPDATE trades SET exit_time=?,exit_bar=?,exit_price=?,exit_reason=? WHERE id=? AND exit_time IS NULL',(now.isoformat(),r['bar'],price,reason,p['id']))
                actions[s]='SELL'; reasons[s]=reason; exited.add(p['family'])
        held=rows(c,'SELECT * FROM trades WHERE exit_time IS NULL'); families={p['family'] for p in held}; cats={}
        for p in held: cats[p['category']]=cats.get(p['category'],0)+1
        ranked=sorted((r for r in snap['records'] if entry_allowed and r['symbol'] in fresh and r['status']=='SETUP'),key=lambda r:(-r['score'],r['symbol']))
        for r in ranked:
            s=r['symbol']; family=r['family']; cat=r['category']
            if family in families|exited: reasons.setdefault(s,'Market already held or exited this scan'); continue
            if len(families)>=FAST.max_positions or cats.get(cat,0)>=(FAST.max_category if category_cap is None else category_cap): reasons[s]='Position or category limit reached'; continue
            prev=c.execute('SELECT max(exit_bar) FROM trades WHERE family=?',(family,)).fetchone()[0]
            if prev and utc(r['bar'])-utc(prev)<pd.Timedelta(minutes=FAST.cooldown_minutes): reasons[s]='10-minute cooldown'; continue
            c.execute('INSERT INTO trades(symbol,family,category,entry_time,entry_bar,entry_price,stop,target,entry_reason) VALUES(?,?,?,?,?,?,?,?,?)',(s,family,cat,now.isoformat(),r['bar'],r['price'],r['stop'],r['target'],r['reason']))
            actions[s]='BUY'; reasons[s]=r['reason']; families.add(family); cats[cat]=cats.get(cat,0)+1
        active={p['symbol'] for p in rows(c,'SELECT symbol FROM trades WHERE exit_time IS NULL')}
        for r in snap['records']:
            s=r['symbol']; action=actions.get(s,'HOLD' if s in active else 'WAIT'); reason=reasons.get(s,r['reason'])
            if s in fresh:
                c.execute('INSERT INTO decisions VALUES(?,?,?,?,?)',(s,r['bar'],now.isoformat(),action,reason))
            elif r.get('fresh'):
                reason='No newly completed bar; previous decision preserved'
            r['action']=action; r['reason']=reason
        snap['actions']=actions
        c.execute('INSERT INTO snapshots(observed,payload) VALUES(?,?)',(now.isoformat(),json.dumps(snap,allow_nan=False)))
        c.execute('COMMIT')
    except BaseException:
        c.execute('ROLLBACK'); raise

def browser_fast_scan(path=FAST_DB):
    c=fast_db(path)
    try:
        _report_progress('Checking active futures markets with 5-minute candles')
        syms=[p[0] for p in fut_PRODUCTS]; data=fut_fetch(syms,'5m','5d'); now=utc()
        records=[feed_record(s,n,cat,f,data.get(s),now,'Yahoo continuous futures') for s,n,cat,f in fut_PRODUCTS]
        snap=dict(observed=now.isoformat(),records=records); fast_record(c,snap)
        return fast_summary(snap)
    finally: c.close()

def diagnostic_counts(data):
    from collections import Counter
    reasons=Counter(str(r.get('reason') or 'No reason returned') for r in data if r.get('action')!='BUY')
    return dict(feed=sum(bool(r.get('feed_fresh',r.get('fresh'))) for r in data),usable=sum(bool(r.get('fresh')) for r in data),setups=sum(r.get('status')=='SETUP' for r in data),buys=sum(r.get('action')=='BUY' for r in data),reasons=[dict(reason=k,count=v) for k,v in reasons.most_common()])


def replay_fast(raw, symbol, now, spot=False, hours=12):
    """Single-market historical replay of the exact intraday strategy.
    Hypothetical timely observation of historical closes; no live DB writes or orders.
    """
    d=fast_clean(raw,now)
    if len(d)<FAST.min_history: raise ValueError('Not enough completed historical candles for replay')
    c=fast_db(':memory:')
    try:
        cutoff=d.index[-1]+FAST_BAR-pd.Timedelta(hours=hours)
        counts={}; setups=0; bars=0
        for i,start in enumerate(d.index):
            end=start+FAST_BAR
            # Exclude any bar whose hypothetical observation time has not occurred.
            t=end+pd.Timedelta(seconds=60)
            if end<cutoff or t>utc(now) or i+1<FAST.min_history: continue
            r=feed_record(symbol,symbol,'Replay',symbol,d.iloc[:i+1],t,'Historical replay',spot=spot)
            setups+=int(r.get('status')=='SETUP'); bars+=1
            snap=dict(observed=iso(t),records=[r]); fast_record(c,snap)
            reason=r.get('reason',''); counts[reason]=counts.get(reason,0)+1
        trades=rows(c,'SELECT * FROM trades ORDER BY id')
        for r in trades:
            r['status']='CLOSED' if r['exit_time'] else 'OPEN AT REPLAY END'
            r['net']=round((r['exit_price']/r['entry_price']-1)*100-FAST.round_trip_cost_bps/100,4) if r['exit_time'] else None
        return dict(bars=bars,setups=setups,trades=trades,counts=[dict(reason=k,count=v) for k,v in sorted(counts.items(),key=lambda x:-x[1])],start=iso(cutoff),end=iso(d.index[-1]+FAST_BAR))
    finally: c.close()


def show_replay(st,spot,prefix):
    with st.expander('Test strategy on recent historical candles (separate replay)'):
        st.caption('Uses existing fixed rules and recent completed market candles, one market at a time. Historical close-price references, not live fills or a portfolio backtest. Never changes the live ledger.')
        options=[x[0] for x in CRYPTO_PAIRS] if spot else [x[0] for x in fut_PRODUCTS]
        symbol=st.selectbox('Replay market',options,key=prefix+'_replay_symbol')
        if st.button('Run 12-hour replay',key=prefix+'_replay_run'):
            try:
                with st.spinner('Downloading and replaying historical candles…'):
                    raw=kraken_fetch(next(x[2] for x in CRYPTO_PAIRS if x[0]==symbol)) if spot else fut_fetch([symbol],'5m','5d').get(symbol)
                    result=replay_fast(raw,symbol,utc(),spot=spot)
                    st.session_state[prefix+'_replay_result']=(symbol,result)
            except Exception as e: st.error('Replay unavailable: '+str(e))
        saved=st.session_state.get(prefix+'_replay_result')
        if saved and saved[0]==symbol:
            r=saved[1]; st.caption(f"Historical window: {ct_display(r['start'])} – {ct_display(r['end'])}")
            a,b,d=st.columns(3); a.metric('Bars tested',r['bars']); b.metric('Entry setups',r['setups']); d.metric('Historical reference buys',len(r['trades']))
            _table(st,r['trades'],mapping={'symbol':'Ticker','status':'Status','entry_time':'Buy Time (CT)','entry_price':'Buy Price','exit_time':'Sell Time (CT)','exit_price':'Sell Price','net':'Estimated Net Price Return (%)','exit_reason':'Exit Reason'},time_columns=('entry_time','exit_time'))
            _table(st,r['counts'],mapping={'reason':'Decision reason','count':'Bars'})


def show_fast_futures(st,path,spot=False,ib_live=False,stock_fast=False):
    c=fast_db(path,STOCK_FAST_ID if stock_fast else IB_ID if ib_live else CRYPTO_ID if spot else FAST_ID)
    prefix='stock_fast' if stock_fast else 'ibkr' if ib_live else 'crypto' if spot else 'fast'
    try:
        st.caption(('US stocks intraday • Yahoo data • no SPY regime gate • separate reference ledger' if stock_fast else 'IBKR streaming dated futures • real-time entitlement required' if ib_live else 'Kraken spot crypto (USD), not futures • 24/7 subject to feed availability' if spot else 'Yahoo continuous futures • Delayed feed may block entries')+' • 5-minute candles • Long only • Fixed rules • Reference trades, not IBKR orders')
        ts=rows(c,'SELECT * FROM trades ORDER BY id DESC'); closed=[r for r in ts if r['exit_time']]; opened=[r for r in ts if not r['exit_time']]
        a,b,d=st.columns(3); a.metric('Open positions',len(opened)); b.metric('Closed trades',len(closed)); d.metric('Net winning trades',f"{sum((r['exit_price']/r['entry_price']-1)>FAST.round_trip_cost_bps/10000 for r in closed)/len(closed):.0%}" if closed else '—')
        st.subheader('BUY / SELL Trade Ledger')
        for r in ts:
            r['status']='CLOSED' if r['exit_time'] else 'OPEN'; r['gross']=round((r['exit_price']/r['entry_price']-1)*100,4) if r['exit_time'] else None; r['net']=round(r['gross']-FAST.round_trip_cost_bps/100,4) if r['gross'] is not None else None
        mapping={'symbol':'Ticker','status':'Status','entry_time':'Buy Date & Time (CT)','entry_price':'Buy Price','target':'Target Price','stop':'Stop Reference','exit_time':'Sell Date & Time (CT)','exit_price':'Sell Price','gross':'Price Return (%)','net':'Estimated Net (%)','exit_reason':'Exit Reason'}
        ledger=_table(st,ts,mapping=mapping,time_columns=('entry_time','exit_time'))
        if not ledger.empty: st.download_button('Download trade ledger',ledger.to_csv(index=False),('stock_intraday_reference_ledger_CT.csv' if stock_fast else 'ibkr_futures_reference_ledger_CT.csv' if ib_live else 'crypto_spot_ledger_CT.csv' if spot else 'intraday_futures_ledger_CT.csv'),key=prefix+'_ledger_dl')
        st.caption('Prices are observed completed-candle references, not executable fills. Net % subtracts an illustrative 0.10% round-trip cost (actual fees/spreads can be higher); no funded account P&L. Stops/targets are checked only on fresh scans; gaps can exceed stops and delays can exceed the holding limit.')
        row=c.execute('SELECT payload FROM snapshots ORDER BY id DESC LIMIT 1').fetchone()
        if not row:
            st.info('Click Start Scan. New positions require a fresh qualified setup.')
            if not ib_live and not stock_fast: show_replay(st,spot,prefix)
            return
        snap=json.loads(row[0]); data=snap['records'];
        if stock_fast: st.caption(snap.get('source','')); st.caption('Regular US market hours only. Up to five simultaneous reference positions; not a funded portfolio simulation. No SPY market-wide entry gate or portfolio-level sector sizing. New entries from 30 minutes after open until one hour before close.')
        active=[r for r in data if r.get('fresh')]; candidates=sorted([r for r in active if r['status']=='SETUP'],key=lambda r:-r['score'])[:10]
        st.caption('Last scan: '+ct_display(snap['observed'])+f' | {sum(r.get("feed_fresh",r.get("fresh",False)) for r in data)}/{len(data)} symbols with fresh prices')
        if spot: st.caption('Public Kraken spot feed; polls about once per minute while this page is active. No live CME futures prices or orders.')
        if not any(r.get('feed_fresh',r.get('fresh',False)) for r in data):
            st.warning('No usable fresh prices. Entries are blocked; this does not mean the market has no opportunities. '+('Check public exchange connectivity and feed errors below.' if spot else 'Check US regular-session hours and Yahoo feed freshness.' if stock_fast else 'Check Gateway login, data permissions, live tick age and market hours.' if ib_live else 'Yahoo may be delayed or the exchange closed. Use Crypto Intraday for separate spot research; futures require a timely futures feed.'))
        if utc()-utc(snap['observed'])>pd.Timedelta(minutes=FAST.max_age_minutes): st.warning('Scan is stale. Re-scan for current signals.')
        st.subheader('Why trades are or are not opening')
        counts=diagnostic_counts(data)
        g1,g2,g3,g4=st.columns(4)
        g1.metric('Fresh feed',counts['feed']); g2.metric('Usable prices',counts['usable']); g3.metric('Qualified setups',counts['setups']); g4.metric('New BUYs',counts['buys'])
        with st.expander('All rejection reasons',expanded=not counts['buys'] and not counts['setups']):
            _table(st,counts['reasons'],mapping={'reason':'Reason','count':'Markets'})
        st.subheader('Top intraday opportunities')
        cols={'symbol':'Ticker','name':'Market','price':'Price','bar':'Candle Closed (CT)','age_minutes':'Feed Age (min)','feed_status':'Data Status','action':'Action','reason':'Reason'}
        if ib_live: cols.update(contract='Contract',expiry='Expiration',live_last='Live Last',quote_age_seconds='Live Tick Age (sec)')
        if candidates: _table(st,candidates,mapping=cols,time_columns=('bar',))
        else: st.info('No qualified entry on this scan. The model does not force trades.')
        st.subheader('Market signals')
        cat='All' if stock_fast else st.selectbox('Category',['All']+sorted({r['category'] for r in data}),key=prefix+'_cat')
        _table(st,[r for r in data if cat=='All' or r['category']==cat],mapping=cols,time_columns=('bar',))
        if not ib_live and not stock_fast: show_replay(st,spot,prefix)
        with st.expander('Fixed intraday rules'): st.json(dataclasses.asdict(FAST))
    finally: c.close()


# ===== Public exchange crypto spot feed (separate ledger, not futures) =====
CRYPTO_PAIRS = (
    ('BTC/USD','Bitcoin','XBTUSD'), ('ETH/USD','Ethereum','ETHUSD'),
    ('SOL/USD','Solana','SOLUSD'), ('XRP/USD','XRP','XRPUSD'),
    ('ADA/USD','Cardano','ADAUSD'), ('DOGE/USD','Dogecoin','DOGEUSD'),
    ('AVAX/USD','Avalanche','AVAXUSD'), ('LINK/USD','Chainlink','LINKUSD'),
    ('LTC/USD','Litecoin','LTCUSD'), ('BCH/USD','Bitcoin Cash','BCHUSD'),
)
CRYPTO_ID = hashlib.sha256(json.dumps(['KRAKEN-SPOT-INTRADAY-1.0',dataclasses.asdict(FAST),CRYPTO_PAIRS],sort_keys=True).encode()).hexdigest()[:16]
CRYPTO_DB = Path(os.getenv('PINEHURST_CRYPTO_SPOT_DB',str(Path.home()/'.pinehurst_autotrader'/'crypto_spot_v1.sqlite3'))).expanduser()

def kraken_parse(payload):
    # Kraken always includes the current, uncommitted interval as its final row.
    if not isinstance(payload,dict): raise ValueError('Invalid exchange response')
    if payload.get('error'): raise ValueError('; '.join(map(str,payload['error'])))
    result=payload.get('result',{})
    keys=[k for k in result if k!='last']
    if len(keys)!=1: raise ValueError('Expected one exchange market')
    raw=result[keys[0]]
    if len(raw)<2: raise ValueError('No committed candles')
    frame=pd.DataFrame(raw[:-1],columns=['timestamp','open','high','low','close','vwap','volume','count'])
    frame.index=pd.to_datetime(pd.to_numeric(frame['timestamp'],errors='raise'),unit='s',utc=True)
    return frame[fut_COLS].apply(pd.to_numeric,errors='coerce').sort_index()

def kraken_fetch(pair):
    from urllib.parse import urlencode
    url='https://api.kraken.com/0/public/OHLC?'+urlencode({'pair':pair,'interval':5})
    req=urllib.request.Request(url,headers={'User-Agent':'Pinehurst-Research/1.0','Accept':'application/json','Cache-Control':'no-cache'})
    with urllib.request.urlopen(req,timeout=7) as response:
        return kraken_parse(json.load(response))

def feed_record(symbol,name,cat,family,raw,now,source,spot=False,error=None):
    record=dict(symbol=symbol,name=name,category=cat,family=family,source=source)
    if error:
        return dict(record,status='NO DATA',reason='Feed error: '+str(error)[:180],fresh=False,feed_fresh=False,feed_status='ERROR',age_minutes=None)
    try: f=fast_features(raw,now,spot=spot)
    except Exception as exc:
        return dict(record,status='NO DATA',reason=f'Invalid candle data: {type(exc).__name__}: {str(exc)[:160]}',fresh=False,feed_fresh=False,feed_status='ERROR',age_minutes=None)
    age=(utc(now)-utc(f['bar'])).total_seconds()/60 if f.get('bar') else None
    fresh=age is not None and FAST.observation_lag_seconds/60<=age<=FAST.max_age_minutes
    return dict(record,**f,feed_fresh=fresh,age_minutes=round(age,2) if age is not None else None,feed_status='FRESH' if fresh else 'DELAYED / CLOSED' if age is not None else 'NO DATA')

def fast_summary(snap):
    records=snap['records']; count=sum(bool(r.get('feed_fresh',r.get('fresh'))) for r in records)
    actions=list(snap['actions'].values())
    return f"{count}/{len(records)} fresh prices | {sum(r['status']=='SETUP' for r in records)} setups | {actions.count('BUY')} buys | {actions.count('SELL')} sells"+(' | DATA UNAVAILABLE — no fresh market prices' if not count else '')

def browser_crypto_scan(path=CRYPTO_DB):
    # Bounded parallel public requests; no private account or trading API.
    from concurrent.futures import ThreadPoolExecutor, as_completed
    c=fast_db(path,CRYPTO_ID)
    try:
        records=[]; data={}; errors={}
        with ThreadPoolExecutor(max_workers=4) as pool:
            jobs={pool.submit(kraken_fetch,pair):symbol for symbol,name,pair in CRYPTO_PAIRS}
            for i,job in enumerate(as_completed(jobs),1):
                symbol=jobs[job]
                try: data[symbol]=job.result()
                except Exception as exc: errors[symbol]=f'{type(exc).__name__}: {exc}'
                _report_progress(f'Kraken public spot feed: {i}/{len(jobs)} completed — {symbol}')
        now=utc()
        for symbol,name,pair in CRYPTO_PAIRS:
            records.append(feed_record(symbol,name,'Crypto spot',symbol,data.get(symbol),now,'Kraken spot',spot=True,error=errors.get(symbol)))
        snap=dict(observed=now.isoformat(),records=records,source='Kraken spot OHLC'); fast_record(c,snap)
        return fast_summary(snap)
    finally: c.close()

# ===== IBKR streaming futures (separate contract-specific research ledger) =====
# No order methods are invoked. Keep Gateway read-only and on loopback.
import asyncio
IB_MODE='Futures Intraday (IBKR Live)'
IB_PRODUCTS=(
    ('ES','CME','E-mini S&P 500','Equity indexes','sp500'),
    ('NQ','CME','E-mini Nasdaq 100','Equity indexes','nasdaq'),
    ('YM','CBOT','E-mini Dow','Equity indexes','dow'),
    ('RTY','CME','E-mini Russell 2000','Equity indexes','russell'),
    ('GC','COMEX','Gold','Metals','gold'),
    ('SI','COMEX','Silver','Metals','silver'),
    ('HG','COMEX','Copper','Metals','copper'),
    ('CL','NYMEX','WTI Crude Oil','Energy','wti'),
    ('NG','NYMEX','Natural Gas','Energy','natgas'),
    ('BTC','CME','Bitcoin Futures','Crypto','bitcoin'),
    ('ETH','CME','Ether Futures','Crypto','ether'),
    ('ZC','CBOT','Corn','Agriculture','corn'),
    ('ZW','CBOT','Wheat','Agriculture','wheat'),
    ('ZS','CBOT','Soybeans','Agriculture','soybeans'),
    ('6E','CME','Euro FX','Currencies','eur'),
    ('6J','CME','Japanese Yen','Currencies','jpy'),
    ('ZN','CBOT','10-Year Treasury','Interest rates','10y'),
    ('ZB','CBOT','30-Year Treasury Bond','Interest rates','30y'),
)
IB_ID=hashlib.sha256(json.dumps(['IBKR-DATED-FUTURES-v1',dataclasses.asdict(FAST),IB_PRODUCTS],sort_keys=True).encode()).hexdigest()[:16]
IB_DB=Path(os.getenv('PINEHURST_IBKR_FUTURES_DB',str(Path.home()/'.pinehurst_autotrader'/'ibkr_futures_reference_v1.sqlite3'))).expanduser()
IB_QUOTE_MAX_SECONDS=90
IB_HEARTBEAT_MAX_SECONDS=90
IB_ROLL_GUARD_DAYS=7

def ib_expiry(detail):
    value=str(getattr(detail,'realExpirationDate','') or getattr(detail.contract,'lastTradeDateOrContractMonth',''))
    try: return pd.to_datetime(value[:8],format='%Y%m%d').date() if len(value)>=8 and value[:8].isdigit() else None
    except Exception: return None

def ib_choose_contract(details,now):
    cutoff=utc(now).tz_convert(CENTRAL).date()+pd.Timedelta(days=IB_ROLL_GUARD_DAYS)
    eligible=[]
    for d in details:
        con=d.contract; exp=ib_expiry(d)
        if con.secType=='FUT' and con.conId and exp is not None and exp>cutoff and con.localSymbol and con.currency=='USD':
            eligible.append((exp,int(con.conId),d))
    return min(eligible,key=lambda x:(x[0],x[1]))[2] if eligible else None

def ib_bars_frame(bars):
    records=[]
    for b in list(bars):
        try:
            ts=utc(b.date)
            records.append((ts,float(b.open),float(b.high),float(b.low),float(b.close),float(b.volume)))
        except (TypeError,ValueError,OverflowError): continue
    if not records: return pd.DataFrame(columns=fut_COLS)
    return pd.DataFrame(records,columns=['time']+fut_COLS).set_index('time').sort_index()

def ib_quote_record(ticker,received,now):
    # Require a recent actual live last-price tick, not a cached close/bid or delayed tick.
    try:
        if int(ticker.marketDataType)!=1: return False,'IBKR reports delayed or frozen data',None
        if received is None: return False,'Waiting for a live last-price tick; check entitlement/session',None
        age=(utc(now)-utc(received)).total_seconds()
        if age<0 or age>IB_QUOTE_MAX_SECONDS: return False,'Live last-price tick is stale or market is closed',round(age,1)
        if not math.isfinite(float(ticker.last)) or float(ticker.last)<=0: return False,'Invalid last price',round(age,1)
        return True,'Live quote received',round(age,1)
    except Exception: return False,'No valid live quote',None

def ib_stream_record(slot,now):
    root,exchange,name,cat,family=slot['product']; detail=slot.get('detail'); symbol=slot.get('symbol',root)
    record=dict(symbol=symbol,name=name,category=cat,family=family,source='IBKR streaming dated contract',contract=getattr(getattr(detail,'contract',None),'localSymbol',None),expiry=str(ib_expiry(detail)) if detail else None)
    if slot.get('error'):
        return dict(record,status='NO DATA',reason=slot['error'],fresh=False,feed_fresh=False,feed_status='ERROR',age_minutes=None)
    ticker=slot['ticker']; ok,why,age=ib_quote_record(ticker,slot.get('last_live_tick'),now)
    raw=ib_bars_frame(slot['bars']); r=feed_record(symbol,name,cat,family,raw,now,'IBKR streaming dated contract')
    r.update(contract=record['contract'],expiry=record['expiry'],quote_age_seconds=age,live_last=float(ticker.last) if ok else None)
    if not ok:
        r.update(status='WAIT',reason=why,fresh=False,feed_fresh=False,feed_status='NO LIVE TICK')
    elif not r.get('feed_fresh'):
        r.update(fresh=False,feed_status='WAITING FOR COMPLETED BAR')
    else:
        r['feed_status']='LIVE / COMPLETED BAR'
    # Stop new entries close to expiry without disabling exits for a held contract.
    exp=ib_expiry(detail)
    if exp and exp<=utc(now).tz_convert(CENTRAL).date()+pd.Timedelta(days=IB_ROLL_GUARD_DAYS) and r['status']=='SETUP':
        r.update(status='WAIT',reason='Contract near expiration; no new entries. Restart to resolve next contract.')
    return r

class IBStreaming:
    """Local-only IBKR connection. One event-loop thread, persistent read-only subscriptions.
    Browser heartbeats keep the research session alive; never place broker orders.
    """
    def __init__(self,path=IB_DB):
        self.path=Path(path); self.lock=threading.Lock(); self.thread=None; self.stop_flag=threading.Event(); self.touch_at=0.; self.state='Idle'; self.message='Connect to local IB Gateway (paper, port 4002).'; self.finished=None
    def snapshot(self):
        with self.lock: return dict(state=self.state,message=self.message,finished=self.finished,active=bool(self.thread and self.thread.is_alive()))
    def report(self,state,message,finished=False):
        with self.lock:
            self.state=state; self.message=message
            if finished: self.finished=iso(utc())
    def touch(self):
        with self.lock: self.touch_at=time.monotonic()
    def alive(self):
        with self.lock: return not self.stop_flag.is_set() and time.monotonic()-self.touch_at<IB_HEARTBEAT_MAX_SECONDS
    def start(self,port):
        if int(port) not in (4002,7497): raise ValueError('Only default paper API ports supported')
        with self.lock:
            if self.thread and self.thread.is_alive(): return False
            self.touch_at=time.monotonic(); self.stop_flag.clear(); self.state='Connecting'; self.message='Connecting to local read-only paper API…'; self.finished=None
            self.thread=threading.Thread(target=self._run,args=(int(port),),daemon=True,name='pinehurst-ibkr-live'); self.thread.start()
        return True
    def stop(self): self.stop_flag.set()
    def _run(self,port):
        try:
            self.path.parent.mkdir(parents=True,exist_ok=True)
            with FileLock(str(self.path.resolve())+'.worker.lock',timeout=0): asyncio.run(self._async_run(port))
        except Exception as exc: self.report('Error',f'{type(exc).__name__}: {str(exc)[:350]}',True)
    async def _async_run(self,port):
        try: from ib_async import IB, Future, Contract
        except ImportError as exc: raise RuntimeError('IBKR dependency missing. Run Start_Pinehurst.cmd from the download.') from exc
        ib=IB(); slots=[]; c=None; fault=[]; contract_errors={}
        def on_error(req_id,code,msg,contract):
            if code in (1100,1101,1102,1300,2110): fault.append(f'IBKR connection changed ({code}); restart the feed to recover safely')
            if code in (200,354,420,10167,10168,10186,10197,162) and getattr(contract,'conId',0): contract_errors[int(contract.conId)]=f'IBKR {code}: {str(msg)[:160]}'
        ib.errorEvent+=on_error
        try:
            await ib.connectAsync('127.0.0.1',port,clientId=83,timeout=12,readonly=True)
            ib.reqMarketDataType(1) # real-time only; never request delayed/frozen fallback
            c=fast_db(self.path,IB_ID)
            held=rows(c,'SELECT * FROM trades WHERE exit_time IS NULL')
            held_by_root={p['symbol'].split(':')[0]:p for p in held}
            for product in IB_PRODUCTS:
                if not self.alive() or fault or not ib.isConnected(): break
                root,exchange,name,cat,family=product
                self.report('Connecting',f'Resolving and subscribing {root} ({len(slots)+1}/{len(IB_PRODUCTS)})')
                slot=dict(product=product); slots.append(slot)
                try:
                    prior=held_by_root.get(root)
                    # Held positions remain pinned to the identical contract on restart.
                    query=Contract(conId=int(prior['symbol'].rsplit(':',1)[1]),secType='FUT',exchange=exchange,currency='USD') if prior else Future(symbol=root,exchange=exchange,currency='USD')
                    details=await asyncio.wait_for(ib.reqContractDetailsAsync(query),timeout=15)
                    detail=next((d for d in details if int(d.contract.conId)==int(query.conId) and d.contract.secType=='FUT'),None) if prior else ib_choose_contract(details,utc())
                    if detail is None: raise ValueError('No eligible dated futures contract found')
                    con=detail.contract; slot.update(detail=detail,symbol=f'{root}:{con.localSymbol}:{con.conId}')
                    if prior and slot['symbol']!=prior['symbol']: raise ValueError('Held contract identity mismatch; no substitute allowed')
                    ticker=ib.reqMktData(con,'',False,False); slot.update(ticker=ticker,last_live_tick=None)
                    def tick_update(t,s=slot):
                        try:
                            if int(t.marketDataType)==1 and any(int(x.tickType)==4 and math.isfinite(float(x.price)) and float(x.price)>0 for x in t.ticks): s['last_live_tick']=utc()
                            elif int(t.marketDataType)!=1 or any(int(x.tickType)==68 for x in t.ticks): s['last_live_tick']=None
                        except Exception: s['last_live_tick']=None
                    ticker.updateEvent+=tick_update
                    bars=await ib.reqHistoricalDataAsync(con,endDateTime='',durationStr='5 D',barSizeSetting='5 mins',whatToShow='TRADES',useRTH=False,formatDate=2,keepUpToDate=True,timeout=25)
                    slot['bars']=bars
                    if not bars: raise ValueError('No historical warm-up bars returned; check subscription')
                    if int(con.conId) in contract_errors: slot['error']=contract_errors[int(con.conId)]
                except Exception as exc:
                    slot['error']=f'{type(exc).__name__}: {str(exc)[:180]}'
                await asyncio.sleep(.15)
            if fault: raise RuntimeError(fault[-1])
            if not self.alive(): self.report('Stopped','Feed stopped or browser heartbeat expired.',True); return
            if not ib.isConnected(): raise RuntimeError('IBKR connection lost')
            last_bucket=None
            while self.alive():
                if fault or not ib.isConnected(): raise RuntimeError(fault[-1] if fault else 'IBKR disconnected; new decisions blocked')
                now=utc(); bucket=now.floor('30s')
                if bucket!=last_bucket:
                    last_bucket=bucket; records=[]
                    for slot in slots:
                        detail=slot.get('detail')
                        if detail and int(detail.contract.conId) in contract_errors: slot['error']=contract_errors[int(detail.contract.conId)]
                        try: records.append(ib_stream_record(slot,now))
                        except Exception as exc:
                            root,exchange,name,cat,family=slot['product']; records.append(dict(symbol=slot.get('symbol',root),name=name,category=cat,family=family,status='NO DATA',reason=f'Feed error: {str(exc)[:150]}',fresh=False,feed_fresh=False,feed_status='ERROR'))
                    snap=dict(observed=iso(now),records=records,source='IBKR live dated futures')
                    fast_record(c,snap); msg=fast_summary(snap)
                    self.report('No fresh data' if 'DATA UNAVAILABLE' in msg else 'Streaming',msg,True)
                await asyncio.sleep(1)
            self.report('Stopped','Feed stopped or browser heartbeat expired.',True)
        finally:
            if c is not None: c.close()
            # Disconnect closes all market-data subscriptions even on exceptions.
            if ib.isConnected(): ib.disconnect()



# ===== Independent stock intraday reference strategy =====
STOCK_FAST_MODE = 'Stocks Intraday'
# Explicit initial watchlist when no complete broad ranking is present. Not an exhaustive exchange scan.
STOCK_FAST_SEED = tuple(dict.fromkeys("AAPL MSFT NVDA AMZN GOOGL GOOG META TSLA AMD AVGO ORCL CRM PLTR MU DELL INTC QCOM ARM AMAT LRCX KLAC ASML TSM SMCI ANET PANW CRWD NOW NET SNOW DDOG SHOP UBER ABNB RBLX HOOD COIN MSTR JPM BAC WFC C GS MS V MA AXP SCHW BLK XOM CVX COP SLB OXY VLO MPC PSX CAT DE GE RTX LMT BA HON UPS FDX WMT COST TGT HD LOW ROST TJX MCD SBUX NKE DIS NFLX CMCSA T VZ TMUS UNH JNJ MRK PFE ABBV LLY AMGN GILD TMO DHR BSX ISRG CVS FCX NUE NEM LIN PG KO PEP PM".split()))
STOCK_FAST_ID = hashlib.sha256(json.dumps(['STOCK-INTRADAY-REFERENCE-1.0',dataclasses.asdict(FAST),STOCK_FAST_SEED,100,30,60,10],sort_keys=True).encode()).hexdigest()[:16]
STOCK_FAST_DB = Path(os.getenv('PINEHURST_STOCK_INTRADAY_DB',str(Path.home()/'.pinehurst_autotrader'/'stock_intraday_reference_v1.sqlite3'))).expanduser()

def stock_fast_universe(stock_path,now):
    day=str(previous_complete_day(now).date())
    if Path(stock_path).exists():
        with contextlib.closing(sqlite3.connect(str(stock_path),timeout=10)) as old:
            if old.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='ranks'").fetchone():
                rec=old.execute('SELECT symbol FROM ranks WHERE day=? AND adv>=? AND price>=? ORDER BY adv DESC,symbol LIMIT 100',(day,R.min_dollar_volume,R.min_price)).fetchall()
                if rec: return [x[0] for x in rec],f'Current broad-market ranking: {len(rec)} most liquid eligible stocks (not swing-score filtered)'
    return list(STOCK_FAST_SEED[:100]),f'Initial liquid-stock watchlist: {len(STOCK_FAST_SEED[:100])} names; run Stocks (Swing) to build the broader daily ranking'

def stock_fast_session_frame(raw,now):
    d=fast_clean(raw,now)
    if d.empty: return d
    keep=[]
    for _,g in d.groupby(d.index.tz_convert('America/New_York').date):
        ss=session(g.index[0])
        if ss: keep.append(g.loc[(g.index>=ss[1])&(g.index+FAST_BAR<=ss[2])])
    return pd.concat(keep).sort_index() if keep else d.iloc[:0]

def stock_fast_record(sym,raw,now,entry_allowed):
    d=stock_fast_session_frame(raw,now)
    r=feed_record(sym,sym,'US stock',sym,d,now,'Yahoo US equities',spot=True)
    # A prior-session last bar is never a new entry even if observed near a boundary.
    ss=session(now)
    if not ss or not r.get('bar') or not ss[1]<utc(r['bar'])<=ss[2]:
        r.update(fresh=False,feed_fresh=False,status='STALE / CLOSED',feed_status='CLOSED / STALE',reason='No current regular-session completed candle')
    if r.get('status')=='SETUP':
        # Completed full prior sessions only; no reliance on same-day incomplete volume.
        totals=(d.close*d.volume).groupby(d.index.tz_convert('America/New_York').date).sum()
        prior=totals[totals.index<utc(now).tz_convert('America/New_York').date()]
        if r['price']<R.min_price or len(prior)<2 or float(prior.median())<R.min_dollar_volume:
            r.update(status='WAIT',reason='Price or recent regular-session liquidity below entry requirement')
        elif not entry_allowed:
            r.update(status='WAIT',reason='Outside intraday stock entry window')
    return r

def browser_stock_fast_scan(path=STOCK_FAST_DB,stock_path=DB_PATH):
    c=fast_db(path,STOCK_FAST_ID)
    try:
        start=utc(); ss=session(start)
        if not ss or not ss[1]<=start<=ss[2]+pd.Timedelta(minutes=FAST.max_age_minutes):
            return 'Stock regular session closed; no new trades. Open references require fresh prices to exit.'
        syms,source=stock_fast_universe(stock_path,start)
        held=rows(c,'SELECT symbol,entry_time FROM trades WHERE exit_time IS NULL')
        syms=list(dict.fromkeys(syms+[r['symbol'] for r in held]))
        _report_progress(f'Stock intraday: scanning {len(syms)} liquid candidates')
        data=fetch(syms,'5m','5d'); now=utc(); current=session(now)
        same=bool(current and current[0]==ss[0]); allow=bool(same and ss[1]+pd.Timedelta(minutes=30)<=now<ss[2]-pd.Timedelta(minutes=60))
        overdue=any(utc(r['entry_time']).tz_convert('America/New_York').date()<now.tz_convert('America/New_York').date() for r in held)
        force=bool(same and now>=ss[2]-pd.Timedelta(minutes=10)) or overdue
        if overdue: allow=False
        rec=[stock_fast_record(sym,data.get(sym),now,allow) for sym in syms]
        # Reference positions only; no sector or correlation portfolio overlay.
        snap=dict(observed=iso(now),records=rec,source=source)
        fast_record(c,snap,entry_allowed=allow,force_exit=force,category_cap=FAST.max_positions)
        return fast_summary(snap)
    finally: c.close()

# ===== Short-term stock momentum breakout research (independent version) =====
BREAK_MODE = 'Stocks Momentum (5–10% targets)'
@dataclasses.dataclass(frozen=True)
class BreakoutRules:
    version: str = 'PINEHURST-STOCK-BREAKOUT-1.0-research'
    min_price: float = 10.
    min_adv: float = 20_000_000.
    min_daily_range: float = .02
    min_rvol: float = 1.4
    min_impulse: float = .012
    min_target: float = .05
    max_target: float = .10
    min_stop: float = .015
    max_stop: float = .035
    reward_risk: float = 2.0
    trail_trigger: float = .03
    trail_distance: float = .025
    max_sessions: int = 5
    max_positions: int = 5
    max_universe: int = 200
    max_age_minutes: int = 22
    observation_lag_seconds: int = 60
    cost_bps: float = 20.
BR = BreakoutRules()
BR_BAR = pd.Timedelta(minutes=15)
BR_SEED = tuple(dict.fromkeys((*STOCK_FAST_SEED, *('ALAB APP AFRM UPST SOFI RDDT IONQ RKLB ASTS LUNR RGTI QBTS QS HIMS TEM NBIS APLD CRWV SMR OKLO GEV CEG VST PWR VRT ETN MOD FIX TTD DUOL W DAY CAVA CELH ELF RIVN LCID ACHR JOBY FSLR ENPH SEDG NXT ON MP AA CLF STLD X FICO MNDY ZS S FTNT CYBR GTLB MDB ESTC HUBS TEAM DOCU WDAY PATH BILL PYPL SQ XYZ AFRM DKNG PENN ROKU SPOT PINS SNAP TOST DASH CVNA KMX CAR U CCL RCL NCLH UAL DAL AAL MRNA BNTX VRTX REGN ALNY INSM EXAS ILMN RXRX CRSP NTLA BEAM AXSM VKTX SAVA BBAI AI AMBA CLS FLEX JBL TER COHR LITE AAOI AVAV KTOS MRCY HII'.split()))))
BR_ID = hashlib.sha256(json.dumps([dataclasses.asdict(BR),BR_SEED],sort_keys=True).encode()).hexdigest()[:16]
BR_DB = Path(os.getenv('PINEHURST_STOCK_BREAKOUT_DB',str(Path.home()/'.pinehurst_autotrader'/'stock_breakout_reference_v1.sqlite3'))).expanduser()

# Momentum ledger durability: cloud never writes a temporary replacement ledger.
# Postgres holds an atomic, versioned logical SQLite snapshot; strategy SQL remains unchanged.
BR_STORAGE_ENV = 'PINEHURST_MOMENTUM_DATABASE_URL'
BR_TABLES = {'meta':('k','v'), 'snapshots':('id','observed','payload'),
             'decisions':('symbol','bar','observed','action','reason'),
             'trades':('id','symbol','family','category','entry_time','entry_bar','entry_price','stop','target','entry_reason','exit_time','exit_bar','exit_price','exit_reason')}

class MomentumStorageError(RuntimeError): pass

def breakout_cloud_host():
    return Path.home().as_posix().startswith('/home/appuser') or bool(os.getenv('PINEHURST_REQUIRE_DURABLE_MOMENTUM'))

def breakout_dsn(): return os.getenv(BR_STORAGE_ENV,'').strip()

def breakout_check(c):
    rule=c.execute("SELECT v FROM meta WHERE k='rule'").fetchone()
    if not rule or rule[0]!=BR_ID: raise MomentumStorageError('Momentum strategy ID does not match the saved ledger.')
    # Every closed position must have a complete sale and every entry a recorded BUY.
    bad=c.execute("""SELECT COUNT(*) FROM trades t WHERE entry_price<=0 OR
      (exit_time IS NULL AND (exit_bar IS NOT NULL OR exit_price IS NOT NULL OR exit_reason IS NOT NULL)) OR
      (exit_time IS NOT NULL AND (exit_bar IS NULL OR exit_price IS NULL OR exit_price<=0 OR exit_reason IS NULL)) OR
      NOT EXISTS(SELECT 1 FROM decisions d WHERE d.symbol=t.symbol AND d.bar=t.entry_bar AND d.action='BUY') OR
      (t.exit_time IS NOT NULL AND NOT EXISTS(SELECT 1 FROM decisions d WHERE d.symbol=t.symbol AND d.bar=t.exit_bar AND d.action='SELL'))""").fetchone()[0]
    orphan=c.execute("""SELECT COUNT(*) FROM decisions d WHERE (action='BUY' AND NOT EXISTS(SELECT 1 FROM trades t WHERE t.symbol=d.symbol AND t.entry_bar=d.bar)) OR (action='SELL' AND NOT EXISTS(SELECT 1 FROM trades t WHERE t.symbol=d.symbol AND t.exit_bar=d.bar))""").fetchone()[0]
    if bad or orphan: raise MomentumStorageError('Trade audit mismatch. Ledger requires reconciliation; no new decisions permitted.')

def breakout_pack(c):
    breakout_check(c)
    return dict(format='pinehurst-momentum-ledger-v1',rule_id=BR_ID,tables={k:rows(c,'SELECT '+','.join(v)+' FROM '+k) for k,v in BR_TABLES.items()})

def breakout_unpack(payload):
    if not isinstance(payload,dict) or payload.get('format')!='pinehurst-momentum-ledger-v1' or payload.get('rule_id')!=BR_ID or set(payload.get('tables',{}))!=set(BR_TABLES):
        raise MomentumStorageError('Invalid or incompatible momentum backup.')
    c=fast_db(':memory:',BR_ID)
    try:
        with tx(c):
            c.execute('DELETE FROM meta')
            for table,cols in BR_TABLES.items():
                records=payload['tables'][table]
                if not isinstance(records,list): raise MomentumStorageError('Invalid backup table.')
                for r in records:
                    if set(r)!=set(cols): raise MomentumStorageError('Invalid backup columns.')
                c.executemany('INSERT INTO '+table+'('+','.join(cols)+') VALUES('+','.join('?' for _ in cols)+')', ([r[k] for k in cols] for r in records))
            breakout_check(c)
        return c
    except BaseException:
        c.close(); raise

def breakout_read_local(path):
    # Never create a file merely to inspect an existing history.
    path=Path(path)
    if not path.is_file(): return None
    with contextlib.closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True,timeout=10)) as c:
        c.row_factory=sqlite3.Row
        with tx_read(c): return breakout_pack(c)

@contextlib.contextmanager
def tx_read(c):
    c.execute('BEGIN')
    try: yield; c.execute('COMMIT')
    except BaseException: c.execute('ROLLBACK'); raise

def breakout_connection_hint(exc):
    # Return only predefined, credential-free messages, never raw driver errors.
    code = str(getattr(exc, 'sqlstate', '') or '')
    msg = str(exc).lower()
    if isinstance(exc, ImportError):
        return 'Database driver missing. Add psycopg[binary]>=3.2,<4 to requirements.txt on GitHub and redeploy.'
    if code == '28P01' or 'password authentication failed' in msg or 'invalid password' in msg:
        return 'Password rejected. Use the Supabase project database password (not your Supabase login password), URL-encoded if necessary.'
    if 'tenant or user not found' in msg or 'tenant not found' in msg or 'user not found' in msg or 'role does not exist' in msg:
        return 'Pooler user or project not recognized. Copy the current Session pooler URI from Supabase Connect; verify the entire project reference and username.'
    if code == '42501' or 'permission denied' in msg or 'insufficient privilege' in msg:
        return 'Database permission denied. Verify the Session pooler uses the project database owner and has access to the private ledger schema.'
    if 'could not translate host' in msg or 'name or service not known' in msg or 'name resolution' in msg or 'nodename nor servname' in msg:
        return 'Database hostname cannot be resolved. Copy a fresh Session pooler URI from Supabase Connect.'
    if 'timeout' in msg or 'timed out' in msg or 'connection refused' in msg or 'network is unreachable' in msg or 'no route to host' in msg or 'connection failed' in msg:
        return 'Database connection failed or timed out. Check that the Supabase project is active, network access is allowed, and the Session pooler host and port are correct.'
    if 'ssl' in msg or 'certificate' in msg or 'tls' in msg:
        return 'SSL connection failed. Use the Supabase Session pooler URI; the app requires SSL.'
    if 'invalid connection' in msg or 'invalid uri' in msg or 'invalid percent' in msg or 'invalid integer' in msg:
        return 'Connection URI format is invalid. Copy the Session pooler URI and URL-encode the database password.'
    if code == '53300' or 'too many connections' in msg or 'max client connections' in msg:
        return 'Database connection limit reached. Close unused sessions or check Supabase pooler limits.'
    return 'Database operation failed for an unclassified reason. Check the active Supabase project and its database/pooler logs. Existing ledger is protected.'


def breakout_validate_dsn(dsn):
    from urllib.parse import urlsplit, unquote
    if not dsn:
        raise MomentumStorageError('Database secret is missing.')
    if any(x in unquote(dsn).upper() for x in ('YOUR-DATABASE-PASSWORD','YOUR-PASSWORD','YOUR_CONNECTION_URI','YOUR_ACTUAL_CONNECTION_STRING')):
        raise MomentumStorageError('Replace the password placeholder in Streamlit Secrets with the real Supabase database password. Never share it in chat.')
    try:
        u=urlsplit(dsn)
        port=u.port
        password=unquote(u.password or '')
        if u.scheme not in ('postgresql','postgres') or not u.hostname or not u.username or not u.path or u.path=='/':
            raise ValueError()
        if not password or 'YOUR-DATABASE-PASSWORD' in password.upper() or 'YOUR-PASSWORD' in password.upper() or 'YOUR_CONNECTION_URI' in dsn.upper() or 'YOUR_ACTUAL_CONNECTION_STRING' in dsn.upper():
            raise MomentumStorageError('Replace the password placeholder in Streamlit Secrets with the real Supabase database password. Never share it in chat.')
        if port is not None and not 1<=port<=65535: raise ValueError()
    except MomentumStorageError: raise
    except Exception:
        raise MomentumStorageError('Connection URI format is invalid. Copy the full Session pooler URI from Supabase and URL-encode special characters in the password.') from None


def breakout_remote_connect():
    dsn=breakout_dsn()
    breakout_validate_dsn(dsn)
    try:
        import psycopg
        return psycopg.connect(dsn,connect_timeout=8,sslmode='require')
    except Exception as exc:
        raise MomentumStorageError(breakout_connection_hint(exc)) from None


def breakout_remote_exists():
    try:
        with breakout_remote_connect() as p:
            exists=p.execute("SELECT to_regclass('pinehurst_momentum_private.ledger')").fetchone()[0]
            if not exists: return False
            return p.execute('SELECT 1 FROM pinehurst_momentum_private.ledger WHERE strategy=%s',(BR_ID,)).fetchone() is not None
    except MomentumStorageError: raise
    except Exception as exc:
        raise MomentumStorageError(breakout_connection_hint(exc)) from None

def breakout_initialize_remote(payload=None):
    # Explicit initialization or exact restoration, never overwrite another ledger.
    import uuid
    if not breakout_dsn(): raise MomentumStorageError('Configure permanent database first.')
    c=breakout_unpack(payload) if payload is not None else fast_db(':memory:',BR_ID)
    try:
        c.execute("INSERT OR IGNORE INTO meta VALUES ('ledger_identity',?)",(str(uuid.uuid4()),))
        c.execute("INSERT OR IGNORE INTO meta VALUES ('ledger_created_utc',?)",(iso(utc()),))
        packed=json.dumps(breakout_pack(c),allow_nan=False,separators=(',',':'))
        with breakout_remote_connect() as p:
            p.execute('CREATE SCHEMA IF NOT EXISTS pinehurst_momentum_private')
            p.execute('REVOKE ALL ON SCHEMA pinehurst_momentum_private FROM PUBLIC')
            p.execute('CREATE TABLE IF NOT EXISTS pinehurst_momentum_private.ledger(strategy text PRIMARY KEY, revision bigint NOT NULL, payload text NOT NULL)')
            r=p.execute('INSERT INTO pinehurst_momentum_private.ledger(strategy,revision,payload) VALUES(%s,1,%s) ON CONFLICT DO NOTHING RETURNING revision',(BR_ID,packed)).fetchone()
            if not r: raise MomentumStorageError('A permanent ledger already exists. Restore refused; existing history preserved.')
    finally: c.close()

@contextlib.contextmanager
def breakout_store(path,write=False):
    if breakout_dsn():
        try:
            with breakout_remote_connect() as p:
                row=p.execute('SELECT revision,payload FROM pinehurst_momentum_private.ledger WHERE strategy=%s'+(' FOR UPDATE' if write else ''),(BR_ID,)).fetchone()
                if not row: raise MomentumStorageError('Permanent ledger not initialized. Restore a backup or explicitly start a new ledger.')
                c=breakout_unpack(json.loads(row[1]))
                try:
                    yield c
                    if write:
                        packed=json.dumps(breakout_pack(c),allow_nan=False,separators=(',',':'))
                        updated=p.execute('UPDATE pinehurst_momentum_private.ledger SET revision=revision+1,payload=%s WHERE strategy=%s AND revision=%s',(packed,BR_ID,row[0])).rowcount
                        if updated!=1: raise MomentumStorageError('Concurrent ledger update; retry scan.')
                finally: c.close()
        except MomentumStorageError: raise
        except Exception as exc:
            raise MomentumStorageError(breakout_connection_hint(exc)) from None
        return
    if breakout_cloud_host():
        if write: raise MomentumStorageError('Momentum entries and exits paused: permanent storage not configured. Existing ledger is read-only.')
        payload=breakout_read_local(path)
        if payload is None: raise MomentumStorageError('No saved local momentum ledger found. Configure permanent storage or restore a backup; history is unknown, not zero.')
        c=breakout_unpack(payload)
    else:
        c=fast_db(path,BR_ID)
    try:
        breakout_check(c); yield c
    finally: c.close()

def breakout_universe(stock_path,now):
    # Use the existing broad-market liquidity/volatility snapshot if present,
    # independent of the swing ranking score or bullish market gate.
    selected=[]
    day=str(previous_complete_day(now).date())
    if Path(stock_path).exists():
        with contextlib.closing(sqlite3.connect(str(stock_path),timeout=10)) as c:
            if c.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='ranks'").fetchone():
                selected=[r[0] for r in c.execute('SELECT symbol FROM ranks WHERE day=? AND adv>=? AND price>=? ORDER BY vol DESC,adv DESC,symbol LIMIT 200',(day,BR.min_adv,BR.min_price))]
    if selected:
        return selected[:BR.max_universe], f'Broad-market daily snapshot: {len(selected)} liquid higher-volatility candidates (not swing score filtered)'
    syms=list(BR_SEED[:BR.max_universe]); return syms,f'Initial research watchlist: {len(syms)} stocks; not the entire exchange. Stocks (Swing) can build a broader daily universe snapshot.'

def breakout_clean(raw,now):
    if raw is None or raw.empty or not set(fut_COLS).issubset(raw.columns): return pd.DataFrame(columns=fut_COLS)
    d=raw[fut_COLS].copy(); idx=pd.DatetimeIndex(d.index)
    if idx.tz is None: return d.iloc[:0]
    d.index=idx.tz_convert('UTC'); d=d.loc[(d.index+BR_BAR<=utc(now)-pd.Timedelta(seconds=BR.observation_lag_seconds))&(d.index==d.index.floor('15min'))]
    d=d[~d.index.duplicated(keep='first')].sort_index().replace([np.inf,-np.inf],np.nan).dropna()
    d=d.loc[(d[fut_COLS[:4]]>0).all(axis=1)&(d.volume>=0)&(d.high>=d[['open','close','low']].max(axis=1))&(d.low<=d[['open','close','high']].min(axis=1))]
    groups=[]
    for _,g in d.groupby(d.index.tz_convert('America/New_York').date):
        ss=session(g.index[0]);
        if ss: groups.append(g.loc[(g.index>=ss[1])&(g.index+BR_BAR<=ss[2])])
    return pd.concat(groups).sort_index() if groups else d.iloc[:0]

def breakout_record(symbol,raw,now):
    d=breakout_clean(raw,now); base=dict(symbol=symbol,name=symbol,family=symbol,category='US stocks',fresh=False,feed_fresh=False,feed_status='NO DATA',status='WAIT',reason='No completed regular-session candles')
    if d.empty: return base
    end=d.index[-1]+BR_BAR; px=float(d.close.iloc[-1]); age=(utc(now)-end).total_seconds()/60
    base.update(bar=iso(end),price=px,age_minutes=round(age,2),feed_status='DELAYED / CLOSED')
    ss=session(now)
    if not ss or not ss[1]<end<=ss[2] or not BR.observation_lag_seconds/60<=age<=BR.max_age_minutes:
        return dict(base,reason='No fresh current-session 15-minute candle')
    base.update(feed_fresh=True,feed_status='FRESH',fresh=True)
    if float(d.volume.iloc[-1])<=0: return dict(base,fresh=False,reason='No traded volume on latest candle')
    p=d.close; e8=p.ewm(span=8,adjust=False).mean(); e21=p.ewm(span=21,adjust=False).mean()
    base['weak']=bool(((p<e21)&(e8.diff()<0)).tail(3).all())
    today=ss[0].date(); dates=d.index.tz_convert('America/New_York').date
    prior=d.loc[dates<today]; cur=d.loc[dates==today]
    # Only prior fully covered regular sessions contribute to daily/volume benchmarks.
    days=[]; full=[]
    for date,g in prior.groupby(prior.index.tz_convert('America/New_York').date):
        ps=session(g.index[0]); expected=int((ps[2]-ps[1])//BR_BAR)
        if len(g)!=expected or g.index[0]!=ps[1] or g.index[-1]+BR_BAR!=ps[2]: continue
        days.append(dict(close=float(g.close.iloc[-1]),high=float(g.high.max()),low=float(g.low.min()),adv=float((g.close*g.volume).sum())))
        full.append(g)
    if len(days)<8 or len(d)<100: return dict(base,reason='Need at least eight complete prior sessions')
    daily=pd.DataFrame(days); adv=float(daily.adv.tail(10).median()); rng=float(((daily.high-daily.low)/daily.close).tail(10).median())
    if len(cur)<4 or cur.index[0]!=ss[1] or not (cur.index.to_series().diff().iloc[1:]==BR_BAR).all(): return dict(base,reason='Wait for four contiguous regular-session candles')
    # Same time of day cumulative relative volume, rather than comparing partial days with full days.
    n=len(cur); vols=[float(g.volume.iloc[:n].sum()) for g in full[-10:] if len(g)>=n and g.index[0].tz_convert('America/New_York').time()==cur.index[0].tz_convert('America/New_York').time()]
    baseline=float(np.median(vols)) if len(vols)>=5 else 0.; rvol=float(cur.volume.sum()/baseline) if baseline>0 else 0.
    impulse=float(px/cur.close.iloc[-4]-1); change=float(px/daily.close.iloc[-1]-1)
    # Breakout over previous 20 completed bars; no current-bar leakage.
    resistance=d.high.shift(1).rolling(20,min_periods=20).max()
    crossed=(p>resistance)&(p.shift(1)<=resistance.shift(1))
    recent=np.flatnonzero(crossed.tail(6).to_numpy()); trigger=None
    if len(recent): trigger=float(resistance.tail(6).iloc[recent[-1]])
    tr=pd.concat([d.high-d.low,(d.high-p.shift()).abs(),(d.low-p.shift()).abs()],axis=1).max(axis=1)
    atr=float(tr.ewm(alpha=1/14,adjust=False).mean().iloc[-1]); stop_pct=max(BR.min_stop,2*atr/px,.55*rng)
    target_pct=max(BR.min_target,BR.reward_risk*stop_pct,1.4*rng)
    base.update(rvol=round(rvol,2),session_return=round(change*100,2),impulse=round(impulse*100,2),daily_range=round(rng*100,2),adv=round(adv),score=round(25*min(rvol,4)+1000*impulse+250*change,2),stop=px*(1-stop_pct),target=px*(1+min(target_pct,BR.max_target)))
    checks = [
        (px>=BR.min_price and adv>=BR.min_adv,'Below price or dollar-volume requirement'),
        (rng>=BR.min_daily_range,'Recent daily range too small for large-move strategy'),
        (rvol>=BR.min_rvol,'Relative volume below 1.4×'),
        (impulse>=BR.min_impulse,'Recent momentum below 1.2%'),
        (trigger is not None and px>=trigger and px/trigger-1<=.04,'No recent breakout or price too extended above breakout'),
        (px>e8.iloc[-1]>e21.iloc[-1] and e8.iloc[-1]>e8.iloc[-2],'Trend not confirmed'),
        (stop_pct<=BR.max_stop and BR.max_target>=BR.reward_risk*stop_pct,'Volatility requires excessive stop distance'),
        (utc(now)<ss[2]-pd.Timedelta(minutes=30),'No new entries during final 30 minutes of session'),
    ]
    failed=[label for ok,label in checks if not ok]
    base['failed_gates']=failed
    if failed: return dict(base,reason=failed[0])
    return dict(base,status='SETUP',reason='Recent breakout + rising trend + abnormal volume; ranked by momentum and volume')

def breakout_record_trades(c,snap):
    now=utc(snap['observed']); rec={r['symbol']:r for r in snap['records']}; actions={}; reasons={}; fresh=set(); exited=set()
    c.execute('BEGIN IMMEDIATE')
    try:
        for s,r in rec.items():
            if not r.get('fresh') or not r.get('bar'): continue
            age=now-utc(r['bar']); last=c.execute('SELECT max(bar) FROM decisions WHERE symbol=?',(s,)).fetchone()[0]
            if pd.Timedelta(seconds=BR.observation_lag_seconds)<=age<=pd.Timedelta(minutes=BR.max_age_minutes) and (last is None or utc(r['bar'])>utc(last)): fresh.add(s)
        for p in rows(c,'SELECT * FROM trades WHERE exit_time IS NULL ORDER BY id'):
            s=p['symbol']; r=rec.get(s)
            if s not in fresh or utc(r['bar'])<=utc(p['entry_bar']): continue
            px=r['price']; key='highwater_'+str(p['id']); old_peak=c.execute('SELECT v FROM meta WHERE k=?',(key,)).fetchone(); peak=max(float(old_peak[0]) if old_peak else p['entry_price'],px); c.execute('INSERT OR REPLACE INTO meta VALUES(?,?)',(key,str(peak)))
            # The initial stop is immutable; the trailing threshold ratchets separately.
            trail=peak*(1-BR.trail_distance) if peak/p['entry_price']-1>=BR.trail_trigger else -1.
            a=pd.Timestamp(utc(p['entry_bar']).tz_convert('America/New_York').date()); b=pd.Timestamp(utc(r['bar']).tz_convert('America/New_York').date())
            held_sessions=len(CAL.sessions_in_range(a,b))-1
            reason=None
            if px<=p['stop']: reason='Protective stop (observed close)'
            elif px>=p['target']: reason='Profit target reached (observed close)'
            elif px<=trail: reason='Trailing profit protection (observed close)'
            elif held_sessions>=BR.max_sessions: reason='Five-session time exit'
            elif utc(r['bar'])-utc(p['entry_bar'])>=pd.Timedelta(hours=1) and r.get('weak'): reason='Momentum trend deteriorated'
            if reason:
                c.execute('UPDATE trades SET exit_time=?,exit_bar=?,exit_price=?,exit_reason=? WHERE id=? AND exit_time IS NULL',(iso(now),r['bar'],px,reason,p['id'])); actions[s]='SELL'; reasons[s]=reason; exited.add(s)
        held={p['symbol'] for p in rows(c,'SELECT symbol FROM trades WHERE exit_time IS NULL')}
        for r in sorted((r for s,r in rec.items() if s in fresh and r['status']=='SETUP'),key=lambda r:(-r['score'],r['symbol'])):
            s=r['symbol']
            if s in held: reasons[s]='Already open; existing position retained'; continue
            if s in exited: continue
            if len(held)>=BR.max_positions: reasons[s]='Five-position limit reached'; continue
            prev=c.execute('SELECT max(exit_bar) FROM trades WHERE symbol=?',(s,)).fetchone()[0]
            if prev and utc(r['bar'])-utc(prev)<pd.Timedelta(minutes=60): reasons[s]='60-minute re-entry cooldown'; continue
            c.execute('INSERT INTO trades(symbol,family,category,entry_time,entry_bar,entry_price,stop,target,entry_reason) VALUES(?,?,?,?,?,?,?,?,?)',(s,s,r['category'],iso(now),r['bar'],r['price'],r['stop'],r['target'],r['reason'])); held.add(s); actions[s]='BUY'; reasons[s]=r['reason']
        for s,r in rec.items():
            r['action']=actions.get(s,'HOLD' if s in held else 'WAIT'); r['reason']=reasons.get(s,r['reason'])
            if s in fresh: c.execute('INSERT INTO decisions VALUES(?,?,?,?,?)',(s,r['bar'],iso(now),r['action'],r['reason']))
            elif r.get('fresh'): r['reason']='No newly completed bar; previous decision preserved'
        snap['actions']=actions; c.execute('INSERT INTO snapshots(observed,payload) VALUES(?,?)',(iso(now),json.dumps(snap,allow_nan=False))); c.execute('COMMIT')
    except BaseException: c.execute('ROLLBACK'); raise

def browser_breakout_scan(path=BR_DB,stock_path=DB_PATH):
    if breakout_cloud_host() and not breakout_dsn(): raise MomentumStorageError('Configure permanent storage before scanning. No trades will be silently reset.')
    start=utc(); ss=session(start)
    if not ss or not ss[1]<=start<=ss[2]+pd.Timedelta(minutes=BR.max_age_minutes): return 'Regular stock market closed. Existing positions retained for next session.'
    with breakout_store(path) as c:
        held=[p['symbol'] for p in rows(c,'SELECT symbol FROM trades WHERE exit_time IS NULL')]
    syms,source=breakout_universe(stock_path,start); syms=list(dict.fromkeys(held+syms)); _report_progress(f'Momentum stocks: downloading {len(syms)} candidates')
    data=fetch(syms,'15m','1mo'); now=utc(); rec=[breakout_record(s,data.get(s),now) for s in syms]; snap=dict(observed=iso(now),records=rec,source=source)
    with breakout_store(path,write=True) as c:
        breakout_record_trades(c,snap)
        breakout_check(c)
        # Keep the full trade and decision journal; retain the last 30 bulky scan snapshots.
        c.execute('DELETE FROM snapshots WHERE id NOT IN (SELECT id FROM snapshots ORDER BY id DESC LIMIT 30)')
    return fast_summary(snap)

def breakout_market_replay(data,symbols,now,lookback=5,progress=None):
    """Chronological, shared five-position reference replay. No live database writes."""
    from collections import Counter, defaultdict
    syms=list(dict.fromkeys(symbols))
    # Calendar-defined window, consistent across all names even with missing data.
    now=utc(now); local=pd.Timestamp(now.tz_convert('America/New_York').date())
    end=CAL.date_to_session(local,direction='previous')
    if end==local and now<CAL.session_open(end): end=CAL.previous_session(end)
    dates=CAL.sessions_in_range(end-pd.Timedelta(days=45),end)[-int(lookback):]
    allowed=set(t.date() for t in dates)
    first=Counter(); all_failed=Counter(); timeline=defaultdict(list); per=[]; near=[]
    tested=setups=0
    for k,sym in enumerate(syms):
        d=breakout_clean(data.get(sym),now); n=q=0; local_reasons=Counter(); move=None
        for i,dt in enumerate(d.index):
            t=dt+BR_BAR+pd.Timedelta(seconds=BR.observation_lag_seconds)
            if dt.tz_convert('America/New_York').date() not in allowed or t>now: continue
            r=breakout_record(sym,d.iloc[:i+1],t); n+=1; tested+=1
            if r['status']=='SETUP': q+=1; setups+=1
            else:
                reason=r['reason']; first[reason]+=1; local_reasons[reason]+=1
                failed=r.get('failed_gates',[reason]); all_failed.update(failed)
                if len(failed)==1 and 'score' in r:
                    near.append(dict(symbol=sym,bar=r['bar'],price=r['price'],reason=reason,rvol=r.get('rvol'),impulse=r.get('impulse'),score=r['score']))
            timeline[t].append(r)
        w=d.loc[[x in allowed for x in d.index.tz_convert('America/New_York').date]] if len(d) else d
        if len(w):
            # Descriptive only: largest close-to-close run-up from an earlier close in this window.
            move=float((w.close/w.close.cummin()-1).max()*100)
        per.append(dict(symbol=sym,bars=n,setups=q,runup=round(move,2) if move is not None else None,reason=local_reasons.most_common(1)[0][0] if local_reasons else ('No data in replay window' if not n else '—')))
        if progress: progress(k+1,len(syms))
    c=fast_db(':memory:',BR_ID)
    try:
        for t,rs in sorted(timeline.items()):
            breakout_record_trades(c,dict(observed=iso(t),records=rs))
        trades=rows(c,'SELECT * FROM trades ORDER BY id')
    finally: c.close()
    return dict(bars=tested,setups=setups,trades=trades,symbols=len(syms),covered=sum(x['bars']>0 for x in per),first_rejections=[dict(reason=k,count=v) for k,v in first.most_common()],all_rejections=[dict(reason=k,count=v) for k,v in all_failed.most_common()],per_symbol=per,near=sorted(near,key=lambda x:-x['score'])[:20],period=f'{dates[0].date()} to {dates[-1].date()}')

def breakout_replay(raw,symbol,now):
    return breakout_market_replay({symbol:raw},[symbol],now)

def breakout_ledger(st,trades,key):
    records=[]
    for p in trades:
        r=dict(p); r['status']='CLOSED' if r['exit_time'] else 'OPEN'; r['net']=round((r['exit_price']/r['entry_price']-1)*100-BR.cost_bps/100,3) if r['exit_time'] else None; records.append(r)
    df=_table(st,records,mapping={'symbol':'Ticker','status':'Status','entry_time':'Buy Date & Time (CT)','entry_price':'Buy Price','target':'Target Price','stop':'Initial Stop','exit_time':'Sell Date & Time (CT)','exit_price':'Sell Price','net':'Estimated Net Return (%)','exit_reason':'Exit Reason'},time_columns=('entry_time','exit_time'))
    if not df.empty: st.download_button('Download ledger',df.to_csv(index=False),key+'_CT.csv',key=key+'_dl')

def show_breakout(st,path):
    st.caption('Short-term stock momentum • 5–10% target, not a forecast • Hours to several sessions • No SPY veto • Fixed rules • Long only')
    with breakout_store(path) as c:
        trades=rows(c,'SELECT * FROM trades ORDER BY id DESC'); closed=[p for p in trades if p['exit_time']]; a,b,d=st.columns(3); a.metric('Forward ledger — open',len(trades)-len(closed)); b.metric('Forward ledger — closed',len(closed)); d.metric('Net winning trades',f"{sum(p['exit_price']/p['entry_price']-1>BR.cost_bps/10000 for p in closed)/len(closed):.0%}" if closed else '—')
        st.caption('Permanent database connected' if breakout_dsn() else 'Local ledger — not durable on Streamlit Cloud')
        first=c.execute('SELECT min(entry_time) FROM trades').fetchone()[0]
        if first: st.caption('Recorded history starts: '+ct_display(first))
        st.subheader('Open positions — carried forward across sessions')
        opened=[dict(p) for p in trades if not p['exit_time']]
        snapshot=c.execute('SELECT payload FROM snapshots ORDER BY id DESC LIMIT 1').fetchone()
        recent={r['symbol']:r for r in json.loads(snapshot[0])['records']} if snapshot else {}
        for p in opened:
            r=recent.get(p['symbol'],{}); p['last_price']=r.get('price'); p['last_bar']=r.get('bar')
            p['monitor']='Fresh reference' if r.get('fresh') and r.get('bar') and utc()-utc(r['bar'])<=pd.Timedelta(minutes=BR.max_age_minutes) else 'Waiting for fresh data — still OPEN'
        _table(st,opened,mapping={'symbol':'Ticker','entry_time':'Buy Date & Time (CT)','entry_price':'Buy Price','target':'Target','stop':'Initial Stop','last_price':'Last Observed Price','last_bar':'Price Candle (CT)','monitor':'Monitoring'},time_columns=('entry_time','last_bar'))
        st.subheader('BUY / SELL Trade Ledger — all recorded positions'); breakout_ledger(st,trades,'stock_momentum')
        st.caption(f'Audit: {len(trades)} recorded buys = {len(opened)} open + {len(closed)} recorded sells. No position is removed merely because its ranking changes.')
        st.download_button('Download full momentum backup',json.dumps(breakout_pack(c),allow_nan=False),file_name='pinehurst_momentum_backup.json',mime='application/json',key='br_backup')
        st.caption('If the app was offline, missed prices are not fabricated into historical fills. Protective exits are evaluated at the next fresh observation.')
        st.caption('Reference prices at observed 15-minute closes, not broker fills or a funded account. Estimated returns subtract 0.20% round-trip costs. Overnight gaps and data delays may exceed stops. Positions are retained overnight.')
        row=c.execute('SELECT payload FROM snapshots ORDER BY id DESC LIMIT 1').fetchone()
        if row:
            snap=json.loads(row[0]); data=snap['records']; counts=diagnostic_counts(data); st.caption(snap['source']); st.caption('Last scan: '+ct_display(snap['observed'])); a,b,d,e=st.columns(4); a.metric('Fresh prices',counts['feed']); b.metric('Usable',counts['usable']); d.metric('Qualified setups',counts['setups']); e.metric('New buys (last scan)',counts['buys'])
            if utc()-utc(snap['observed'])>pd.Timedelta(minutes=BR.max_age_minutes): st.warning('Snapshot is stale; not current recommendations.')
            mapping={'symbol':'Ticker','price':'Price','bar':'Candle Close (CT)','rvol':'Relative Volume (×)','session_return':'Session Change (%)','impulse':'Recent Momentum (%)','daily_range':'Typical Daily Range (%)','score':'Ranking Score','target':'Target','stop':'Initial Stop','action':'Action','reason':'Reason'}
            st.subheader('Top 10 momentum setups'); top=sorted([r for r in data if r['status']=='SETUP' and r.get('fresh')],key=lambda r:-r['score'])[:10]; _table(st,top,mapping=mapping,time_columns=('bar',))
            if not top: st.info('No qualified breakout on this scan. Review rejection counts below.')
            with st.expander('Why candidates were rejected',expanded=not top): _table(st,counts['reasons'],mapping={'reason':'Reason','count':'Stocks'})
            with st.expander('All scanned stocks'): _table(st,data,mapping=mapping,time_columns=('bar',))
        else: st.info('Click Start Scan to evaluate the watchlist.')
    with st.expander('Historical replay — test multiple stocks',expanded=True):
        st.caption('One shared five-position reference portfolio. Tests the existing fixed strategy using historical completed candles, with earlier warmup data. Does not alter the forward ledger. No account-level P&L or executable fills.')
        scope=st.radio('Replay universe',['20 momentum stocks','Single stock'],horizontal=True,key='breakout_review_scope')
        default='NVDA, AMD, TSLA, PLTR, MU, DELL, RDDT, SOFI, HOOD, RKLB, ASTS, IONQ, APP, ALAB, HIMS, CRWV, NBIS, APLD, SMR, CVNA'
        raw=st.text_input('Stock tickers (comma separated)' if scope!='Single stock' else 'Stock ticker',value=default if scope!='Single stock' else 'NVDA',key='breakout_review_symbols_'+scope).upper()
        syms=list(dict.fromkeys(x.strip() for x in raw.split(',') if x.strip()))
        if scope=='Single stock': syms=syms[:1]
        days=st.selectbox('Trading sessions',[5,10,15],index=0,key='breakout_review_days')
        if st.button('Run historical replay',key='breakout_review_run'):
            try:
                if not syms or len(syms)>30 or not all(re.fullmatch(r'[A-Z]{1,5}(?:-[A-Z])?',s) for s in syms): raise ValueError('Enter 1–30 valid US stock tickers')
                with st.spinner('Downloading historical candles…'): data=fetch(syms,'15m','60d')
                prog=st.progress(0,text='Evaluating historical candles…')
                result=breakout_market_replay(data,syms,utc(),lookback=days,progress=lambda n,total:prog.progress(n/total,text=f'Evaluated {n}/{total} stocks'))
                prog.empty(); st.session_state['breakout_review_result']=(tuple(syms),days,result)
            except Exception as exc: st.error('Replay unavailable: '+str(exc))
        saved=st.session_state.get('breakout_review_result')
        if saved and saved[:2]==(tuple(syms),days):
            result=saved[2]; st.caption(f"{result['period']} | {result['covered']}/{result['symbols']} stocks with bars")
            a,b,d=st.columns(3); a.metric('Bars tested',result['bars']); b.metric('Qualified setups',result['setups']); d.metric('Reference buys',len(result['trades']))
            if not result['bars']: st.error('No usable historical candles. Check data availability; no strategy conclusion is possible.')
            elif not result['setups']: st.warning('No qualifying setup in this sample. See failed gates and actual observed run-ups below. No thresholds were changed.')
            elif not result['trades']: st.warning('Setups detected, but portfolio execution produced no reference entries.')
            st.warning('Historical replay only — hypothetical positions, never part of the forward ledger. Open replay positions are not carried into live scans.')
            st.subheader('Historical replay BUY / SELL ledger (hypothetical)'); breakout_ledger(st,result['trades'],'stock_momentum_review_replay')
            st.subheader('Why entries failed'); _table(st,result['first_rejections'],mapping={'reason':'First blocking condition','count':'Bars'})
            with st.expander('All failed conditions (a bar can fail more than one)'):
                _table(st,result['all_rejections'],mapping={'reason':'Failed condition','count':'Bars'})
            st.subheader('Stock-by-stock results'); _table(st,result['per_symbol'],mapping={'symbol':'Ticker','bars':'Bars tested','setups':'Setups','runup':'Largest observed close run-up (%)','reason':'Most common rejection'})
            st.caption('Run-up is a hindsight descriptive measure from an earlier close to a later close in this sample, not a tradable return or proof the model could capture the move. The watchlist is a current research sample, not a point-in-time historical universe.')
            with st.expander('Near misses — only one condition failed'):
                _table(st,result['near'],mapping={'symbol':'Ticker','bar':'Candle close (CT)','price':'Price','reason':'Blocked by','rvol':'Relative volume','impulse':'Momentum (%)','score':'Score'},time_columns=('bar',))
    with st.expander('Fixed strategy settings'): st.json(dataclasses.asdict(BR))

BROWSER_SCANS_CACHE_VERSION = 'stock-momentum-durable-v3'
BROWSER_MODES = (BREAK_MODE, 'Stocks', STOCK_FAST_MODE, 'Crypto Intraday (Spot)', 'Futures Intraday', 'Futures Swing')

class BrowserScans:
    """One finite scan at a time per server. No unattended infinite worker loop.
    The browser fragment requests subsequent scans only while a session is active.
    """
    def __init__(self, stock_path=DB_PATH, futures_path=fut_DB, fast_path=FAST_DB, crypto_path=CRYPTO_DB, stock_fast_path=STOCK_FAST_DB, breakout_path=BR_DB):
        self.stock_fast_path=Path(stock_fast_path); self.breakout_path=Path(breakout_path)
        self.cache_version=BROWSER_SCANS_CACHE_VERSION
        self.stock_path=Path(stock_path); self.futures_path=Path(futures_path); self.fast_path=Path(fast_path); self.crypto_path=Path(crypto_path)
        self.lock=threading.Lock(); self.active=set()
        self.status={m:dict(state='Idle',message='Click Start Scan to load market data.',started=None,finished=None) for m in BROWSER_MODES}
        self.last_auto={}
    def snapshot(self,mode):
        with self.lock: return dict(self.status[mode]),mode if mode in self.active else ', '.join(sorted(self.active)) or None
    def _progress(self,mode,msg):
        with self.lock: self.status[mode]['message']=msg
    def request(self, mode, automatic=False):
        if mode not in self.status: raise ValueError('Unknown asset class')
        now=utc()
        # Automatic requests are limited to one per newly completed equity bar or
        # five-/fifteen-minute futures buckets, or one minute for crypto spot.
        # Retry explicitly with Start Scan.
        if automatic and mode=='Stocks' and not stock_window(now): return False
        if automatic and mode in (STOCK_FAST_MODE,BREAK_MODE):
            ss=session(now)
            if not ss or not ss[1]<=now<=ss[2]+pd.Timedelta(minutes=BR.max_age_minutes if mode==BREAK_MODE else FAST.max_age_minutes): return False
        # Crypto and futures retry on minute buckets, not just once per five-minute candle.
        # The ledger's per-bar decision key prevents repeated trades on a candle.
        # Stocks retry an incomplete scan every three minutes; full successful bars remain locked.
        key=iso(now.floor('3min' if mode in ('Stocks',BREAK_MODE) else '1min' if mode in ('Crypto Intraday (Spot)','Futures Intraday',STOCK_FAST_MODE) else '15min'))
        with self.lock:
            if mode in self.active: return False
            # Keep Yahoo scans serialized to avoid overloading its shared endpoint;
            # the independent Kraken scanner can run at the same time.
            if mode!='Crypto Intraday (Spot)' and any(x!='Crypto Intraday (Spot)' for x in self.active): return False
            if automatic and self.last_auto.get(mode)==key: return False
            if automatic and mode=='Stocks' and self.status[mode]['state']=='Complete' and self.status[mode].get('finished') and utc(self.status[mode]['finished'])>=latest_bar(now)+BAR+pd.Timedelta(seconds=R.lag_seconds) and 'DATA WARNING' not in self.status[mode]['message'] and 'too late' not in self.status[mode]['message']:
                return False
            self.last_auto[mode]=key; self.active.add(mode)
            self.status[mode]=dict(state='Scanning',message='Starting data retrieval…',started=iso(now),finished=None)
        thread=threading.Thread(target=self._run,args=(mode,),daemon=True,name='pinehurst-'+mode.lower())
        try: thread.start()
        except Exception as exc:
            with self.lock:
                self.active.discard(mode); self.status[mode].update(state='Error',message=str(exc),finished=iso(utc()))
            return False
        return True
    def _run(self,mode):
        _progress_local.callback=lambda msg:self._progress(mode,msg)
        path=self.breakout_path if mode==BREAK_MODE else self.stock_fast_path if mode==STOCK_FAST_MODE else self.crypto_path if mode=='Crypto Intraday (Spot)' else self.stock_path if mode=='Stocks' else self.fast_path if mode=='Futures Intraday' else self.futures_path
        state='Complete'; message='Scan complete'
        try:
            path.parent.mkdir(parents=True,exist_ok=True)
            with FileLock(str(path.resolve())+'.worker.lock',timeout=0):
                message=browser_breakout_scan(path,self.stock_path) if mode==BREAK_MODE else browser_stock_fast_scan(path,self.stock_path) if mode==STOCK_FAST_MODE else browser_crypto_scan(path) if mode=='Crypto Intraday (Spot)' else browser_stock_scan(path) if mode=='Stocks' else browser_fast_scan(path) if mode=='Futures Intraday' else browser_futures_scan(path)
                if 'DATA UNAVAILABLE' in message: state='No fresh data'
        except Timeout:
            state='Error'; message='Another scanner has this database locked. Stop the other scan, or retry after it finishes.'
        except Exception as exc:
            state='Error'; message=f'{type(exc).__name__}: {exc}'[:600]
        finally:
            _progress_local.callback=None
            with self.lock:
                self.status[mode].update(state=state,message=message,finished=iso(utc())); self.active.discard(mode)

# ===== Simple Central Time dashboard =====
CENTRAL = 'America/Chicago'

def ct_display(value):
    if value is None or value == '': return ''
    try:
        t = pd.Timestamp(value)
        if pd.isna(t): return ''
        if t.tzinfo is None: return str(value)  # dates, not instants
        return t.tz_convert(CENTRAL).strftime('%m/%d/%Y %I:%M:%S %p %Z')
    except (ValueError, TypeError, OverflowError): return str(value)

def ct_text(value):
    return re.sub(r'\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:\+00:00|Z)',lambda m:ct_display(m.group()),str(value))

def display_frame(records, mapping=None, time_columns=()):
    df = records.copy() if isinstance(records,pd.DataFrame) else pd.DataFrame(records)
    if mapping is not None: df=df.reindex(columns=list(mapping))
    for k in time_columns:
        if k in df: df[k]=df[k].map(ct_display)
    if mapping is not None: df=df.rename(columns=mapping)
    return df

def _table(st, records, cols=None, time_columns=(), mapping=None):
    df=display_frame(records,mapping or ({k:k for k in cols} if cols else None),time_columns)
    if df.empty: st.caption('No records yet.')
    else: st.dataframe(df,hide_index=True,use_container_width=True)
    return df

def trade_ledger(c, futures=False):
    """One row per position/trade, with actual stock paper fills or futures references."""
    if futures:
        records=rows(c,'SELECT symbol,entry_time,entry_price,exit_time,exit_price,exit_reason FROM model_trades ORDER BY entry_time DESC,id DESC')
    else:
        records=rows(c,'SELECT symbol,qty,entry_time,entry AS entry_price,exit_time,exit AS exit_price,pnl,reason AS exit_reason FROM trades UNION ALL SELECT symbol,qty,entry_time,entry AS entry_price,NULL,NULL,NULL,NULL FROM positions ORDER BY entry_time DESC')
    for r in records:
        r['status']='CLOSED' if r['exit_time'] else 'OPEN'
        r['return_pct']=round((r['exit_price']/r['entry_price']-1)*100,4) if r['exit_price'] is not None else None
    keys={'symbol':'Ticker','status':'Status'}
    if not futures: keys['qty']='Shares'
    keys.update({'entry_time':'Buy Date & Time (CT)','entry_price':'Buy Price','exit_time':'Sell Date & Time (CT)','exit_price':'Sell Price','return_pct':'Price Return (%)'})
    if not futures: keys['pnl']='Net P&L ($)'
    keys['exit_reason']='Exit Reason'
    return display_frame(records,keys,('entry_time','exit_time'))

def show_ledger(st,c,futures=False):
    st.subheader('BUY / SELL Trade Ledger')
    if futures: st.caption('Model reference trades only. Date/time is when the model observed a new signal; price is that completed candle’s close. No contract fills, margin, multiplier, rollover adjustment or trading costs.')
    else: st.caption('Simulated stock fills including modeled slippage; net P&L includes modeled fees.')
    df=trade_ledger(c,futures)
    if df.empty: st.info('No trades recorded yet. WAIT does not create a trade. New trades will appear when the model qualifies an entry.')
    else:
        st.dataframe(df,hide_index=True,use_container_width=True)
        st.download_button('Download trade ledger',df.to_csv(index=False),('futures' if futures else 'stocks')+'_trade_ledger_CT.csv',key='ledger_'+str(futures))
    return df

def show_stocks(st,path):
    c=db(path)
    try:
        p=rows(c,'SELECT * FROM positions ORDER BY symbol'); n=rows(c,'SELECT * FROM nav ORDER BY time DESC LIMIT 1'); cash=float(get(c,'cash'))
        a,b,d,e=st.columns(4)
        a.metric('Paper account value',f'${n[0]["equity"]:,.2f}' if n else f'${cash:,.2f}' if not p else 'Unmarked')
        b.metric('Cash',f'${cash:,.2f}'); d.metric('Open positions',f'{len(p)}/{R.max_positions}'); e.metric('New entries','PAUSED' if get(c,'paused')=='1' else 'Enabled')
        if n: st.caption('Last valuation: '+ct_display(n[0]['time']))
        pending=c.execute("SELECT count(*) FROM orders WHERE status='PENDING'").fetchone()[0]
        if pending: st.info(f'{pending} paper order(s) queued; fills require the next scheduled completed bar.')
        diag=get(c,'web_stock_diagnostics')
        if diag:
            info=json.loads(diag)
            st.caption(f"Last decision check: {ct_display(info['time'])} | {info['assessed']}/{info['ranked']} ranked stocks with usable technical data")
            if info['gates']: st.warning('Entry blocked: '+'; '.join(info['gates']))
            if info['missing']: st.caption('Missing/stale technical data: '+', '.join(info['missing']))
        last_event=c.execute("SELECT detail,time FROM events WHERE kind='RANK_ERROR' ORDER BY id DESC LIMIT 1").fetchone()
        if last_event and (not diag or json.loads(diag).get('rank_error')): st.warning('Ranking error: '+last_event['detail'])
        latest_candidate=c.execute('SELECT max(bar) FROM candidates').fetchone()[0]
        if latest_candidate:
            reasons=rows(c,'SELECT reason,COUNT(*) AS count FROM candidates WHERE bar=? GROUP BY reason ORDER BY count DESC',(latest_candidate,))
            with st.expander('Why stock trades were blocked'): _table(st,reasons,mapping={'reason':'Reason','count':'Stocks'})
        if get(c,'paused')=='1':
            if st.button('Enable simulated buys',key='web_stock_enable'):
                pause(c,False); st.rerun()
        elif st.button('Pause simulated buys',key='web_stock_pause'):
            pause(c,True); st.rerun()
        if not stock_window(utc()): st.info('Stock market closed or outside the decision window. Research only; no new paper fills.')
        show_ledger(st,c)
        st.subheader('Top 10 stock opportunities')
        prev=None
        if c.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='web_stock_preview'").fetchone():
            r=c.execute('SELECT payload FROM web_stock_preview ORDER BY id DESC LIMIT 1').fetchone()
            if r: prev=json.loads(r[0])
        if prev:
            stale=(utc()-utc(prev['bar'])>pd.Timedelta(minutes=R.bar_age_minutes)) or not stock_window(utc())
            st.caption(f"Candle closed: {ct_display(prev['bar'])} | Daily ranking: {prev['day']}")
            if stale: st.warning('Historical/stale research observations; not live signals.')
            cols=['Rank','Ticker','Score','Price','Research signal','Reason']
            shortlist=[r for r in prev['records'] if r['Ticker'] in prev['selected']]
            if shortlist: _table(st,shortlist,cols)
            else: st.info('No qualified buy setup at the last scan. Cash is allowed.')
            with st.expander('All evaluated stocks and reasons'): _table(st,prev['records'],cols)
        else: st.info('Click Start Scan to load stock opportunities.')
        with st.expander('Current holdings'):
            _table(st,p,mapping={'symbol':'Ticker','qty':'Shares','entry':'Buy Price','entry_time':'Buy Date & Time (CT)','stop':'Protective Stop','sector':'Sector'},time_columns=('entry_time',))
        with st.expander('Order history (including pending orders)'):
            orders=_table(st,rows(c,'SELECT * FROM orders ORDER BY created DESC LIMIT 500'),mapping={'symbol':'Ticker','side':'Action','qty':'Shares','status':'Status','created':'Order Date & Time (CT)','scheduled':'Scheduled Time (CT)','fill':'Fill Price','fill_time':'Fill Date & Time (CT)','reason':'Reason'},time_columns=('created','scheduled','fill_time'))
            if not orders.empty: st.download_button('Download orders',orders.to_csv(index=False),'stock_orders_CT.csv',key='web_stock_orders_dl')
        with st.expander('Performance'):
            trades=pd.DataFrame(rows(c,'SELECT * FROM trades ORDER BY exit_time DESC'))
            if not trades.empty:
                a,b,d=st.columns(3); a.metric('Closed trades',len(trades)); b.metric('Net realized P&L',f'${trades.pnl.sum():,.2f}'); d.metric('Win rate',f'{(trades.pnl>0).mean():.1%}')
            else: st.caption('No closed trades yet.')
            nav=pd.DataFrame(rows(c,'SELECT * FROM nav ORDER BY time'))
            if not nav.empty:
                st.line_chart(nav.assign(time=pd.to_datetime(nav.time,utc=True).dt.tz_convert(CENTRAL).dt.tz_localize(None)).set_index('time').equity)
                st.caption('Chart times: Central Time.')
                st.download_button('Download valuation history',display_frame(nav,None,('time',)).to_csv(index=False),'stock_equity_CT.csv',key='web_stock_nav_dl')
        with st.expander('Daily ranking and technical details'):
            meta=rows(c,'SELECT * FROM rank_meta ORDER BY day DESC LIMIT 1')
            if meta:
                m=meta[0]; st.caption(f"As of {m['day']} | {m['covered']:,}/{m['total']:,} symbols | {m['eligible']:,} liquid candidates | Market regime: {'Bullish' if m['regime'] else 'Not bullish'}")
                _table(st,rows(c,'SELECT rank,symbol,ROUND(score,2) AS score,ROUND(price,4) AS price FROM ranks WHERE day=? ORDER BY rank LIMIT 50',(m['day'],)))
            bar=c.execute('SELECT max(bar) FROM candidates').fetchone()[0]
            if bar:
                st.caption('Last decision candle closed: '+ct_display(utc(bar)+BAR))
                _table(st,rows(c,'SELECT rank,symbol,ROUND(score,2) AS score,sector,status,reason FROM candidates WHERE bar=? ORDER BY rank',(bar,)))
            st.caption('Fixed strategy; no automatic optimizer.'); st.json(dataclasses.asdict(R))
    finally: c.close()

def show_futures(st,path):
    c=fut_db(path)
    try:
        row=c.execute('SELECT payload FROM snapshots ORDER BY id DESC LIMIT 1').fetchone()
        snap=json.loads(row[0]) if row else None
        a,b,d=st.columns(3); a.metric('Markets',len({p[3] for p in fut_PRODUCTS})); b.metric('Open model positions',c.execute('SELECT count(*) FROM model_trades WHERE exit_time IS NULL').fetchone()[0]); d.metric('Qualified setups',len(snap['selected']) if snap else 0)
        show_ledger(st,c,True)
        if not snap:
            st.info('Click Start Scan to load futures data.'); return
        st.caption(f"Last scan: {ct_display(snap['observed'])} | Coverage: {snap['daily_families']}/{snap['total_families']} markets")
        if utc()-fut_utc(snap['observed'])>pd.Timedelta(minutes=fut_R.stale_minutes): st.warning('Previous research scan is stale; not live signals.')
        if not snap['coverage_pass']: st.warning('Insufficient daily coverage; new setups are blocked.')
        df=pd.DataFrame(snap['records'])
        if 'model_action' not in df: df['model_action']='—'  # previous release snapshot, no inferred trade
        mapping={'rank':'Rank','symbol':'Ticker','name':'Market','score':'Score','price':'Price','bar':'Candle Closed (CT)','model_action':'Model Action','status':'Signal','reason':'Reason'}
        st.subheader('Top 10 futures opportunities')
        chosen=df[df.selected].sort_values('rank')
        if chosen.empty: st.info('No qualified buy setup at the last scan.')
        else: _table(st,chosen,mapping=mapping,time_columns=('bar',))
        st.subheader('All futures markets')
        category=st.selectbox('Category',['All']+sorted(df.category.unique()),key='web_fut_cat')
        shown=df if category=='All' else df[df.category==category]
        _table(st,shown.sort_values(['rank','symbol'],na_position='last'),mapping=mapping,time_columns=('bar',))
        st.download_button('Download scan',display_frame(df,mapping,('bar',)).to_csv(index=False),'futures_scan_CT.csv',key='web_fut_dl')
        with st.expander('Signal history (including WAIT)'):
            hist=_table(st,pd.read_sql_query('SELECT symbol,bar,observed,status,detail FROM signals ORDER BY observed DESC,bar DESC LIMIT 500',c),mapping={'symbol':'Ticker','bar':'Candle Closed (CT)','observed':'Scan Date & Time (CT)','status':'Signal','detail':'Reason'},time_columns=('bar','observed'))
            if not hist.empty: st.download_button('Download signal history',hist.to_csv(index=False),'futures_signals_CT.csv',key='web_fut_hist')
        with st.expander('Fixed futures research rules'): st.json(dataclasses.asdict(fut_R))
    finally: c.close()

def show_ib_live(st):
    st.subheader('IBKR Live Futures — read-only research')
    st.info('Run this mode on the same computer as IB Gateway or TWS. Streamlit Community Cloud cannot reach your PC via localhost. Use the included Windows launcher. No broker orders are sent.')
    st.caption(f'{len(IB_PRODUCTS)} major markets • actual dated contracts • live quote verification • fixed 5-minute entry/exit rules • separate Central Time reference ledger')
    if Path.home().as_posix().startswith('/home/appuser'):
        st.warning('Cloud host detected. A Gateway on your Windows PC is not reachable from this page. Open the local launcher/dashboard for IBKR prices.')
    @st.cache_resource(show_spinner=False)
    def ib_stream_manager_v1(): return IBStreaming()
    stream=ib_stream_manager_v1()
    @st.fragment(run_every='5s')
    def panel():
        stream.touch()
        state=stream.snapshot()
        port=st.selectbox('Paper API connection',[4002,7497],format_func=lambda p:'IB Gateway (4002)' if p==4002 else 'Trader Workstation (7497)',disabled=state['active'],key='ib_paper_port')
        a,b=st.columns(2)
        if a.button('Connect & Start Scan',type='primary',disabled=state['active']): stream.start(port)
        if b.button('Stop IBKR feed',disabled=not state['active']): stream.stop()
        state=stream.snapshot()
        if state['state']=='Error': st.error(state['message'])
        elif state['state']=='No fresh data': st.warning(state['message'])
        elif state['state']=='Streaming': st.success(state['message'])
        else: st.info(state['message'])
        if state['finished']: st.caption('Last update: '+ct_display(state['finished']))
        if not state['active']: st.warning('Feed is not connected. Existing ledger is historical only; no new decisions.')
        try: show_fast_futures(st,stream.path,ib_live=True)
        except Exception as exc: st.error('Ledger unavailable: '+str(exc))
    panel()


def breakout_storage_panel(st,path):
    if not breakout_cloud_host() and not breakout_dsn(): return True
    if breakout_dsn():
        try:
            if breakout_remote_exists():
                # The dashboard and scanner each validate the journal on access.
                st.caption('Momentum ledger: permanent storage connected.')
                return True
        except MomentumStorageError as exc:
            st.error('Momentum database connection: '+str(exc))
            st.caption('Scanning is blocked; no empty ledger has been created.')
            return False
        except Exception as exc:
            st.error('Momentum database connection: '+breakout_connection_hint(exc))
            st.caption('Scanning is blocked; no empty ledger has been created.')
            return False
        st.success('Permanent database connection successful.')
        st.warning('No permanent momentum ledger has been initialized. Restore the original history before starting a new journal.')
    else:
        st.error('Momentum trading paused: this cloud host has temporary storage. Set PINEHURST_MOMENTUM_DATABASE_URL in Streamlit Secrets. No new buys or sells until permanent storage is ready.')
    try: local=breakout_read_local(path)
    except Exception:
        local=None; st.error('Existing local ledger could not be reconciled; retain its original file for recovery.')
    if local is not None:
        n=len(local['tables']['trades']); closed=sum(bool(p['exit_time']) for p in local['tables']['trades'])
        st.info(f'Local backup available: {n-closed} open, {closed} closed. Save this backup before rebooting.')
        st.download_button('Download existing local ledger backup',json.dumps(local,allow_nan=False),file_name='pinehurst_momentum_backup.json',mime='application/json',key='br_local_backup')
    if not breakout_dsn(): return False
    with st.expander('Restore or initialize permanent ledger',expanded=True):
        upload=st.file_uploader('Restore a previously downloaded full momentum JSON backup',type=['json'],key='br_restore')
        if upload is not None and st.button('Restore this backup',key='br_restore_confirm'):
            try:
                breakout_initialize_remote(json.loads(upload.getvalue())); st.rerun()
            except MomentumStorageError as exc: st.error(str(exc))
            except Exception: st.error('Restore failed. Existing data has not been overwritten.')
        if local is not None and st.button('Migrate existing local ledger',key='br_migrate'):
            try: breakout_initialize_remote(local); st.rerun()
            except MomentumStorageError as exc: st.error(str(exc))
            except Exception: st.error('Migration failed. Existing data has not been overwritten.')
        if st.checkbox('I understand a new ledger does not recover missing positions or past trades.',key='br_new_ack'):
            if st.button('Explicitly start a NEW empty ledger',key='br_new'):
                try: breakout_initialize_remote(); st.rerun()
                except MomentumStorageError as exc: st.error(str(exc))
                except Exception: st.error('Initialization failed. Existing data has not been overwritten.')
    return False

def main():
    import streamlit as st
    try:
        secret=st.secrets.get(BR_STORAGE_ENV,'')
        if secret: os.environ[BR_STORAGE_ENV]=str(secret)
    except (FileNotFoundError,KeyError): pass
    except Exception: pass
    st.set_page_config(page_title='Pinehurst Capital | Quant Research',layout='wide')
    st.title('Pinehurst Capital')
    st.subheader('Institutional Quant Auto-Trader')
    st.caption('Central Time (CST/CDT) • Fixed strategy • No broker orders')
    st.info('Choose Stocks Momentum (5–10% targets) for larger short-term breakouts, Stocks Intraday for the old scalp research, or Stocks (Swing) for the original paper account. Choose IBKR Live Futures for entitled streaming prices on the same machine as Gateway, Crypto Intraday for spot research, or Yahoo futures for delayed research. No broker orders.')
    with st.expander('Important: research, simulation and storage'):
        st.write('Stock trades are forward paper simulations, not live trades or a historical backtest. Futures record forward-only model reference trades, not actual or executable contract fills. Continuous prices can change at rollover; returns are unlevered price changes, not futures account returns. Crypto Intraday uses Kraken USD spot candles (not CME futures) and a separate reference ledger. It polls approximately every minute, evaluates completed five-minute candles only, and blocks stale prices. Automatic scanning works while an active Streamlit session requests scans; it is not unattended 24/7 trading. Keep this app private because the server database is shared across viewers. Community Cloud storage is not guaranteed to survive redeployment or restart; export your history regularly. Yahoo coverage and strategy profitability are not guaranteed.')
    # Older cached managers can survive a source reload. A new factory
    # name and explicit schema key invalidate that object without clearing trade DBs.
    @st.cache_resource(show_spinner=False)
    def scans_four_modes_v1(schema_version):
        return BrowserScans()
    manager=scans_four_modes_v1(BROWSER_SCANS_CACHE_VERSION)
    if (getattr(manager,'cache_version',None)!=BROWSER_SCANS_CACHE_VERSION
            or set(getattr(manager,'status',{}))!=set(BROWSER_MODES)
            or not hasattr(manager,'fast_path') or not hasattr(manager,'crypto_path') or not hasattr(manager,'stock_fast_path') or not hasattr(manager,'breakout_path')):
        scans_four_modes_v1.clear()
        manager=scans_four_modes_v1(BROWSER_SCANS_CACHE_VERSION)
    # A widget from the previous release can also hold the obsolete Futures label.
    if st.session_state.get('web_mode') not in (*BROWSER_MODES,IB_MODE):
        st.session_state['web_mode']='Futures Swing' if st.session_state.get('web_mode')=='Futures' else BREAK_MODE
    mode=st.radio('Asset class',list(BROWSER_MODES)+[IB_MODE],horizontal=True,key='web_mode',format_func=lambda m:'Futures Intraday (Yahoo Research)' if m=='Futures Intraday' else 'Stocks (Swing)' if m=='Stocks' else m)
    if mode==IB_MODE:
        show_ib_live(st)
        return
    @st.fragment(run_every='5s')
    def dashboard():
        if mode==BREAK_MODE and not breakout_storage_panel(st,manager.breakout_path):
            if not breakout_dsn() and Path(manager.breakout_path).is_file():
                try: show_breakout(st,manager.breakout_path)
                except Exception: st.warning('Existing ledger unavailable; missing records are not treated as closed trades.')
            return
        auto=st.checkbox('Continue scanning automatically while this page is open',value=True,key='web_auto_'+mode)
        status,active=manager.snapshot(mode)
        combined=False if mode in (STOCK_FAST_MODE,BREAK_MODE) else st.checkbox('Also scan stock swing and crypto together',value=False,key='web_combined_'+mode)
        manual=st.button('Start Scan',type='primary',disabled=active==mode,key='web_start_'+mode)
        if manual:
            st.session_state['web_armed_'+mode]=True
            manager.request(mode)
        armed=st.session_state.get('web_armed_'+mode,False)
        if auto and armed and not manual:
            manager.request(mode,automatic=True)
        if combined and armed and (auto or manual) and mode not in (STOCK_FAST_MODE,BREAK_MODE):
            for other in ('Stocks','Crypto Intraday (Spot)'):
                if other!=mode:
                    manager.request(other,automatic=True)
        if combined and armed and mode not in (STOCK_FAST_MODE,BREAK_MODE):
            for other in ('Stocks','Crypto Intraday (Spot)'):
                if other!=mode:
                    report,_=manager.snapshot(other)
                    st.caption(f"{other}: {report['state']} — {ct_text(report['message'])}")
        status,active=manager.snapshot(mode)
        if status['state']=='Scanning': st.info('Scanning — '+ct_text(status['message']))
        elif status['state']=='Error': st.error('Scan failed — '+ct_text(status['message']))
        elif status['state']=='No fresh data': st.warning(ct_text(status['message']))
        elif status['state']=='Complete': st.success(ct_text(status['message']))
        else: st.caption(ct_text(status['message']))
        if active and active!=mode: st.caption(f'Other scanner active: {active}. Yahoo scans are serialized; Kraken runs independently.')
        if status['finished']: st.caption('Last scan finished: '+ct_display(status['finished']))
        try:
            if mode==BREAK_MODE: show_breakout(st,manager.breakout_path)
            elif mode=='Stocks': show_stocks(st,manager.stock_path)
            elif mode==STOCK_FAST_MODE: show_fast_futures(st,manager.stock_fast_path,stock_fast=True)
            elif mode=='Crypto Intraday (Spot)': show_fast_futures(st,manager.crypto_path,spot=True)
            elif mode=='Futures Intraday': show_fast_futures(st,manager.fast_path)
            else: show_futures(st,manager.futures_path)
        except Exception as exc: st.error(f'Dashboard data unavailable: {exc}')
    dashboard()

if __name__=='__main__': main()
