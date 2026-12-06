"""Pinehurst fixed-version long-only research / local paper engine. No broker orders.
Run a single worker on a durable disk; Streamlit is a read-only monitor + entry pause.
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
        allow_buy=bool(not rank_error and rm and rm['regime'] and complete and bench and bench['hour'] and bench['four'] and get(c,'paused')=='0' and session_open+pd.Timedelta(minutes=60)<=now<session_close-pd.Timedelta(minutes=45))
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
            elif not allow_buy or get(c,'paused')!='0': reason='Market/data/entry-pause gate'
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
            c.execute('INSERT OR IGNORE INTO decisions VALUES(?,?,?,?,?)',(sym,iso(expected),RULE_ID,status,reason))
            c.execute('INSERT OR IGNORE INTO candidates VALUES(?,?,?,?,?,?,?)',(iso(expected),sym,x['rank'],x['score'],sector,status,reason))
        put(c,'last_cycle',iso(now)); put(c,'last_bar',iso(expected)); put(c,'last_status','OK' if complete and not rank_error else 'DATA WARNING: '+(rank_error or 'Held quote stale')); put(c,'fresh_positions',int(complete))
    return f'Processed {iso(expected)}; {len(shortlist)} intraday candidates; {len(occupied)} allocated/pending; {get(c,"last_status")}'

def ibkr_readonly(host='127.0.0.1',port=7497,client_id=181):
    """Never submits/cancels broker orders. No paper-account inference from port."""
    import asyncio
    try: asyncio.get_event_loop()
    except RuntimeError: asyncio.set_event_loop(asyncio.new_event_loop())
    from ib_insync import IB
    ib=IB()
    try:
        ib.connect(host,int(port),clientId=int(client_id),readonly=True,timeout=8)
        return {'accounts':ib.managedAccounts(),'positions':[dict(account=p.account,symbol=p.contract.symbol,qty=float(p.position),cost=float(p.avgCost)) for p in ib.positions()]}
    finally: ib.disconnect()

def _render_stocks_dashboard(st,path=DB_PATH):
    st.header('Institutional Quant Auto-Trader'); st.caption('Fixed-version long-only research engine • LOCAL simulated orders only • IBKR read-only')
    st.warning('Research configuration, not a validated profitable strategy. Orders are simulated, not sent to IBKR. Start the independent worker on the same durable database. Entry pause is ON on a fresh database.')
    try: c=db(path)
    except Exception as e: st.error(str(e)); return
    try:
        st.caption(f'Strategy {R.version} | {RULE_ID} | Database: {path}')
        p=rows(c,'SELECT * FROM positions ORDER BY symbol'); orders=rows(c,'SELECT * FROM orders ORDER BY created DESC LIMIT 500'); n=rows(c,'SELECT * FROM nav ORDER BY time DESC LIMIT 1'); last=get(c,'last_cycle','Never')
        a,b,d,e=st.columns(4); a.metric('Simulated NAV (last complete mark)',f'${n[0]["equity"]:,.2f}' if n else 'Not marked'); b.metric('Cash',f'${float(get(c,"cash")):,.2f}'); d.metric('Open positions',len(p)); e.metric('Entry gate','PAUSED' if get(c,'paused')=='1' else 'Enabled')
        st.write('Last worker heartbeat:',last,' | ',get(c,'last_status','No scans yet'))
        if last!='Never' and utc()-utc(last)>pd.Timedelta(minutes=30): st.warning('Worker heartbeat is older than 30 minutes; may be offline or outside market hours.')
        x,y,z=st.columns(3)
        if x.button('Pause new entries',key='pqat_pause'): pause(c,True); st.rerun()
        confirmed=y.checkbox('Enable local simulation only',key='pqat_confirm')
        if z.button('Resume simulated entries',disabled=not confirmed,key='pqat_resume'): pause(c,False); st.rerun()
        with st.expander('Frozen strategy parameters',expanded=False): st.json(dataclasses.asdict(R)); st.caption('No sliders or auto-optimizer. Change source version and start a new DB only after validation.')
        st.subheader('Broad-market ranking'); rank_meta=rows(c,'SELECT * FROM rank_meta ORDER BY day DESC LIMIT 1')
        if rank_meta:
            m=rank_meta[0]; st.write(m); top=rows(c,'SELECT rank,symbol,ROUND(score,2) AS score,trend,ROUND(rs*100,2) AS relative_strength_pct,ROUND(vol*100,2) AS volatility_pct FROM ranks WHERE day=? ORDER BY rank LIMIT 50',(m['day'],)); st.dataframe(pd.DataFrame(top),hide_index=True,use_container_width=True)
        else: st.info('No daily ranking snapshot. Run the worker rank command.')
        st.subheader('High-conviction candidate review (maximum 20 evaluated / 10 held)'); bar=c.execute('SELECT max(bar) FROM candidates').fetchone()[0]
        if bar: st.dataframe(pd.DataFrame(rows(c,'SELECT rank,symbol,ROUND(score,2) AS score,sector,status,reason FROM candidates WHERE bar=? ORDER BY rank',(bar,))),hide_index=True,use_container_width=True)
        st.subheader('Persistent simulated holdings'); st.dataframe(pd.DataFrame(p),hide_index=True,use_container_width=True)
        st.subheader('Simulated order ledger'); st.dataframe(pd.DataFrame(orders),hide_index=True,use_container_width=True)
        trades=pd.DataFrame(rows(c,'SELECT * FROM trades ORDER BY exit_time DESC')); st.subheader('Closed simulated trades'); st.dataframe(trades,hide_index=True,use_container_width=True)
        if not trades.empty:
            wins=trades.pnl[trades.pnl>0].sum(); losses=-trades.pnl[trades.pnl<0].sum(); st.write({'closed_trades':len(trades),'win_rate_pct':round((trades.pnl>0).mean()*100,2),'net_realized_pnl':round(trades.pnl.sum(),2),'profit_factor':round(wins/losses,2) if losses else None,'mean_pnl':round(trades.pnl.mean(),2)})
            st.download_button('Download simulated trades',trades.to_csv(index=False),'pinehurst_paper_trades.csv',key='pqat_dl')
        nav=pd.DataFrame(rows(c,'SELECT * FROM nav ORDER BY time')); 
        if not nav.empty: st.line_chart(nav.set_index(pd.to_datetime(nav.time,utc=True))['equity']); st.caption('Forward paper marks only; no fabricated historical backtest.')
        with st.expander('Audit log'): st.dataframe(pd.DataFrame(rows(c,'SELECT * FROM events ORDER BY id DESC LIMIT 200')),hide_index=True,use_container_width=True)
        with st.expander('IBKR read-only connectivity'):
            st.caption('Run Streamlit on the same machine as TWS/Gateway for localhost. This does not sync or submit orders. No live-order switch exists.')
            host=st.text_input('Host',value='127.0.0.1',key='pqat_host'); port=st.number_input('Port',min_value=1,max_value=65535,value=7497,key='pqat_port')
            if st.button('Test read-only connection',key='pqat_ib'):
                try: st.write(ibkr_readonly(host,port))
                except Exception as e: st.error(str(e))
        if st.button('Refresh monitor',key='pqat_refresh'): st.rerun()
    finally: c.close()

def render_dashboard(st,path=DB_PATH):
    """Choose asset class without changing the equity strategy or database."""
    mode=st.radio('Auto-Trader asset class', ['Stocks','Futures'],horizontal=True,key='pqat_asset_class')
    if mode=='Stocks':
        _render_stocks_dashboard(st,path)
    else:
        from pinehurst_futures import render_dashboard as futures_dashboard
        futures_dashboard(st)

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('command',choices=['rank','once','run','pause','resume','status']); p.add_argument('--db',default=str(DB_PATH)); p.add_argument('--universe',help='Optional CSV with symbol column; no silent fallback'); p.add_argument('--confirm-local-simulation',action='store_true'); args=p.parse_args(); c=db(args.db)
    try:
        if args.command=='rank': print(ensure_ranks(c,utc(),args.universe)); return
        if args.command=='pause': pause(c,True); return
        if args.command=='resume':
            if not args.confirm_local_simulation: p.error('Explicit --confirm-local-simulation required')
            pause(c,False); return
        if args.command=='status': print({x['key']:x['value'] for x in rows(c,'SELECT * FROM meta')}); return
        # OS-backed lock is automatically released even after an unexpected process exit.
        with FileLock(str(Path(args.db).expanduser().resolve())+'.worker.lock',timeout=0):
            if args.command=='once': print(cycle(c,args.universe)); return
            last_rank_attempt=None
            while True:
                try:
                    now=utc(); sess=session(now)
                    if sess and sess[1]-pd.Timedelta(hours=3)<=now<sess[1] and (last_rank_attempt is None or now-last_rank_attempt>pd.Timedelta(minutes=15)):
                        last_rank_attempt=now; ensure_ranks(c,now,args.universe)
                    print(iso(utc()),cycle(c,args.universe),flush=True)
                except Exception as e:
                    event(c,'WORKER_ERROR',str(e)); print('Worker error:',e,flush=True); time.sleep(120)
                time.sleep(45)
    finally: c.close()

if __name__=='__main__': main()
