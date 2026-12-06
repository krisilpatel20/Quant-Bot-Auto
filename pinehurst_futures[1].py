"""Independent futures research monitor. Continuous Yahoo series are NOT tradable contracts.
No positions, margin accounting, simulated fills, or broker orders are generated here.
"""
from __future__ import annotations
import argparse, dataclasses, hashlib, json, os, sqlite3, time
from pathlib import Path
import numpy as np
import pandas as pd
from filelock import FileLock, Timeout

# Provider aliases, not exchange contract IDs or expiration-specific contracts.
# A failed alias is reported, never substituted with spot/ETF data.
PRODUCTS = (
 ('GC=F','Gold','Metals','gold'),('MGC=F','Micro Gold','Metals','gold'),
 ('SI=F','Silver','Metals','silver'),('SIL=F','Micro Silver','Metals','silver'),
 ('HG=F','Copper','Metals','copper'),('MHG=F','Micro Copper','Metals','copper'),
 ('PL=F','Platinum','Metals','platinum'),('PA=F','Palladium','Metals','palladium'),
 ('CL=F','WTI Crude Oil','Energy','wti'),('MCL=F','Micro WTI','Energy','wti'),
 ('BZ=F','Brent Crude Oil','Energy','brent'),('NG=F','Natural Gas','Energy','natgas'),
 ('MNG=F','Micro Natural Gas','Energy','natgas'),('RB=F','RBOB Gasoline','Energy','gasoline'),
 ('HO=F','ULSD / Heating Oil','Energy','heatingoil'),
 ('ES=F','E-mini S&P 500','Equity indexes','sp500'),('MES=F','Micro S&P 500','Equity indexes','sp500'),
 ('NQ=F','E-mini Nasdaq 100','Equity indexes','nasdaq'),('MNQ=F','Micro Nasdaq 100','Equity indexes','nasdaq'),
 ('YM=F','E-mini Dow','Equity indexes','dow'),('MYM=F','Micro Dow','Equity indexes','dow'),
 ('RTY=F','E-mini Russell 2000','Equity indexes','russell'),('M2K=F','Micro Russell 2000','Equity indexes','russell'),
 ('NKD=F','Nikkei 225 USD','Equity indexes','nikkei'),('VX=F','VIX Futures','Volatility','vix'),
 ('BTC=F','Bitcoin Futures','Crypto','bitcoin'),('MBT=F','Micro Bitcoin','Crypto','bitcoin'),
 ('ETH=F','Ether Futures','Crypto','ether'),('MET=F','Micro Ether','Crypto','ether'),
 ('SOL=F','Solana Futures','Crypto','sol'),('MSL=F','Micro Solana','Crypto','sol'),
 ('XRP=F','XRP Futures','Crypto','xrp'),('MXP=F','Micro XRP','Crypto','xrp'),
 ('MAV=F','Micro Avalanche','Crypto','avax'),('LNK=F','Chainlink Futures','Crypto','link'),('XLM=F','Lumens Futures','Crypto','xlm'),
 ('ZC=F','Corn','Agriculture','corn'),('ZW=F','Chicago Wheat','Agriculture','wheat'),
 ('KE=F','KC Wheat','Agriculture','kcwheat'),('ZS=F','Soybeans','Agriculture','soybeans'),
 ('ZM=F','Soybean Meal','Agriculture','soymeal'),('ZL=F','Soybean Oil','Agriculture','soyoil'),
 ('ZO=F','Oats','Agriculture','oats'),('ZR=F','Rough Rice','Agriculture','rice'),
 ('KC=F','Coffee','Soft commodities','coffee'),('SB=F','Sugar','Soft commodities','sugar'),
 ('CC=F','Cocoa','Soft commodities','cocoa'),('CT=F','Cotton','Soft commodities','cotton'),
 ('OJ=F','Orange Juice','Soft commodities','orangejuice'),
 ('LE=F','Live Cattle','Livestock','cattle'),('GF=F','Feeder Cattle','Livestock','feeder'),('HE=F','Lean Hogs','Livestock','hogs'),
 ('6E=F','Euro FX','Currencies','eur'),('6J=F','Japanese Yen','Currencies','jpy'),
 ('6B=F','British Pound','Currencies','gbp'),('6A=F','Australian Dollar','Currencies','aud'),
 ('6C=F','Canadian Dollar','Currencies','cad'),('6S=F','Swiss Franc','Currencies','chf'),
 ('6N=F','New Zealand Dollar','Currencies','nzd'),('6M=F','Mexican Peso','Currencies','mxn'),
 ('DX=F','US Dollar Index','Currencies','dxy'),
 ('ZT=F','2-Year Treasury','Interest rates','2y'),('ZF=F','5-Year Treasury','Interest rates','5y'),
 ('ZN=F','10-Year Treasury','Interest rates','10y'),('ZB=F','30-Year Treasury Bond','Interest rates','30y'),
 ('UB=F','Ultra Treasury Bond','Interest rates','ultrabond'),('SR3=F','3-Month SOFR','Interest rates','sofr'),
 ('SR1=F','1-Month SOFR','Interest rates','sofr1'),('30Y=F','30-Year Yield','Interest rates','yield30'),('CSC=F','Cash-Settled Cheese','Livestock','cheese'),
)
@dataclasses.dataclass(frozen=True)
class Rules:
    version:str='PINEHURST-FUTURES-1.0-research'
    fast:float=.34
    slow:float=.055
    rail_mult:float=1.35
    confirm:int=5
    warmup:int=260
    lag_seconds:int=90
    stale_minutes:int=22
    min_score:float=75.
    max_candidates:int=10
    max_category:int=2
    max_extension_atr:float=3.
    max_daily_age:int=4
    daily_min_bars:int=120
    min_daily_volume:float=100.
R=Rules()
RULE_ID=hashlib.sha256(json.dumps([dataclasses.asdict(R),PRODUCTS],sort_keys=True).encode()).hexdigest()[:16]
DB=Path(os.getenv('PINEHURST_FUTURES_DB',str(Path.home()/'.pinehurst_autotrader'/'futures_research.sqlite3'))).expanduser()
BAR=pd.Timedelta(minutes=15)
COLS=['open','high','low','close','volume']

def utc(t=None):
    t=pd.Timestamp.now(tz='UTC') if t is None else pd.Timestamp(t)
    if t.tzinfo is None: raise ValueError('Timezone-aware timestamp required')
    return t.tz_convert('UTC')
def db(path=DB):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    c=sqlite3.connect(path,timeout=30,isolation_level=None); c.row_factory=sqlite3.Row
    c.execute('PRAGMA journal_mode=WAL'); c.execute('PRAGMA busy_timeout=30000')
    c.executescript('''CREATE TABLE IF NOT EXISTS meta(k TEXT PRIMARY KEY,v TEXT);
    CREATE TABLE IF NOT EXISTS snapshots(id INTEGER PRIMARY KEY AUTOINCREMENT, observed TEXT NOT NULL, payload TEXT NOT NULL);
    CREATE TABLE IF NOT EXISTS signals(symbol TEXT,bar TEXT,rule TEXT,observed TEXT,status TEXT,detail TEXT,PRIMARY KEY(symbol,bar,rule));''')
    c.execute('INSERT OR IGNORE INTO meta VALUES (?,?)',('rule',RULE_ID))
    if c.execute("SELECT v FROM meta WHERE k='rule'").fetchone()[0]!=RULE_ID:
        c.close(); raise RuntimeError('Futures research version changed; use a separate futures database.')
    return c

def clean(d,t,intraday):
    if d is None or d.empty or not set(COLS).issubset(d.columns): return pd.DataFrame(columns=COLS)
    d=d[COLS].copy(); idx=pd.DatetimeIndex(d.index)
    if intraday:
        if idx.tz is None: return pd.DataFrame(columns=COLS)
        d.index=idx.tz_convert('UTC'); d=d.loc[(d.index+BAR<=utc(t)-pd.Timedelta(seconds=R.lag_seconds)) & (d.index==d.index.floor('15min'))]
    else:
        # Provider daily date labels. Never use today's possibly unfinished settlement bar.
        d.index=idx.tz_localize(None).normalize() if idx.tz is not None else idx.normalize()
        d=d.loc[d.index < pd.Timestamp(utc(t).tz_convert('America/Chicago').date())]
    d=d[~d.index.duplicated(keep='first')].sort_index()
    d=d.replace([np.inf,-np.inf],np.nan).dropna()
    return d.loc[(d[COLS[:4]]>0).all(axis=1)&(d.volume>=0)&(d.high>=d[['open','close','low']].max(axis=1))&(d.low<=d[['open','close','high']].min(axis=1))]

def daily_factors(d,t):
    d=clean(d,t,False)
    if len(d)<R.daily_min_bars or (utc(t).tz_convert('America/Chicago').date()-d.index[-1].date()).days>R.max_daily_age: return None
    p=d.close; v=float(d.volume.tail(20).median()); ret=p.pct_change().dropna(); vol=float(ret.tail(60).std())
    if v<R.min_daily_volume or not np.isfinite(vol) or vol<=0: return None
    e20=p.ewm(span=20,adjust=False).mean().iloc[-1]; e50=p.ewm(span=50,adjust=False).mean().iloc[-1]
    return dict(daily_date=str(d.index[-1].date()),mom20=float(p.iloc[-1]/p.iloc[-21]-1),mom60=float(p.iloc[-1]/p.iloc[-61]-1),persistence=float(ret.tail(60).mean()/vol),trend=float(e20/e50-1),lowvol=-vol, daily_bull=bool(p.iloc[-1]>e20>e50),median_volume=v)

def group_close(d,n):
    """Full UTC-anchored groups only; exchange breaks are not bridged."""
    # clean() already enforces 15-minute alignment and unique timestamps.
    g=d.close.groupby(d.index.floor(f'{15*n}min'))
    last=g.last(); count=g.count(); last=last[count==n].copy(); last.index=last.index+BAR*n
    return last.sort_index()

def rail(d):
    p=d.close; prev=p.shift(); tr=pd.concat([d.high-d.low,(d.high-prev).abs(),(d.low-prev).abs()],axis=1).max(axis=1); atr=tr.ewm(alpha=1/14,adjust=False).mean()
    center=float(p.iloc[0]); r=center-R.rail_mult*float(atr.iloc[0]); bull=True; vals=[]
    for px,a in zip(p,atr):
        center+=(R.slow+(R.fast-R.slow)*min(1.,abs(px-center)/max(3*a,1e-12)))*(px-center)
        if bull:
            if px<r: bull=False; r=center+R.rail_mult*a
            else: r=max(r,center-R.rail_mult*a)
        else:
            if px>r: bull=True; r=center-R.rail_mult*a
            else: r=min(r,center+R.rail_mult*a)
        vals.append((center,r,bull))
    f=pd.DataFrame(vals,index=p.index,columns=['center','rail','bull']); f['atr']=atr; slope=f.center.diff().ewm(span=5,adjust=False).mean()
    f['entry']=((p>f.rail)&f.bull&(slope>0)&((p-f.center)/atr.clip(lower=1e-12)<=R.max_extension_atr)).rolling(R.confirm).sum().eq(R.confirm)
    f['exit']=((p<f.rail)&~f.bull&(slope<0)).rolling(R.confirm).sum().eq(R.confirm)
    return f

def intraday_features(d,t):
    d=clean(d,t,True)
    if d.empty: return {'status':'NO DATA','reason':'No valid timezone-aware completed 15m data'}
    last=d.index[-1]+BAR; price=float(d.close.iloc[-1]); base={'bar':last.isoformat(),'price':price}
    if utc(t)-last>pd.Timedelta(minutes=R.stale_minutes): return dict(base,status='STALE / CLOSED',reason='Latest completed bar too old; no current signal')
    if len(d)<R.warmup: return dict(base,status='WARMUP',reason='Insufficient completed bars')
    if not (d.index[-R.confirm:].to_series().diff().iloc[1:]==BAR).all(): return dict(base,status='WAIT',reason='Recent confirmation window has a gap/session break')
    # Continuous series may roll; reject unusually large recent opening gaps.
    prev=d.close.shift(); ar=rail(d); prior_atr=ar.atr.shift().clip(lower=1e-12)
    if (((d.open-prev).abs()>8*prior_atr)&((d.open/prev-1).abs()>.02)).tail(26).any(): return dict(base,status='ROLL / GAP REVIEW',reason='Possible discontinuity; inspect dated contract')
    h=group_close(d,4); q=group_close(d,16)
    if len(h)<35 or len(q)<25: return dict(base,status='WARMUP',reason='Insufficient complete 1h/4h blocks')
    if utc(t)-h.index[-1]>pd.Timedelta(hours=2) or utc(t)-q.index[-1]>pd.Timedelta(hours=8): return dict(base,status='WAIT',reason='Higher-timeframe bar too old')
    def direction(p):
        a=p.ewm(span=10,adjust=False).mean().iloc[-1]; b=p.ewm(span=20,adjust=False).mean().iloc[-1]
        return 'Bullish' if p.iloc[-1]>a>b else ('Bearish' if p.iloc[-1]<a<b else 'Mixed')
    hd,qd=direction(h),direction(q); x=ar.iloc[-1]
    if x.entry and hd==qd=='Bullish': status,reason='BUY SETUP','Confirmed 15m rail + bullish 1h/4h; research only'
    elif x.exit and hd=='Bearish': status,reason='EXIT WATCH','Confirmed bearish 15m rail + bearish 1h; not an executed sale'
    else: status,reason='WAIT','Multi-timeframe entry/exit conditions not aligned'
    return dict(base,status=status,reason=reason,hour=hd,four_hour=qd,atr=float(x.atr),rail=float(x.rail))

def fetch(symbols,interval,period):
    import yfinance as yf
    out={}; symbols=list(symbols)
    for i in range(0,len(symbols),20):
        batch=symbols[i:i+20]
        try:
            raw=yf.download(batch,interval=interval,period=period,group_by='ticker',auto_adjust=False,prepost=False,progress=False,threads=4,timeout=20)
            for s in batch:
                try:
                    d=raw[s] if isinstance(raw.columns,pd.MultiIndex) else (raw if len(batch)==1 else None)
                    if d is not None: out[s]=d.rename(columns=str.lower)
                except (KeyError,ValueError): continue
        except Exception as exc: print('Futures data batch:',str(exc)[:160],flush=True)
        print(f'Futures {interval}: {min(i+20,len(symbols))}/{len(symbols)} attempted',flush=True)
    return out

def build_snapshot(daily,intra,t):
    records=[]; fam={}
    for s,name,cat,family in PRODUCTS:
        f=daily_factors(daily.get(s),t); r=dict(symbol=s,name=name,category=cat,family=family,**intraday_features(intra.get(s),t))
        if f: r.update(f); fam.setdefault(family,r)
        else: r['daily_data']='Unavailable / insufficient / stale'
        records.append(r)
    reps=pd.DataFrame(list(fam.values()))
    scores={}; ranks={}
    if len(reps)>=10:
        reps['score']=sum(reps[k].rank(pct=True)*w for k,w in [('mom20',20),('mom60',25),('persistence',20),('trend',25),('lowvol',10)])
        reps=reps.sort_values(['score','symbol'],ascending=[False,True]); scores=dict(zip(reps.family,reps.score)); ranks={f:i+1 for i,f in enumerate(reps.family)}
    coverage=len(fam)/len(set(x[3] for x in PRODUCTS)); enough=coverage>=.65 and bool(scores)
    for r in records:
        r['score']=round(scores[r['family']],2) if r['family'] in scores else None; r['rank']=ranks.get(r['family']); r['selected']=False
        if r['status']=='BUY SETUP' and (not enough or not r.get('daily_bull',False) or r['score'] is None or r['score']<R.min_score):
            r['status']='WAIT'; r['reason']='Daily trend, relative score or universe coverage gate not met'
    snap={'observed':utc(t).isoformat(),'coverage':coverage,'daily_families':len(fam),'total_families':len(set(x[3] for x in PRODUCTS)),'total_symbols':len(PRODUCTS),'records':records,'coverage_pass':enough}
    select_candidates(snap)
    return snap

def select_candidates(snap):
    selected=[]; seen=set(); cats={}
    for r in snap['records']: r['selected']=False
    # One candidate per underlying family, prefer standard alias when both qualify.
    if snap['coverage_pass']:
        priority={p[0]:i for i,p in enumerate(PRODUCTS)}
        for r in sorted(snap['records'],key=lambda x:(x['rank'] or 999,priority[x['symbol']])):
            if (r['status']!='BUY SETUP' or r.get('revision_conflict') or not r.get('daily_bull') or r['score'] is None or r['score']<R.min_score or r['family'] in seen or cats.get(r['category'],0)>=R.max_category or len(selected)>=R.max_candidates): continue
            r['selected']=True; selected.append(r['symbol']); seen.add(r['family']); cats[r['category']]=cats.get(r['category'],0)+1
    snap['selected']=selected

def store_snapshot(c,snap):
    c.execute('BEGIN IMMEDIATE')
    try:
        for r in snap['records']:
            if 'bar' not in r or r['status'] in ('STALE / CLOSED','NO DATA','WARMUP'): continue
            # Preserve first decision for each completed bar, even if vendor revises price.
            prior=c.execute('SELECT status,detail FROM signals WHERE symbol=? AND bar=? AND rule=?',(r['symbol'],r['bar'],RULE_ID)).fetchone()
            if prior:
                if r['status']!=prior['status']:
                    r['recomputed_status']=r['status']; r['status']=prior['status']; r['reason']=prior['detail']+' | First observed decision; revised data did not overwrite it'
                    # A changed signal is not a fresh opportunity.
                    r['revision_conflict']=True
            else:
                c.execute('INSERT INTO signals VALUES(?,?,?,?,?,?)',(r['symbol'],r['bar'],RULE_ID,snap['observed'],r['status'],r['reason']))
        select_candidates(snap)
        for r in snap['records']:
            if r.get('revision_conflict') and r['selected']:
                r['selected']=False; snap['selected'].remove(r['symbol'])
        c.execute('INSERT INTO snapshots(observed,payload) VALUES(?,?)',(snap['observed'],json.dumps(snap,allow_nan=False)))
        c.execute('COMMIT')
    except BaseException:
        c.execute('ROLLBACK'); raise

def scan(c):
    syms=[x[0] for x in PRODUCTS]; daily=fetch(syms,'1d','1y'); intra=fetch(syms,'15m','50d'); now=utc(); snap=build_snapshot(daily,intra,now)
    store_snapshot(c,snap)
    print(f"Futures scan: {snap['daily_families']}/{snap['total_families']} families; {len(snap['selected'])} qualified research candidates",flush=True)
    return snap

def render_dashboard(st,path=DB):
    st.header('Futures — Institutional Research')
    st.warning('Research signals only. These are rolling futures series, not specific executable contracts. No futures buys/sells, simulated fills, leverage, cash changes or IBKR orders. Stocks are independent.')
    st.caption(f'{R.version} | {RULE_ID} | Database: {path}')
    if st.button('Scan futures now',key='pf_scan'):
        try:
            Path(path).parent.mkdir(parents=True,exist_ok=True)
            with FileLock(str(Path(path).resolve())+'.worker.lock',timeout=0):
                with st.spinner('Downloading futures daily and 15-minute bars…'):
                    c=db(path)
                    try: scan(c)
                    finally: c.close()
        except Timeout: st.info('A futures worker is running; refresh after its scan.')
        except Exception as e: st.error(f'Futures scan failed: {e}')
    with st.expander('Fixed research rules'): st.json(dataclasses.asdict(R))
    try: c=db(path)
    except Exception as e: st.error(str(e)); return
    try:
        latest=c.execute('SELECT payload FROM snapshots ORDER BY id DESC LIMIT 1').fetchone()
        if latest is None: st.info('Click Scan futures now, or run python pinehurst_futures.py run on the same machine/database.'); return
        snap=json.loads(latest[0]); age=utc()-utc(snap['observed']); st.write('Last completed scan:',snap['observed'])
        a,b,d=st.columns(3); a.metric('Futures symbols configured',snap['total_symbols']); b.metric('Daily families covered',f"{snap['daily_families']}/{snap['total_families']}"); d.metric('Qualified at scan',len(snap['selected']))
        if age>pd.Timedelta(minutes=R.stale_minutes): st.warning('Snapshot is stale. Signals below are historical observations, not current signals.')
        if not snap['coverage_pass']: st.warning('Daily coverage below threshold. No new BUY setups qualify.')
        df=pd.DataFrame(snap['records']); order=['rank','symbol','name','category','score','price','daily_date','daily_bull','hour','four_hour','atr','rail','bar','status','reason','selected']; cols=[x for x in order if x in df]
        st.subheader('Top futures opportunities (up to 10 unique underlying markets)'); chosen=df[df.selected].sort_values('rank'); st.dataframe(chosen[cols],hide_index=True,use_container_width=True)
        if chosen.empty: st.info('No qualified setups at this scan. Do not force a trade.')
        st.subheader('All futures markets / data availability'); cat=st.selectbox('Market category',['All']+sorted(df.category.unique()),key='pf_cat'); sub=df if cat=='All' else df[df.category==cat]; st.dataframe(sub[cols].sort_values(['rank','symbol'],na_position='last'),hide_index=True,use_container_width=True)
        st.download_button('Download latest futures scan',df.to_csv(index=False),'pinehurst_futures_scan.csv',key='pf_download')
        st.subheader('Recorded research signals (not orders)'); hist=pd.read_sql_query("SELECT * FROM signals ORDER BY observed DESC,bar DESC LIMIT 500",c); st.dataframe(hist,hide_index=True,use_container_width=True)
        if st.button('Refresh futures monitor',key='pf_refresh'): st.rerun()
    finally: c.close()

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('command',choices=['scan','rank','run','status']); p.add_argument('--db',default=str(DB)); a=p.parse_args(); path=Path(a.db).expanduser(); c=db(path)
    try:
        if a.command=='status':
            r=c.execute('SELECT observed,payload FROM snapshots ORDER BY id DESC LIMIT 1').fetchone(); print('No scan yet' if r is None else json.dumps({k:v for k,v in json.loads(r['payload']).items() if k!='records'},indent=2)); return
        with FileLock(str(path.resolve())+'.worker.lock',timeout=0):
            while True:
                start=time.monotonic()
                try: scan(c)
                except Exception as e:
                    print('Futures scan failed:',str(e),flush=True)
                    if a.command!='run': raise
                if a.command!='run': return
                time.sleep(max(60,900-(time.monotonic()-start)))
    finally: c.close()
if __name__=='__main__': main()
