"""Offline regression tests. Synthetic data only; not evidence of profitability."""
import tempfile, unittest
from pathlib import Path
import numpy as np
import pandas as pd
import pinehurst_engine as e

T=pd.Timestamp('2026-11-30T16:16:40Z')

def tape():
    idx=[]
    for day in e.CAL.sessions_in_range('2026-09-01','2026-11-30'):
        idx.extend(pd.date_range(e.CAL.session_open(day),e.CAL.session_close(day)-e.BAR,freq=e.BAR))
    idx=pd.DatetimeIndex(idx); idx=idx[idx<=e.latest_bar(T)]
    x=100+np.arange(len(idx))*.04+np.sin(np.arange(len(idx))/7)*.18
    return pd.DataFrame({'open':x-.02,'high':x+.25,'low':x-.25,'close':x,'volume':100000},index=idx)

class EngineTest(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(); self.path=Path(self.temp.name)/'test.db'; self.c=e.db(self.path)
    def tearDown(self): self.c.close(); self.temp.cleanup()
    def test_frozen_rules(self):
        from dataclasses import FrozenInstanceError
        with self.assertRaises(FrozenInstanceError): e.R.confirm=1
        e.put(self.c,'rule_id','wrong'); self.assertRaises(RuntimeError,e.db,self.path)
    def test_new_database_paused(self): self.assertEqual(e.get(self.c,'paused'),'1')
    def test_calendar_holiday_and_early_close(self):
        self.assertIsNone(e.session(pd.Timestamp('2026-11-26T16:00:00Z')))
        self.assertEqual(e.session(pd.Timestamp('2026-11-27T16:00:00Z'))[2],pd.Timestamp('2026-11-27T18:00:00Z'))
    def test_completed_bars_only(self):
        d=tape(); last=d.iloc[-1:].copy(); last.index=[e.latest_bar(T)+e.BAR]; d=pd.concat([d,last]); clean=e.clean_intraday(d,T)
        self.assertEqual(clean.index[-1],e.latest_bar(T)); self.assertTrue((clean.index+e.BAR<=T-pd.Timedelta(seconds=e.R.lag_seconds)).all())
    def test_causal_prefix(self):
        d=tape(); full=e.rail_features(d); prefix=e.rail_features(d.iloc[:500]); pd.testing.assert_frame_equal(full.iloc[:500],prefix)
    def test_archive_immutable(self):
        d=tape().iloc[:500]; a=e.archive(self.c,'AAA',d); changed=tape().iloc[:501].copy(); changed.iloc[0,3]=99.; b=e.archive(self.c,'AAA',changed); pd.testing.assert_frame_equal(a,b.iloc[:500],check_freq=False); self.assertEqual(len(b),501)
    def test_missing_recent_bar_fails_closed(self):
        d=tape(); self.assertIsNotNone(e.assess(d)); self.assertIsNone(e.assess(d.drop(d.index[-2])))
    def test_duplicate_order_and_restart(self):
        e.pause(self.c,False); b=e.latest_bar(T); self.assertTrue(e.queue(self.c,'AAA','BUY',10,b,T,100.,2.,'Tech','test')); self.assertFalse(e.queue(self.c,'AAA','BUY',10,b,T,100.,2.,'Tech','test'))
        self.c.close(); self.c=e.db(self.path); self.assertEqual(self.c.execute('select count(*) from orders').fetchone()[0],1)
        self.assertEqual(e.get(self.c,'paused'),'0')
    def test_fill_and_cash_math(self):
        e.pause(self.c,False); e.queue(self.c,'AAA','BUY',10,e.latest_bar(T),T,100.,2.,'Tech','test'); start=e.next_open(T); now=start+e.BAR+pd.Timedelta(seconds=100)
        d=pd.DataFrame({'open':[100.],'close':[101.]},index=[start]); e.fill_pending(self.c,{'AAA':d},now,start,True)
        p=e.rows(self.c,'select * from positions')[0]; self.assertEqual(p['qty'],10); self.assertAlmostEqual(p['entry'],100.1); self.assertAlmostEqual(float(e.get(self.c,'cash')),50000-1001-1001*.0005)
        e.fill_pending(self.c,{'AAA':d},now,start,True); self.assertEqual(len(e.rows(self.c,'select * from positions')),1)
        e.queue(self.c,'AAA','SELL',10,start,now,101.,0,'Tech','protective stop'); s=e.next_open(now); nxt=s+e.BAR+pd.Timedelta(seconds=100); d2=pd.DataFrame({'open':[102.],'close':[102.]},index=[s]); e.fill_pending(self.c,{'AAA':d2},nxt,s,False)
        self.assertEqual(len(e.rows(self.c,'select * from positions')),0); self.assertEqual(len(e.rows(self.c,'select * from trades')),1); self.assertAlmostEqual(float(e.get(self.c,'cash'))-50000,e.rows(self.c,'select * from trades')[0]['pnl'])
    def test_pause_cancels_entry(self):
        e.pause(self.c,False); e.queue(self.c,'AAA','BUY',10,e.latest_bar(T),T,100.,2.,'Tech','test'); e.pause(self.c,True); self.assertEqual(e.rows(self.c,'select * from orders')[0]['status'],'CANCELLED')
    def test_gap_rejection(self):
        e.pause(self.c,False); e.queue(self.c,'AAA','BUY',10,e.latest_bar(T),T,100.,2.,'Tech','test'); start=e.next_open(T); now=start+e.BAR+pd.Timedelta(seconds=100); d=pd.DataFrame({'open':[105.],'close':[105.]},index=[start]); e.fill_pending(self.c,{'AAA':d},now,start,True); self.assertEqual(e.rows(self.c,'select * from orders')[0]['status'],'REJECTED')
    def test_expired_order_no_backdated_fill(self):
        e.pause(self.c,False); e.queue(self.c,'AAA','BUY',10,e.latest_bar(T),T,100.,2.,'Tech','test'); start=e.next_open(T); now=start+e.BAR+pd.Timedelta(minutes=12); d=pd.DataFrame({'open':[100.],'close':[100.]},index=[start]); e.fill_pending(self.c,{'AAA':d},now,start,True); self.assertEqual(e.rows(self.c,'select * from orders')[0]['status'],'EXPIRED')
    def test_risk_circuit_breaker(self):
        e.pause(self.c,False); e.risk_state(self.c,50000,T); e.risk_state(self.c,48900,T+e.BAR); self.assertEqual(e.get(self.c,'paused'),'1')
    def test_coverage_gate(self):
        idx=e.CAL.sessions_in_range('2025-10-01','2026-11-27'); x=100+np.arange(len(idx))*.2+np.sin(np.arange(len(idx))/5); d=pd.DataFrame({'open':x,'close':x,'high':x+1,'low':x-1,'volume':1000000},index=idx)
        with self.assertRaisesRegex(RuntimeError,'coverage'): e.rank_daily({'SPY':d,'AAA':d},['AAA','BBB','CCC'],T)
    def test_daily_ranking_deterministic(self):
        idx=e.CAL.sessions_in_range('2025-10-01','2026-11-27'); data={}
        for j,s in enumerate(['SPY','AAA','BBB','CCC']):
            x=100+np.arange(len(idx))*(.1+j*.1)+np.sin(np.arange(len(idx))/5); data[s]=pd.DataFrame({'open':x,'close':x,'high':x+1,'low':x-1,'volume':1000000},index=idx)
        a,*_=e.rank_daily(data,['AAA','BBB','CCC'],T); b,*_=e.rank_daily(data,['CCC','AAA','BBB'],T); self.assertEqual(a.symbol.tolist(),b.symbol.tolist())
    def test_correlation_guard(self):
        dates=pd.date_range('2026-01-01',periods=126); ser=pd.Series(np.sin(np.arange(126)),index=dates).to_json(date_format='iso')
        self.c.executemany('insert into daily_returns values(?,?,?)',[('D','AAA',ser),('D','BBB',ser)]); self.assertGreater(e.exposure_corr(self.c,'D','AAA',{'BBB'}),.8); self.assertEqual(e.exposure_corr(self.c,'D','AAA',{'CCC'}),float('inf'))
    def test_full_cycle_snapshot_and_restart(self):
        from unittest.mock import patch
        day=str(e.previous_complete_day(T).date()); self.c.execute('insert into rank_meta values(?,?,?,?,?,?,?)',(day,1000,900,250,'fixture',1,e.iso(T)))
        self.c.execute('insert into ranks values(?,?,?,?,?,?,?,?,?)',(day,'AAA',1,99.,1e8,100.,1,.2,.25)); e.pause(self.c,False)
        data=tape(); feature=dict(price=float(data.close.iloc[-1]),atr=1.,rail=100.,entry=True,exit=False,hour=True,four=True)
        original_utc=e.utc
        def fixed(t=None): return T if t is None else original_utc(t)
        def fixture(symbols,*args): return {s:data for s in symbols}
        with patch.object(e,'utc',side_effect=fixed), patch.object(e,'fetch',side_effect=fixture), patch.object(e,'assess',return_value=feature), patch.object(e,'get_metadata',return_value={'sector':'Technology','earnings':'2027-01-20','eligible':1}):
            outcome=e.cycle(self.c); self.assertIn('Processed',outcome)
            self.assertEqual(self.c.execute('select count(*) from orders').fetchone()[0],1)
            self.assertEqual(self.c.execute('select count(*) from candidates').fetchone()[0],1)
            self.c.close(); self.c=e.db(self.path)
            self.assertIn('Already processed',e.cycle(self.c)); self.assertEqual(self.c.execute('select count(*) from orders').fetchone()[0],1)
    def test_min_hold_counts_trading_bars(self):
        start=pd.Timestamp('2026-11-27T14:30:00Z'); last=pd.Timestamp('2026-11-27T17:45:00Z'); self.assertEqual(e.elapsed_bars(start,last),14); self.assertLess(e.elapsed_bars(start,last),e.R.min_hold)

if __name__=='__main__': unittest.main(verbosity=2)
