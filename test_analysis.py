"""Synthetic smoke test: proves code paths, not real public-health findings."""
import numpy as np
import pandas as pd
from tempfile import TemporaryDirectory
from analysis import CODES, FEATURES, prepare, fit_models, cluster_counties, export_results

def run():
    rng=np.random.default_rng(42); rows=[]
    for state in range(10):
        for county in range(15):
            z=rng.normal(); vals=[5+z*.5+rng.normal(0,.2),30+z*2,17+z,12+z,33+z*2,25+z]
            for code,v in zip(CODES,vals):
                rows.append(dict(year='2023',stateabbr=f'S{state}',locationname=f'County {county}',locationid=f'{state+1:02}{county+1:03}',measureid=code,datavaluetypeid='AgeAdjPrv',data_value=v))
    raw=pd.DataFrame(rows); raw=pd.concat([raw,raw.iloc[[0]]],ignore_index=True); raw.loc[3,'data_value']=np.nan
    d,info=prepare(raw); assert len(d)==150 and info['exact_duplicate_rows']==1 and d.locationid.is_unique
    assert info['missing_values']['Diabetes']==1
    m=fit_models(d); assert not set(m['train_states']) & set(m['test_states']); assert len(m['scores'])==4
    assert len(m['predictions'])==m['test_n']; assert np.isfinite(m['scores'].to_numpy()).all()
    cl=cluster_counties(d); assert cl['k'] in range(2,7); assert cl['profile'].Counties.sum()==len(d)
    with TemporaryDirectory() as tmp: export_results(d,info,m,cl,tmp)
    print('PASS: synthetic long-format preparation, grouped modeling, PCA/clustering, and export.')
    w=raw.drop_duplicates().pivot(index=['locationid','stateabbr','locationname'],columns='measureid',values='data_value').reset_index().rename(columns={k:k+'_AdjPrev' for k in CODES}); w=w.rename(columns={'locationid':'CountyFIPS','locationname':'CountyName','stateabbr':'StateAbbr'})
    wide,_=prepare(w); assert len(wide)==len(d); assert wide.locationid.equals(d.locationid)
    print('PASS: synthetic GIS-wide format.')
if __name__=='__main__': run()
