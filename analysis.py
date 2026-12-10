"""Shared, reproducible county analysis. No Streamlit dependency."""
from pathlib import Path
from io import BytesIO
import hashlib
import pandas as pd
import numpy as np
import requests
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, GridSearchCV, cross_validate
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, silhouette_score
from sklearn.inspection import permutation_importance
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data' / 'places_2025.csv'
SOURCE = 'https://data.cdc.gov/d/swc5-untb'
API = 'https://data.cdc.gov/resource/swc5-untb.csv'
CODES = {'CHD':'CHD', 'OBESITY':'Obesity', 'CSMOKING':'Smoking', 'DIABETES':'Diabetes', 'BPHIGH':'High blood pressure', 'LPA':'Physical inactivity'}
FEATURES = list(CODES.values())[1:]
TARGET = 'CHD'
SEED = 42

def download_data(path=DATA):
    """Download the fixed release's selected rows, with a deterministic sort."""
    fields = 'year,stateabbr,locationname,locationid,measureid,datavaluetypeid,data_value,low_confidence_limit,high_confidence_limit'
    where = "datavaluetypeid='AgeAdjPrv' AND measureid in (" + ','.join(f"'{x}'" for x in CODES) + ')'
    params = {'$select':fields,'$where':where,'$order':'locationid,measureid,year', '$limit':50000}
    r = requests.get(API, params=params, timeout=120); r.raise_for_status()
    raw = read_data(BytesIO(r.content))
    if len(raw) >= 50000 or len(raw) < 10000:
        raise ValueError(f'Unexpected API row count: {len(raw)}; check release and filter.')
    prepare(raw) # validate before storing
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(r.content)
    return path

def read_data(path=DATA):
    return pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[''])

def filter_county_identifiers(frame, info):
    """Exclude non-county and unidentified records, recording the reason."""
    frame = frame.copy()
    cols = ['locationid', 'stateabbr', 'locationname']
    for col in cols:
        frame[col] = frame[col].astype('string').str.strip().replace('', pd.NA)
    missing = frame[cols].isna().any(axis=1)
    fips = frame['locationid'].str.zfill(5)
    # County FIPS have a nonzero state and county component. US/state totals
    # and malformed identifiers are not county observations.
    valid_fips = (frame['locationid'].str.fullmatch(r'[0-9]{4,5}', na=False)
                  & fips.str[:2].ne('00') & fips.str[2:].ne('000')).fillna(False)
    aggregate = frame['stateabbr'].str.upper().isin(['US', 'USA', 'NATIONAL'])
    invalid = ~missing & (~valid_fips | aggregate)
    info['missing_identifier_rows_dropped'] = int(missing.sum())
    info['noncounty_or_invalid_identifier_rows_dropped'] = int(invalid.sum())
    info['identifier_rows_dropped'] = int((missing | invalid).sum())
    print(f"County identifier audit: {info['identifier_rows_dropped']} rows excluded "
          f"({int(missing.sum())} missing, {int(invalid.sum())} non-county/invalid).")
    frame = frame.loc[~(missing | invalid)].copy()
    if frame.empty:
        raise ValueError('No valid county identifiers remain after cleaning.')
    frame['locationid'] = fips.loc[frame.index]
    frame['stateabbr'] = frame['stateabbr'].str.upper()
    return frame

def prepare(raw):
    """Accept original CDC long format or GIS-friendly wide format. One county = one row."""
    r = raw.copy(); r.columns = r.columns.str.strip().str.lower()
    r = r.replace(r'^\s*$', np.nan, regex=True)
    info = {'raw_rows':len(r), 'exact_duplicate_rows':int(r.duplicated().sum())}
    r = r.drop_duplicates()
    if 'measureid' in r:
        required = {'locationid','stateabbr','locationname','measureid','datavaluetypeid','data_value','year'}
        if not required.issubset(r): raise ValueError(f'Missing columns: {required-set(r)}')
        r = r[r.measureid.isin(CODES) & r.datavaluetypeid.eq('AgeAdjPrv')].copy()
        info['selected_rows'] = len(r)
        r = filter_county_identifiers(r, info)
        info['measure_years'] = r.groupby('measureid').year.agg(lambda x: ', '.join(sorted(set(x.dropna().astype(str))))).to_dict()
        if set(r.measureid) != set(CODES): raise ValueError('Not all six measures are present.')
        if r.groupby('measureid').year.nunique().max() > 1: raise ValueError('Multiple years per measure: use one release.')
        if r.duplicated(['locationid','measureid']).any(): raise ValueError('Conflicting duplicate county-measure keys.')
        meta = r[['locationid','stateabbr','locationname']].drop_duplicates()
        if meta.locationid.duplicated().any(): raise ValueError('Conflicting county names or states.')
        w = r.pivot(index='locationid', columns='measureid', values='data_value').rename(columns=CODES).reset_index()
        d = meta.merge(w,on='locationid',validate='one_to_one')
        if {'low_confidence_limit','high_confidence_limit'}.issubset(r):
            ci = r[r.measureid.eq('CHD')][['locationid','low_confidence_limit','high_confidence_limit']]
            d = d.merge(ci,on='locationid',validate='one_to_one')
    else:
        aliases = {'countyfips':'locationid','countyname':'locationname','stateabbr':'stateabbr'}
        r = r.rename(columns=aliases)
        req = {'locationid','stateabbr','locationname'} | {f'{k.lower()}_adjprev' for k in CODES}
        if not req.issubset(r): raise ValueError(f'Unrecognized CDC format; missing {req-set(r)}')
        d = r.rename(columns={f'{k.lower()}_adjprev':v for k,v in CODES.items()})
        d = d.rename(columns={'chd_adj95ci':'chd_ci_text'})
        info['selected_rows'] = len(d); info['measure_years'] = {'note':'GIS file: verify release manually'}
        d = filter_county_identifiers(d, info)
    keep = ['locationid','stateabbr','locationname',TARGET]+FEATURES
    keep += [c for c in ['low_confidence_limit','high_confidence_limit','chd_ci_text'] if c in d]
    d = d[keep].copy()
    d['locationid'] = d.locationid.astype(str).str.strip().str.zfill(5)
    d['stateabbr'] = d.stateabbr.astype(str).str.strip().str.upper()
    if not d.locationid.str.fullmatch(r'\d{5}').all() or d.locationid.duplicated().any(): raise ValueError('Invalid or duplicate FIPS.')
    info['counties_before_cleaning'] = len(d)
    info['invalid_values'] = {}; info['missing_values'] = {}
    for c in [TARGET]+FEATURES:
        n = pd.to_numeric(d[c], errors='coerce'); invalid = (d[c].notna() & (n.isna() | ~n.between(0,100)))
        info['invalid_values'][c] = int(invalid.sum()); d[c] = n.where(n.between(0,100))
        info['missing_values'][c] = int(d[c].isna().sum())
    for c in ['low_confidence_limit','high_confidence_limit']:
        if c in d: d[c] = pd.to_numeric(d[c], errors='coerce')
    info['missing_target_dropped'] = int(d[TARGET].isna().sum())
    d = d.dropna(subset=[TARGET]).sort_values('locationid').reset_index(drop=True)
    if d[FEATURES].notna().sum().min() == 0: raise ValueError('A predictor has no valid values.')
    info['counties_analyzed'] = len(d); info['states'] = d.stateabbr.nunique()
    return d, info

def metrics(y,p):
    return {'MAE (pp)':mean_absolute_error(y,p),'RMSE (pp)':np.sqrt(mean_squared_error(y,p)),'R2':r2_score(y,p)}

def fit_models(d, seed=SEED):
    """Hold out whole states; grouped training CV, with tuning confined to training states."""
    X,y,g = d[FEATURES],d[TARGET],d.stateabbr
    if g.nunique()<6: raise ValueError('At least six states required for grouped validation.')
    tr,te = next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=seed).split(X,y,g))
    Xtr,Xte,ytr,yte,gtr = X.iloc[tr],X.iloc[te],y.iloc[tr],y.iloc[te],g.iloc[tr]
    cv = GroupKFold(n_splits=min(5,gtr.nunique()))
    models = {
       'Mean baseline':make_pipeline(SimpleImputer(strategy='median'),DummyRegressor(strategy='mean')),
       'Linear regression':make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),LinearRegression()),
       'Ridge regression':make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),Ridge()),
       'Random forest':make_pipeline(SimpleImputer(strategy='median'),RandomForestRegressor(n_estimators=120,random_state=seed,n_jobs=1))}
    grids = {'Ridge regression':{'ridge__alpha':[.1,1,10,100]}, 'Random forest':{'randomforestregressor__max_depth':[4,8,None],'randomforestregressor__min_samples_leaf':[5,15]}}
    rows=[]; predictions=d.iloc[te][['locationid','stateabbr','locationname',TARGET]+FEATURES].copy(); fitted={}; tuning={}
    for name,model in models.items():
        if name in grids:
            search=GridSearchCV(model,grids[name],cv=cv,scoring='neg_mean_absolute_error',n_jobs=1)
            search.fit(Xtr,ytr,groups=gtr); model=search.best_estimator_; tuning[name]=search.best_params_
            cv_mae=-search.best_score_ # selection CV, not unbiased
        else:
            scores=cross_validate(model,Xtr,ytr,groups=gtr,cv=cv,scoring='neg_mean_absolute_error'); cv_mae=-scores['test_score'].mean(); model.fit(Xtr,ytr)
        fitted[name]=model; p=model.predict(Xte); predictions[name]=p
        rows.append({'Model':name,'Training CV MAE (pp)':cv_mae,**metrics(yte,p)})
    scores=pd.DataFrame(rows).set_index('Model')
    chosen=scores['Training CV MAE (pp)'].idxmin(); model=fitted[chosen]
    # Test set used for reporting only, not selection/tuning.
    predictions['Prediction']=predictions[chosen]; predictions['Residual']=predictions[TARGET]-predictions['Prediction']; predictions['Absolute error']=predictions.Residual.abs()
    imp=permutation_importance(model,Xte,yte,scoring='neg_mean_absolute_error',n_repeats=15,random_state=seed,n_jobs=1)
    importance=pd.DataFrame({'Feature':FEATURES,'MAE increase (pp)':imp.importances_mean,'Repeat SD':imp.importances_std}).sort_values('MAE increase (pp)',ascending=False)
    coef=pd.Series(fitted['Linear regression'][-1].coef_, index=FEATURES,name='CHD pp per 1 training SD')
    return {'scores':scores,'predictions':predictions,'selected':chosen,'importance':importance,'coefficients':coef,'train_states':sorted(gtr.unique()),'test_states':sorted(g.iloc[te].unique()),'train_n':len(tr),'test_n':len(te),'tuning':tuning}

def cluster_counties(d, seed=SEED):
    """Exploratory clustering on predictors only; CHD used for external description."""
    if len(d)<12: raise ValueError('Insufficient counties for clustering.')
    X=make_pipeline(SimpleImputer(strategy='median'),StandardScaler()).fit_transform(d[FEATURES])
    pca=PCA(n_components=2); pcs=pca.fit_transform(X)
    rows=[]; models={}
    with threadpool_limits(limits=1):
        for k in range(2,min(7,len(d)-1)):
            model=KMeans(n_clusters=k,n_init=20,random_state=seed).fit(X)
            if len(set(model.labels_))<2: continue
            score=silhouette_score(X,model.labels_,sample_size=min(2000,len(d)),random_state=seed)
            rows.append({'k':k,'Silhouette':score}); models[k]=model
    quality=pd.DataFrame(rows)
    if quality.empty: raise ValueError('No distinct clusters found.')
    k=int(quality.loc[quality.Silhouette.idxmax(),'k']); labels=models[k].labels_
    out=d.copy(); out['PC1']=pcs[:,0]; out['PC2']=pcs[:,1]; out['Cluster']=(labels+1).astype(str)
    profile=out.groupby('Cluster')[[TARGET]+FEATURES].mean(); profile.insert(0,'Counties',out.groupby('Cluster').size())
    return {'counties':out,'quality':quality,'k':k,'profile':profile,'variance':pca.explained_variance_ratio_,'loadings':pd.DataFrame(pca.components_.T,index=FEATURES,columns=['PC1','PC2'])}

def export_results(d, info, model, cluster, output=ROOT/'outputs'):
    import json
    output=Path(output); output.mkdir(exist_ok=True,parents=True)
    for name,table in {'county_clean':d,'model_metrics':model['scores'],'heldout_predictions':model['predictions'],'permutation_importance':model['importance'],'linear_coefficients':model['coefficients'],'cluster_profiles':cluster['profile'],'cluster_selection':cluster['quality'],'pca_loadings':cluster['loadings'],'correlation':d[[TARGET]+FEATURES].corr(),'worst_errors':model['predictions'].nlargest(10,'Absolute error')}.items():
        table.to_csv(output/f'{name}.csv')
    summary={'data_quality':info,'selected_model':model['selected'],'train_counties':model['train_n'],'test_counties':model['test_n'],'train_states':model['train_states'],'test_states':model['test_states'],'tuning':model['tuning'],'PCA_variance':cluster['variance'].tolist(),'cluster_k':cluster['k']}
    (output/'summary.json').write_text(json.dumps(summary,indent=2,default=str),encoding='utf-8')
    return summary

if __name__=='__main__':
    if not DATA.exists(): download_data()
    d,info=prepare(read_data()); m=fit_models(d); c=cluster_counties(d)
    print(export_results(d,info,m,c)); print(m['scores']); print(c['profile'])
