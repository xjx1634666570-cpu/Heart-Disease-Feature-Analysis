"""County health explorer. Run: streamlit run app.py"""
import hashlib
import pandas as pd
import plotly.express as px
import streamlit as st
from analysis import DATA, SOURCE, FEATURES, TARGET, download_data, read_data, prepare, fit_models, cluster_counties

st.set_page_config(page_title='County Heart Health Explorer', page_icon='❤️', layout='wide')
st.title('County Heart Health Explorer')
st.caption('CDC PLACES 2025 release • Age-adjusted prevalence (%) • County-level analysis, not individual diagnosis')
st.markdown('Explore county health patterns, compare regression models on unseen states, and identify counties with similar risk profiles. For public health analysts and local health departments.')
st.sidebar.header('Data & view')
st.sidebar.markdown(f'[CDC source]({SOURCE})')
file=st.sidebar.file_uploader('Upload official CDC county CSV (long or GIS format)',type=['csv'])
if not file and not DATA.exists():
    st.info('Download the official data once, or upload a CDC county CSV. The local copy is reused offline.')
    if st.button('Download selected CDC data'):
        try:
            with st.spinner('Downloading CDC data…'): download_data()
            st.rerun()
        except Exception as e: st.error(f'Download failed: {e}. Use the official source link to export CSV manually.')
    st.stop()
@st.cache_data(show_spinner=False)
def load_and_analyze(content):
    from io import BytesIO
    d,info=prepare(read_data(BytesIO(content)))
    return d,info
@st.cache_data(show_spinner='Evaluating models on held-out states…')
def models(d): return fit_models(d)
@st.cache_data(show_spinner='Computing PCA and clusters…')
def clusters(d): return cluster_counties(d)
try:
    content=file.getvalue() if file else DATA.read_bytes()
    d,info=load_and_analyze(content)
except Exception as e:
    st.error(str(e)); st.stop()
if d.empty: st.error('No analyzable counties.'); st.stop()
state=st.sidebar.multiselect('Filter states (exploration only)',sorted(d.stateabbr.unique()))
view=d[d.stateabbr.isin(state)] if state else d
st.sidebar.caption('All counties are used for national models; state filters change descriptive views only.')
a,b,c,e=st.columns(4)
a.metric('Counties shown',f'{len(view):,}'); b.metric('States / DC shown',view.stateabbr.nunique()); c.metric('Mean county CHD',f'{view.CHD.mean():.2f}%'); e.metric('Median county CHD',f'{view.CHD.median():.2f}%')
st.caption('County means are unweighted, not national population prevalence.')
tabs=st.tabs(['Data quality','Explore & compare','Model validation','Risk profiles','County lookup & limitations'])
with tabs[0]:
    st.subheader('Data audit'); st.json(info,expanded=False)
    audit=pd.DataFrame({'Missing':info['missing_values'],'Invalid':info['invalid_values']}); st.dataframe(audit)
    st.plotly_chart(px.bar(audit.reset_index(),x='index',y='Missing',labels={'index':'Measure'}),use_container_width=True)
    st.write('Exact duplicates removed; conflicting county keys rejected; nonnumeric or out-of-range values treated as missing; missing target rows excluded. Predictor medians are fitted inside each training fold. Clustering uses separate full-data exploratory imputation.')
    st.caption('File SHA-256: '+hashlib.sha256(content).hexdigest())
    st.download_button('Download cleaned county data',d.to_csv(index=False),'county_clean.csv','text/csv')
with tabs[1]:
    st.subheader('Explore the observed data')
    x=st.selectbox('Health indicator',FEATURES)
    st.plotly_chart(px.scatter(view,x=x,y=TARGET,color='stateabbr' if view.stateabbr.nunique()<=12 else None,hover_name='locationname',hover_data=['stateabbr','locationid'],labels={'CHD':'CHD prevalence (%)',x:x+' (%)'}),use_container_width=True)
    r=view[[x,TARGET]].corr().iloc[0,1]; st.write(f'Pearson r = {r:.3f}; complete pairs = {view[[x,TARGET]].dropna().shape[0]:,}. Association is not causation.')
    st.plotly_chart(px.histogram(view,x=TARGET,nbins=30,labels={'CHD':'CHD prevalence (%)'}),use_container_width=True)
    st.plotly_chart(px.box(view,x='stateabbr',y=TARGET,points=False,labels={'stateabbr':'State','CHD':'CHD prevalence (%)'}),use_container_width=True)
    corr=view[[TARGET]+FEATURES].corr(); st.plotly_chart(px.imshow(corr,zmin=-1,zmax=1,color_continuous_scale='RdBu_r',aspect='auto'),use_container_width=True)
    st.dataframe(corr.round(3)); st.subheader('Compare counties')
    st.dataframe(view[['locationname','stateabbr',TARGET]+FEATURES].sort_values(TARGET,ascending=False),hide_index=True,use_container_width=True)
with tabs[2]:
    st.subheader('Regression: generalization to unseen states')
    try: m=models(d)
    except Exception as exc: st.error(str(exc)); m=None
    if m:
        st.write(f"Training: {m['train_n']:,} counties; holdout: {m['test_n']:,} counties. Selected by training grouped CV: **{m['selected']}**.")
        st.caption('Held-out states: '+', '.join(m['test_states']))
        st.dataframe(m['scores'].round(4),use_container_width=True)
        st.plotly_chart(px.bar(m['scores'].reset_index(),x='Model',y='MAE (pp)',title='Held-out mean absolute error (lower is better)'),use_container_width=True)
        baseline=m['scores'].loc['Mean baseline','MAE (pp)']; selected=m['scores'].loc[m['selected'],'MAE (pp)']; st.write(f'Holdout MAE improvement versus baseline: {baseline-selected:.3f} percentage points (positive means improvement).')
        st.caption('The tuned models’ training CV scores are selection estimates, not unbiased performance estimates. Held-out results are not used for tuning.')
        p=m['predictions']; fig=px.scatter(p,x=TARGET,y='Prediction',hover_name='locationname',hover_data=['stateabbr'],title='Held-out observed vs. predicted CHD (%)'); lo=min(p.CHD.min(),p.Prediction.min()); hi=max(p.CHD.max(),p.Prediction.max()); fig.add_shape(type='line',x0=lo,y0=lo,x1=hi,y1=hi,line=dict(dash='dash')); st.plotly_chart(fig,use_container_width=True)
        st.plotly_chart(px.scatter(p,x='Prediction',y='Residual',hover_name='locationname',title='Residuals (observed − predicted) with zero reference').add_hline(y=0,line_dash='dash'),use_container_width=True)
        st.subheader('Held-out permutation importance')
        st.plotly_chart(px.bar(m['importance'],x='MAE increase (pp)',y='Feature',error_x='Repeat SD',orientation='h'),use_container_width=True)
        st.caption('Repeat SD is not a confidence interval. Negative importance can arise; correlated features can share importance.')
        st.dataframe(m['coefficients'].to_frame().round(4)); st.caption('Linear coefficients in CHD percentage points per training SD; conditional associations, not effects.')
        st.subheader('Failure cases & state-level error')
        st.dataframe(p.nlargest(10,'Absolute error')[['locationname','stateabbr',TARGET,'Prediction','Residual','Absolute error']],hide_index=True)
        st.dataframe(p.groupby('stateabbr').agg(counties=('Residual','size'),MAE=('Absolute error','mean'),mean_residual=('Residual','mean')).round(3))
        st.json(m['tuning'],expanded=False); st.download_button('Export held-out predictions',p.to_csv(index=False),'heldout_predictions.csv','text/csv')
with tabs[3]:
    st.subheader('PCA and clustering: similar health profiles')
    try: k=clusters(d)
    except Exception as exc: st.error(str(exc)); k=None
    if k:
        st.write(f"PC1 + PC2 explain {k['variance'].sum():.1%} of standardized predictor variance. K-means selected k={k['k']} by silhouette score (exploratory).")
        st.plotly_chart(px.line(k['quality'],x='k',y='Silhouette',markers=True),use_container_width=True)
        cl=k['counties']; subset=cl[cl.stateabbr.isin(state)] if state else cl
        st.plotly_chart(px.scatter(subset,x='PC1',y='PC2',color='Cluster',hover_name='locationname',hover_data=['stateabbr','CHD']),use_container_width=True)
        st.dataframe(k['profile'].round(2)); st.dataframe(k['loadings'].round(3)); st.caption('Clusters use only five health predictors, not CHD. CHD is summarized after clustering. Clusters are descriptive, not validated medical risk categories; PCA is a two-dimensional visualization, clustering uses all standardized features.')
        st.download_button('Export county clusters',cl.to_csv(index=False),'county_clusters.csv','text/csv')
with tabs[4]:
    options=view.set_index('locationid').apply(lambda r:f"{r.locationname}, {r.stateabbr}",axis=1).to_dict()
    county=st.selectbox('Select county',list(options),format_func=options.get)
    row=view.set_index('locationid').loc[county]; st.metric('Observed age-adjusted CHD',f'{row.CHD:.2f}%')
    if 'low_confidence_limit' in row and pd.notna(row.low_confidence_limit) and pd.notna(row.high_confidence_limit): st.write(f'CDC 95% interval: {row.low_confidence_limit:g}–{row.high_confidence_limit:g}% (not model prediction interval).')
    elif 'chd_ci_text' in row and pd.notna(row.chd_ci_text): st.write(f'CDC 95% interval: {row.chd_ci_text}')
    comp=pd.DataFrame({'Selected county':row[FEATURES].astype(float),'All-county median':d[FEATURES].median()}); st.dataframe(comp.round(2)); st.plotly_chart(px.bar(comp.reset_index(),x='index',y=list(comp),barmode='group',labels={'index':'Measure','value':'Prevalence (%)'}),use_container_width=True)
    st.markdown('**Limitations:** CDC values are model-based estimates, not individual patient records. Shared inputs to CDC estimation, spatial dependence, omitted socioeconomic factors, measurement uncertainty, and ecological fallacy limit interpretation. The held-out state design is more demanding than a random county split but is not future-year validation. No causal or individual clinical conclusions are supported. Estimates are not population-weighted in this project.')
    st.markdown('[CDC methodology](https://www.cdc.gov/places/methodology/index.html) • [Data and measure definitions](https://www.cdc.gov/places/)')
