"""Seven-day delivery-risk experiment; does not modify upstream notebooks.

Run: python experiments/dynamic_risk.py
Requires pandas, numpy, scikit-learn, scipy, catboost (optional: without it only
Logistic results are produced). The final test is an exploratory re-use.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.base import clone
from scipy.special import logit
try:
    from catboost import CatBoostClassifier
except ImportError:
    CatBoostClassifier = None

ROOT = Path(__file__).resolve().parents[1]
T = 'order_approved_at'
A = 'order_delivered_customer_date'
P = 'order_estimated_delivery_date'
VAL = pd.Timestamp('2018-04-12 07:51:25')
TEST = pd.Timestamp('2018-06-19 04:17:02')
DAY = pd.Timedelta(days=7)
SEED = 5450

# Reuse the original, reviewed historical event-time implementation.
notebook = json.loads((ROOT / 'notebooks/backups/04_modeling_approval_only.ipynb').read_text())
source = next(''.join(c['source']) for c in notebook['cells']
              if ''.join(c['source']).startswith('def historical_features('))
exec(source, globals())

df = pd.read_csv(ROOT / 'data/processed/olist_cleaned.csv', dtype={'customer_zip_code_prefix': str})
for col in [T, A, P, 'order_purchase_timestamp', 'order_delivered_carrier_date']:
    df[col] = pd.to_datetime(df[col])
items = pd.read_csv(ROOT / 'data/raw/olist_order_items_dataset.csv')
primary = items.loc[items.groupby('order_id').price.idxmax(), ['order_id', 'seller_id']]
df = df.merge(primary, on='order_id', validate='one_to_one').sort_values([T, 'order_id']).reset_index(drop=True)
df['days'] = (df[A].dt.normalize() - df[T].dt.normalize()).dt.days
df['known_at'] = pd.concat([df[A], df[P].dt.normalize() + pd.Timedelta(days=1)], axis=1).min(axis=1)
df['zip3'] = df.customer_zip_code_prefix.str.zfill(5).str[:3]
df['seller_state'] = df.seller_id + '_' + df.customer_state
# Snapshot seven days after approval; only orders whose outcome is not yet known.
# Excluding already-late cases avoids trivially detecting an already known label.
snapshot = df[T] + DAY
eligible = (df[A] > snapshot) & (df.known_at > snapshot)
q = df.loc[eligible].copy()
q['snapshot'] = snapshot.loc[eligible]
q['snapshot_day'] = q.snapshot.dt.normalize()
q['shipped'] = (q.order_delivered_carrier_date <= q.snapshot).astype(int)
q['ship_age'] = ((q.snapshot - q.order_delivered_carrier_date).dt.total_seconds() / 86400).where(q.shipped.eq(1), 0)
q['remaining'] = (q[P].dt.normalize() - q.snapshot.dt.normalize()).dt.days
assert (q.known_at > q.snapshot).all()

# Historical features include every earlier observable outcome, not just eligible
# snapshots. At prediction time, never use a later delivery or later label.
query = q.copy()
query[T] = query.snapshot
history = historical_features(df, query, q.snapshot.max() + pd.Timedelta(nanoseconds=1))
# The original function supplies all-history and 90-day smoothed rates and counts.
# Compare frozen versus sequential history using the existing original function.

def X(part, dynamic=False, hist=None):
    x = pd.DataFrame(index=part.index)
    for c in ['promised_delivery_days','item_count','seller_count','purchase_weekday',
              'purchase_hour','approval_duration_hours','total_price','total_freight']:
        x[c] = part[c]
    for c in ['approval_duration_hours','total_price','total_freight']:
        x[c] = np.log1p(x[c].clip(lower=0))
    x['customer_state'] = part.customer_state.fillna('missing')
    if dynamic:
        x['days_remaining'] = part.remaining
        x['shipped'] = part.shipped
        x['days_since_shipped'] = part.ship_age
    if hist is not None:
        x = x.join(hist.loc[part.index])
    return x

def logistic_fit(x, y):
    cats = list(x.select_dtypes(include=['object','category']).columns)
    nums = list(x.columns.difference(cats))
    prep = ColumnTransformer([('numeric', make_pipeline(SimpleImputer(strategy='median'), StandardScaler()), nums),
                              ('categorical', OneHotEncoder(handle_unknown='ignore'), cats)])
    m = make_pipeline(prep, LogisticRegression(C=10, max_iter=1500, random_state=SEED))
    return m.fit(x, y)

def cat_fit(x, y):
    cats = list(x.select_dtypes(include=['object','category']).columns)
    m = CatBoostClassifier(iterations=500, depth=4, l2_leaf_reg=30, learning_rate=.05,
        loss_function='Logloss', has_time=True, thread_count=4, random_seed=SEED,
        verbose=False, allow_writing_files=False)
    return m.fit(x, y, cat_features=cats)

def split(cut, end):
    tr = q[(q.snapshot < cut) & (q.known_at < cut)].copy()
    ev = q[(q.snapshot >= cut) & (q.snapshot < end)].copy()
    assert (tr.known_at < cut).all() and (tr.snapshot < cut).all()
    return tr, ev

def eval_daily(part, score):
    d = pd.DataFrame({'day':part.snapshot_day, 'y':part.late_delivery, 'score':score}, index=part.index)
    # Globally aggregate selected and found after ranking each day separately.
    d = d.sort_values(['day','score'], ascending=[True,False], kind='stable')
    d['rank'] = d.groupby('day').cumcount()
    d['n'] = d.groupby('day')['y'].transform('size')
    d['selected'] = d['rank'] < np.ceil(.1*d['n'])
    selected = d[d.selected]
    found = int(selected.y.sum()); positives = int(d.y.sum()); k = len(selected)
    return {'orders':len(d),'late':positives,'selected':k,'found':found,
            'recall':found/positives if positives else np.nan,
            'precision':found/k if k else np.nan,
            'lift':(found/k)/(positives/len(d)) if positives and k else np.nan}

def frozen_history(part, cut):
    z = part.copy(); z[T] = z.snapshot
    return historical_features(df, z, cut)

def run_period(name, cut, end):
    tr, ev = split(cut,end)
    print(f'\n{name}: training={len(tr)}, eligible evaluation={len(ev)}, delays={ev.late_delivery.sum()}')
    rows=[]
    # Baseline is approval-time features evaluated on the same day-7 cohort.
    variants = [('approval features', False, None),
                ('dynamic only', True, None),
                ('dynamic + sequential history', True, history),
                ('dynamic + frozen history', True, 'frozen')]
    for label,dyn,h in variants:
        htrain = history if h is not None else None
        heval = frozen_history(ev,cut) if isinstance(h,str) else h
        xt, xe = X(tr,dyn,htrain), X(ev,dyn,heval)
        models = [('Logistic Regression',logistic_fit)]
        if CatBoostClassifier is not None: models.append(('CatBoost',cat_fit))
        predictions = {}
        for model_name,fit in models:
            model=fit(xt,tr.late_delivery)
            p=model.predict_proba(xe)[:,1]
            predictions[model_name] = p
            result=eval_daily(ev,p)
            rows.append({'period':name,'model':model_name,'features':label,**result})
            print(model_name, label, result, flush=True)
        if CatBoostClassifier is not None:
            # Rolling out-of-fold predictions train the same logistic meta-model.
            # Each fold uses only snapshots and outcomes known before its start.
            oof_x, oof_y = [], []
            for start, stop in zip(pd.to_datetime(['2017-10-01','2018-01-01','2018-03-01']),
                                   pd.to_datetime(['2018-01-01','2018-03-01',str(cut)])):
                if start >= cut:
                    continue
                stop = min(stop, cut)
                a, b = split(start, stop)
                # Only labels available by the evaluation cutoff can train meta-model.
                b = b[b.known_at < cut]
                if len(b) == 0 or a.late_delivery.nunique() < 2:
                    continue
                hb = frozen_history(b,start) if isinstance(h,str) else h
                xa, xb = X(a,dyn,htrain), X(b,dyn,hb)
                pl = logistic_fit(xa,a.late_delivery).predict_proba(xb)[:,1]
                pc = cat_fit(xa,a.late_delivery).predict_proba(xb)[:,1]
                oof_x.append(np.column_stack([pl,pc])); oof_y.append(b.late_delivery.to_numpy())
            if oof_x and np.unique(np.concatenate(oof_y)).size == 2:
                meta = make_pipeline(StandardScaler(), LogisticRegression(C=.1, max_iter=1000))
                meta.fit(logit(np.clip(np.concatenate(oof_x),1e-6,1-1e-6)), np.concatenate(oof_y))
                pair = np.column_stack([predictions['Logistic Regression'],predictions['CatBoost']])
                p = meta.predict_proba(logit(np.clip(pair,1e-6,1-1e-6)))[:,1]
                result=eval_daily(ev,p)
                rows.append({'period':name,'model':'Stacking','features':label,**result})
                print('Stacking',label,result,flush=True)
    return rows

print('CatBoost available:', CatBoostClassifier is not None, flush=True)
print('All cleaned orders:',len(df),'eligible day-7 snapshots:',len(q), flush=True)
# Split validation by snapshot time; later half is not a new untouched holdout.
MID = pd.Timestamp('2018-05-12 20:10:24')
rows=[]
for name,start,end in [('Validation early', VAL,MID),('Validation later', MID,TEST),
                       ('Exploratory reused test', TEST,q.snapshot.max()+pd.Timedelta(seconds=1))]:
    rows.extend(run_period(name,start,end))
out = pd.DataFrame(rows)
out.to_csv(ROOT/'experiments/dynamic_risk_results.csv',index=False)
print('\nSaved experiments/dynamic_risk_results.csv')
