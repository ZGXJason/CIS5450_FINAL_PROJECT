"""Compare fixed-day and daily alert strategies with daily capacity and deduplication.
Exploratory evaluation of previously viewed test period. Requires scikit-learn.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.linear_model import LogisticRegression

ROOT=Path(__file__).resolve().parents[1]
T='order_approved_at'; A='order_delivered_customer_date'; P='order_estimated_delivery_date'
TEST=pd.Timestamp('2018-06-19 04:17:02')
df=pd.read_csv(ROOT/'data/processed/olist_cleaned.csv')
for c in [T,A,P,'order_delivered_carrier_date']: df[c]=pd.to_datetime(df[c])
df['known_at']=pd.concat([df[A],df[P].dt.normalize()+pd.Timedelta(days=1)],axis=1).min(axis=1)
base=['promised_delivery_days','item_count','seller_count','purchase_weekday','purchase_hour','approval_duration_hours','total_price','total_freight','customer_state']
# Daily snapshots at approval + integer days; sampled training snapshots balance
# each order's total weight, and use labels resolved before the evaluation cutoff.
def snapshots(d):
    frames=[]
    for age in range(0,61):
        at=d[T]+pd.Timedelta(days=age)
        mask=(at<d.known_at) & (at<TEST if d is train else True)
        if not mask.any(): continue
        a=d.loc[mask].copy(); a['at']=at[mask]; a['age']=age
        a['remaining']=(a[P].dt.normalize()-a['at'].dt.normalize()).dt.days
        a['shipped']=(a.order_delivered_carrier_date<=a['at']).astype(int)
        a['ship_age']=((a['at']-a.order_delivered_carrier_date).dt.total_seconds()/86400).where(a.shipped.eq(1),0)
        frames.append(a)
    return pd.concat(frames,ignore_index=True)
train=df[(df[T]<TEST)&(df.known_at<TEST)].copy()
test=df[df[T]>=TEST].copy()
a=snapshots(train); b=snapshots(test)
features=base+['age','remaining','shipped','ship_age']
for c in ['approval_duration_hours','total_price','total_freight']:
    a[c]=np.log1p(a[c].clip(lower=0)); b[c]=np.log1p(b[c].clip(lower=0))
num=[c for c in features if c!='customer_state']
prep=ColumnTransformer([('num',make_pipeline(SimpleImputer(strategy='median'),StandardScaler()),num),('cat',OneHotEncoder(handle_unknown='ignore'),['customer_state'])])
model=make_pipeline(prep,LogisticRegression(C=10,max_iter=1200,random_state=5450))
weights=1/a.groupby('order_id').order_id.transform('size')
model.fit(a[features],a.late_delivery,logisticregression__sample_weight=weights)
b['score']=model.predict_proba(b[features])[:,1]
b['day']=b['at'].dt.normalize()
# Fixed daily budget is 10% of average daily test cohort arrivals, rounded up.
# Every strategy may only choose eligible orders on that day, without carryover.
calendar=pd.date_range(test[T].min().normalize(),test[T].max().normalize()+pd.Timedelta(days=60),freq='D')
arrivals=test.groupby(test[T].dt.normalize()).size()
budget=int(np.ceil(.1*arrivals.mean()))
print('orders',len(test),'late',int(test.late_delivery.sum()),'budget',budget,'daily new alerts; snapshots',len(b),flush=True)
results=[]
for strategy,age in [('Day 0',0),('Day 3',3),('Day 7',7),('Daily',None)]:
    cand=b if age is None else b[b.age==age]
    chosen=set(); picks=[]
    for _,day in cand.groupby('day',sort=True):
        day=day[~day.order_id.isin(chosen)].sort_values(['score','order_id'],ascending=[False,True]).head(budget)
        chosen.update(day.order_id); picks.append(day)
    picks=pd.concat(picks) if picks else cand.iloc[:0]
    found=picks[picks.late_delivery==1]
    lead=(found[P].dt.normalize()-found['at'].dt.normalize()).dt.days
    nlate=int(test.late_delivery.sum())
    row={'strategy':strategy,'orders':len(test),'delays':nlate,'daily_capacity':budget,'alerts':len(picks),'delays_found':len(found),'recall':len(found)/nlate,'precision':len(found)/len(picks) if len(picks) else 0,'median_lead_days':lead.median(),'found_3plus_days':int((lead>=3).sum()),'found_5plus_days':int((lead>=5).sum()),'repeat_alerts':0}
    results.append(row); print(row,flush=True)
pd.DataFrame(results).to_csv(ROOT/'experiments/strategy_comparison.csv',index=False)
