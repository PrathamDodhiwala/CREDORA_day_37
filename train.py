from pathlib import Path
import pandas as pd,numpy as np,json
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier,GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss,precision_score,recall_score,f1_score,confusion_matrix
P=Path(__file__).resolve().parent.parent/'Day_37_CREDORA'
d=pd.read_csv(P/'borrower_dataset.csv').merge(pd.read_csv(P/'financial_features.csv'),on=['loan_id','borrower_id']).merge(pd.read_csv(P/'outcome_labels.csv'),on=['loan_id','borrower_id']); year=pd.to_datetime(d.application_date).dt.year
X=d[['foir','credit_utilisation_x','previous_delinquencies','previous_defaults','existing_dti','employment_months','credit_history_months']]; y=d.default_outcome
# Purge full intervening year between training, calibration and test cohorts.
a=year==2020;b=year==2022;c=year==2024
models={'Logistic regression':make_pipeline(StandardScaler(),LogisticRegression()),'Decision tree':DecisionTreeClassifier(max_depth=4,random_state=37),'Random forest':RandomForestClassifier(n_estimators=100,max_depth=5,random_state=37),'Gradient boosting':GradientBoostingClassifier(max_depth=2,random_state=37)}
try:
 from xgboost import XGBClassifier
 models['XGBoost']=XGBClassifier(n_estimators=80,max_depth=3,n_jobs=2,random_state=37)
except ImportError:pass
out=[]
for name,m in models.items():
 m.fit(X[a],y[a]); cal=LogisticRegression().fit(m.predict_proba(X[b])[:,1,None],y[b]); prob=cal.predict_proba(m.predict_proba(X[c])[:,1,None])[:,1]; pred=prob>=.5; auc=roc_auc_score(y[c],prob);out.append(dict(model=name,roc_auc=auc,average_precision=average_precision_score(y[c],prob),brier=brier_score_loss(y[c],prob),precision=precision_score(y[c],pred,zero_division=0),recall=recall_score(y[c],pred),f1=f1_score(y[c],pred),confusion=confusion_matrix(y[c],pred).tolist()))
Path(__file__).with_name('model.json').write_text(json.dumps(dict(train=int(a.sum()),calibration=int(b.sum()),test=int(c.sum()),defaults=int(y.sum()),results=out),indent=2));print(out)
