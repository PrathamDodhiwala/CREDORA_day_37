from pathlib import Path
import pandas as pd,numpy as np
from fastapi import FastAPI,HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel,Field
P=Path(__file__).resolve().parent.parent/'Day_37_CREDORA'
def read(n):return pd.read_csv(P/(n+'.csv'))
p=read('loan_portfolio'); scenarios=read('stress_scenario_assumptions'); grades=read('risk_grade_mapping')
def calc(s):
 d=p; drawn=np.minimum(d.approved_limit_inr,d.outstanding_inr*s.drawn_multiplier); e=drawn+d.ccf*(d.approved_limit_inr-drawn); pdx=np.where(d.days_past_due>=90,1,np.minimum(1,d.current_pd*s.pd_multiplier)); st=np.where(d.days_past_due>=90,3,np.where((d.days_past_due>=30)|(pdx>=2*d.origination_pd),2,1)); c=np.minimum(e,d.collateral_value_inr*s.collateral_multiplier*(1-d.haircut)); net=(c+(e-c)*d.unsecured_recovery_rate*s.recovery_multiplier)*(1-d.recovery_cost_rate)/(1+d.eir)**d.recovery_years; lgd=np.clip(1-net/e,0,1); surv=np.ones(len(d)); life=np.zeros(len(d)); rows=[]
 for t in range(1,6):
  active=d.remaining_years>=t; m=surv*pdx*active; ex=np.where(d.loan_type=='Term',e*np.maximum(0,(d.remaining_years-t+1)/d.remaining_years),e); loss=np.where(st==3,np.where(t==1,e*lgd,0),m*lgd*ex/(1+d.eir)**t); life+=loss; surv=surv*(1-pdx*active)
  if t==1:first=loss.copy()
  rows.append(pd.DataFrame(dict(loan_id=d.loan_id,year=t,conditional_pd=pdx,marginal_pd=m,survival_end=surv,ead_inr=ex,lgd=lgd,discount_factor=1/(1+d.eir)**t,discounted_loss_inr=loss)))
 r=(d.eir+s.rate_increment)/12; foir=(d.existing_monthly_obligations_inr+drawn*r/(1-(1+r)**(-d.remaining_years*12)))/(d.annual_income_inr*s.income_multiplier/12)
 return pd.DataFrame(dict(loan_id=d.loan_id,stage=st,pd=pdx,risk_grade=grades.grade.to_numpy()[np.searchsorted(grades.lower_inclusive.to_numpy()[1:],pdx,side='right')],ead_inr=e,lgd=lgd,net_recovery_pv_inr=net,expected_loss_inr=pdx*lgd*e,twelve_month_ecl_inr=first,lifetime_ecl_inr=life,selected_ecl_inr=np.where(st==1,first,life),foir_proxy=foir)),pd.concat(rows,ignore_index=True)
base,life=calc(scenarios.iloc[0]); joined=p.merge(base,on='loan_id'); results=[]; stress=[]
for s in scenarios.itertuples():
 z,_=calc(s); results.append(z); e=z.ead_inr; stress.append(dict(scenario=s.scenario,ead_inr=e.sum(),weighted_pd=np.average(z.pd,weights=e),weighted_lgd=np.average(z.lgd,weights=e),expected_loss_inr=z.expected_loss_inr.sum(),selected_ecl_inr=z.selected_ecl_inr.sum(),mean_foir_proxy=z.foir_proxy.mean(),observed_delinquency_rate=(p.days_past_due>0).mean(),corporate_dscr_proxy=(305.168493+(2592-1734.32)*(s.corporate_revenue_multiplier-1)+60)/(120+650*s.rate_increment)))
weighted=.6*results[0].selected_ecl_inr+.25*results[1].selected_ecl_inr+.15*results[2].selected_ecl_inr
checks=[]
for name,actual in [('expected_credit_losses',base),('expected_lifetime_ecl',life),('expected_stress_results',pd.DataFrame(stress)),('scenario_weighted_ecl',pd.DataFrame({'loan_id':p.loan_id,'weighted_ecl_inr':weighted}))]:
 ref=read(name); n=ok=0
 for c in ref.columns:
  if c not in actual:continue
  a=actual[c]; b=ref[c]; good=np.isclose(a,b,rtol=1e-9,atol=1e-6) if pd.api.types.is_numeric_dtype(b) else a.eq(b); n+=len(b);ok+=int(np.sum(good))
 checks.append(dict(reference=name,passed=ok,total=n))
def records(d):return d.astype(object).where(pd.notna(d),None).to_dict('records')
app=FastAPI()
@app.get('/')
def home():return FileResponse(Path(__file__).with_name('index.html'))
@app.get('/api/data')
def data():return dict(loans=records(joined),stress=stress,metrics=records(read('expected_portfolio_metrics')),migration=records(read('credit_migration_matrix')),corporate=records(read('corporate_applications')),ratios=records(read('corporate_ratios')),pricing=records(read('expected_risk_pricing')),checks=checks,model=__import__('json').loads(Path(__file__).with_name('model.json').read_text()))
@app.get('/api/loan/{id}')
def loan(id:str):
 if id not in set(p.loan_id):raise HTTPException(404)
 return records(life[life.loan_id==id])
@app.get('/api/export')
def export():return FileResponse(P/'expected_credit_losses.csv',filename='credit_losses.csv')
class Inputs(BaseModel):
 income:float=Field(gt=0); obligations:float=Field(ge=0); living:float=Field(ge=0); principal:float=Field(gt=0); rate:float=Field(ge=0,le=1); months:int=Field(gt=0,le=600); collateral:float=Field(ge=0)
@app.post('/api/affordability')
def affordability(x:Inputs):
 r=x.rate/12; emi=x.principal/x.months if r==0 else x.principal*r/(1-(1+r)**(-x.months)); return dict(emi=emi,foir=(x.obligations+emi)/x.income,disposable=x.income-x.obligations-x.living-emi,ltv=x.principal/x.collateral if x.collateral else None)
