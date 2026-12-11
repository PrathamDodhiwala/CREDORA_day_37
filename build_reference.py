import numpy as np, pandas as pd, pathlib, shutil, math
from scipy.special import expit
P=pathlib.Path(__file__).parent
rng=np.random.default_rng(37026)
def save(n,d):
 d.to_csv(P/(n+'.csv'),index=False);return d
def emi(p,r,n):
 m=r/12;return p/n if m==0 else p*m/(1-(1+m)**(-n))
def grade(p):return np.array(['AAA','AA','A','BBB','BB','B','CCC','CC','C','Default'])[np.searchsorted([.001,.003,.01,.03,.07,.15,.30,.60,1],p,side='right')]
n=10000
inc=np.round(rng.lognormal(np.log(780000),.55,n),2); obligations=np.round(inc/12*rng.uniform(.03,.45,n),2); living=np.round(inc/12*rng.uniform(.22,.48,n),2); amount=np.round(inc*rng.uniform(.15,1.7,n),2); tenure=rng.choice([12,24,36,48,60],n); rate=rng.uniform(.09,.22,n); util=rng.beta(2,3,n); prev=rng.poisson(.3,n); defaults=rng.binomial(1,.035,n); secured=rng.random(n)<.48; col=np.where(secured,amount*rng.uniform(.7,1.8,n),0); pay=amount*(rate/12)/(1-(1+rate/12)**(-tenure)); foir=(obligations+pay)/(inc/12); dti=obligations/(inc/12); dates=pd.Timestamp('2020-01-01')+pd.to_timedelta(rng.integers(0,1827,n),unit='D'); ids=[f'B{i+1:05}' for i in range(n)]; loans=[f'L{i+1:05}' for i in range(n)]
b=save('borrower_dataset',pd.DataFrame(dict(borrower_id=ids,loan_id=loans,application_date=dates,origination_date=dates,loan_amount_inr=amount,annual_income_inr=inc,employment_months=rng.integers(6,241,n),existing_monthly_obligations_inr=obligations,living_expenses_inr=living,monthly_repayment_inr=pay,tenure_months=tenure,annual_rate=rate,credit_history_months=rng.integers(12,241,n),credit_utilisation=util,existing_loans=rng.integers(0,6,n),previous_delinquencies=prev,previous_defaults=defaults,loan_purpose=rng.choice(['Equipment','Personal','Education','Home improvement'],n),loan_type='Term',secured=secured,collateral_value_inr=col)))
f=save('financial_features',pd.DataFrame(dict(borrower_id=ids,loan_id=loans,monthly_income_inr=inc/12,existing_dti=dti,foir=foir,total_obligations_inr=obligations+pay,disposable_income_inr=inc/12-obligations-pay-living,repayment_capacity_inr=inc/12-obligations-living,ltv=np.divide(amount,col,out=np.full(n,np.nan),where=col>0),collateral_coverage=col/amount,credit_utilisation=util)))
# latent stochastic outcome, never expose latent probability or shocks as predictors
prob=expit(-4+3.0*foir+1.3*util+.55*prev+1.4*defaults+rng.normal(0,.55,n)); y=rng.binomial(1,prob); dpd=np.where(y==1,rng.integers(90,181,n),rng.choice([0,15,30,60],n,p=[.8,.1,.07,.03])); rec=np.where(y==1,amount*rng.uniform(.05,.65,n),np.nan); obs=dates+pd.DateOffset(years=1)
save('outcome_labels',pd.DataFrame(dict(loan_id=loans,borrower_id=ids,outcome_observation_date=obs,default_outcome=y,days_past_due=dpd,repayment_status=np.where(y==1,'Default',np.where(dpd>0,'Late','Current')),recovery_amount_inr=rec,recovery_expenses_inr=rec*.06,recovery_date=pd.Series(obs+pd.Timedelta(days=365)).where(y==1))))
# Independent point-in-time portfolio; all amounts INR, not lakh.
k=1200
out=np.round(rng.lognormal(np.log(450000),.85,k),2); types=rng.choice(['Term','Revolver','Card','Overdraft','Commitment'],k,p=[.6,.15,.1,.1,.05]); limit=np.where(types=='Term',out,out*rng.uniform(1.05,2.4,k)); ccf=np.select([types=='Term',types=='Card',types=='Revolver',types=='Overdraft'],[0,.75,.5,.5],default=.5); pd0=rng.uniform(.005,.06,k); pd1=np.minimum(.8,pd0*rng.lognormal(.05,.7,k)); dp=rng.choice([0,15,30,60,90,120],k,p=[.76,.10,.06,.035,.025,.02]); stage=np.where(dp>=90,3,np.where((dp>=30)|(pd1>=2*pd0),2,1)); pd1=np.where(stage==3,1,pd1); secured=rng.random(k)<.6; collateral=np.where(secured,out*rng.uniform(.5,1.6,k),0); hair=np.where(secured,.25,0); unr=np.full(k,.12); eir=rng.uniform(.09,.16,k); years=rng.integers(1,6,k); industries=rng.choice(['Manufacturing','Retail','Services','Logistics'],k,p=[.4,.25,.25,.1]); segment=rng.choice(['Retail','SME','Corporate'],k,p=[.5,.3,.2]); region=rng.choice(['North','South','West','East'],k); annual_income=out*rng.uniform(1,4,k); existing=annual_income/12*rng.uniform(.05,.3,k); remaining_months=years*12
p=save('loan_portfolio',pd.DataFrame(dict(loan_id=[f'P{i+1:04}' for i in range(k)],reporting_date='2026-03-31',loan_type=types,borrower_segment=segment,industry=industries,geographic_segment=region,outstanding_inr=out,approved_limit_inr=limit,ccf=ccf,origination_pd=pd0,current_pd=pd1,days_past_due=dp,collateral_value_inr=collateral,haircut=hair,unsecured_recovery_rate=unr,recovery_cost_rate=.05,recovery_years=1,eir=eir,remaining_years=years,annual_income_inr=annual_income,existing_monthly_obligations_inr=existing,secured=secured)))
sc=save('stress_scenario_assumptions',pd.DataFrame([('Base',1,1,0,1,1,1,1),('Slowdown',1.25,.95,.002, .95,1,.98,.95),('Recession',2,.75,.01,.7,1.15,.85,.8),('Income decline',1.5,1,0,1,1,.8,1),('Corporate revenue decline',1.4,1,0,1,1,1,.8),('Interest increase',1.2,1,.02,1,1,1,1),('Collateral decline',1,.7,0,1,1,1,1),('Recovery deterioration',1,1,0,.5,1,1,1),('Utilisation increase',1.1,1,0,1,1.3,1,1),('Combined adverse',2.5,.65,.03,.5,1.3,.75,.75)],columns=['scenario','pd_multiplier','collateral_multiplier','rate_increment','recovery_multiplier','drawn_multiplier','income_multiplier','corporate_revenue_multiplier']))
# EAD at default, LGD recovery discounted to default, ECL discounted from default to reporting date.
def calc(s):
 o=np.minimum(limit,out*s.drawn_multiplier); e=o+ccf*(limit-o); pdx=np.minimum(1,pd1*s.pd_multiplier); pdx=np.where(stage==3,1,pdx); st=np.where(stage==3,3,np.where((dp>=30)|(pdx>=2*pd0),2,1)); cv=np.minimum(e,collateral*s.collateral_multiplier*(1-hair)); gross=cv+(e-cv)*unr*s.recovery_multiplier; net=gross*(1-.05)/(1+eir); lgd=np.clip(1-net/e,0,1); el=pdx*lgd*e; rows=[]; survival=np.ones(k); life=np.zeros(k); first=np.zeros(k)
 for t in range(1,6):
  active=years>=t; marginal=survival*pdx*active; exposure=np.where(types=='Term',e*np.maximum(0,(years-t+1)/years),e); # LGD rate fixed across time, EAD amortisation proxy
  loss=marginal*lgd*exposure/(1+eir)**t; loss=np.where(stage==3,np.where(t==1,e*lgd,0),loss); life+=loss
  if t==1:first=loss.copy()
  survival*=1-pdx*active
  if s.scenario=='Base':rows.append(pd.DataFrame(dict(loan_id=p.loan_id,year=t,conditional_pd=pdx,marginal_pd=marginal,survival_end=survival,ead_inr=exposure,lgd=lgd,discount_factor=1/(1+eir)**t,discounted_loss_inr=loss)))
 ecl=np.where(st==1,first,life); affordability=(existing+o*( (eir+s.rate_increment)/12)/(1-(1+(eir+s.rate_increment)/12)**(-remaining_months)))/(annual_income*s.income_multiplier/12)
 return pd.DataFrame(dict(loan_id=p.loan_id,stage=st,pd=pdx,risk_grade=grade(pdx),ead_inr=e,lgd=lgd,net_recovery_pv_inr=net,expected_loss_inr=el,twelve_month_ecl_inr=first,lifetime_ecl_inr=life,selected_ecl_inr=ecl,foir_proxy=affordability)),rows
base,rows=calc(sc.iloc[0]);save('expected_credit_losses',base);save('expected_lifetime_ecl',pd.concat(rows,ignore_index=True)); stress=[]; dist=[]
for s in sc.itertuples(index=False):
 z,_=calc(s); e=z.ead_inr; stress.append(dict(scenario=s.scenario,ead_inr=e.sum(),weighted_pd=np.average(z.pd,weights=e),weighted_lgd=np.average(z.lgd,weights=e),expected_loss_inr=z.expected_loss_inr.sum(),selected_ecl_inr=z.selected_ecl_inr.sum(),mean_foir_proxy=z.foir_proxy.mean(),observed_delinquency_rate=(dp>0).mean(),corporate_dscr_proxy=(305.168493+(2592-1734.32)*(s.corporate_revenue_multiplier-1)+60)/(120+650*s.rate_increment)))
 for g,x in z.groupby('risk_grade'):dist.append(dict(scenario=s.scenario,risk_grade=g,accounts=len(x),ead_inr=x.ead_inr.sum()))
sr=save('expected_stress_results',pd.DataFrame(stress));save('stress_grade_distribution',pd.DataFrame(dist))
# economic scenarios probability weighting
weights=[.6,.25,.15]; weighted=sum(w*calc(sc.iloc[i])[0].selected_ecl_inr for w,i in zip(weights,[0,1,2]));save('scenario_weighted_ecl',pd.DataFrame(dict(loan_id=p.loan_id,weighted_ecl_inr=weighted)))
joined=pd.concat([p,base.drop(columns='loan_id')],axis=1); metrics=[('accounts',k),('outstanding_inr',out.sum()),('ead_inr',base.ead_inr.sum()),('weighted_pd',np.average(base.pd,weights=base.ead_inr)),('weighted_lgd',np.average(base.lgd,weights=base.ead_inr)),('expected_loss_inr',base.expected_loss_inr.sum()),('el_over_ead',base.expected_loss_inr.sum()/base.ead_inr.sum()),('selected_ecl_inr',base.selected_ecl_inr.sum()),('scenario_weighted_ecl_inr',weighted.sum()),('delinquency_account_rate',(dp>0).mean()),('90plus_dpd_rate',(dp>=90).mean()),('high_risk_ead_share',base.loc[base.pd>=.15,'ead_inr'].sum()/base.ead_inr.sum())];save('expected_portfolio_metrics',pd.DataFrame(metrics,columns=['metric','value']))
con=[]
for coln in ['industry','risk_grade','stage','secured','borrower_segment','geographic_segment','loan_type']:
 for v,g in joined.groupby(coln):con.append(dict(dimension=coln,category=str(v),accounts=len(g),ead_inr=g.ead_inr.sum(),ecl_inr=g.selected_ecl_inr.sum(),ead_share=g.ead_inr.sum()/base.ead_inr.sum()))
save('portfolio_concentrations',pd.DataFrame(con));
gnames=['AAA','AA','A','BBB','BB','B','CCC','CC','C','Default']; bounds=[0,.001,.003,.01,.03,.07,.15,.30,.60,1];save('risk_grade_mapping',pd.DataFrame(dict(grade=gnames,lower_inclusive=bounds,upper_exclusive=bounds[1:]+[1],note=['Internal illustrative']*9+['PD exactly 1']))); mat=[]
for i,g in enumerate(gnames):
 a=np.zeros(10)
 if i==9:a[9]=1
 else:
  a[i]=.8;a[min(i+1,9)]+=.1;a[max(i-1,0)]+=.07;a[9]+=.03
 mat.append([g,*a])
save('credit_migration_matrix',pd.DataFrame(mat,columns=['from_grade']+gnames))
params=save('credit_risk_parameters',pd.DataFrame([('cost_of_funds',.07),('operating_cost_rate',.02),('capital_ratio_assumed',.12),('required_capital_return',.15),('target_margin',.02),('sicr_pd_multiple',2),('sicr_dpd',30),('default_dpd',90),('macro_base_weight',.6),('macro_slowdown_weight',.25),('macro_recession_weight',.15)],columns=['parameter','value']))
save('pd_assumptions',p[['loan_id','origination_pd','current_pd','remaining_years']]);save('lgd_assumptions',p[['loan_id','collateral_value_inr','haircut','unsecured_recovery_rate','recovery_cost_rate','recovery_years','eir']]);save('ead_assumptions',p[['loan_id','outstanding_inr','approved_limit_inr','ccf']]);price=[]
for g,lo,hi in zip(gnames[:-1],bounds[:-1],bounds[1:]):
 mid=(lo+hi)/2; premium=mid*.45; price.append([g,mid,.45,premium,.07,.02,.018,.02,.128+premium])
save('expected_risk_pricing',pd.DataFrame(price,columns=['grade','pd','lgd','expected_loss_rate','funding_cost','operating_cost','capital_cost','target_margin','indicative_rate']))
hist=pd.read_csv(P/'source_distress_historical.csv');save('corporate_borrower_financials',hist); h=hist.iloc[-1]; ratios=[]
for r in hist.itertuples():
 debt=r.short_term_debt+r.long_term_debt; z=.717*(r.current_assets-r.current_liabilities)/r.total_assets+.847*r.retained_earnings/r.total_assets+3.107*r.ebit/r.total_assets+.42*r.shareholders_equity/r.total_liabilities+.998*r.revenue/r.total_assets;ratios.append([r.year,r.current_assets/r.current_liabilities,(r.cash+r.accounts_receivable)/r.current_liabilities,debt/r.shareholders_equity,r.ebit/r.interest_expense,r.operating_cash_flow/debt,(debt-r.cash)/r.ebitda,r.ebit/r.revenue,r.operating_cash_flow-r.capex,r.accounts_receivable+r.inventory-r.accounts_payable,z])
save('corporate_ratios',pd.DataFrame(ratios,columns=['year','current_ratio','quick_ratio','debt_equity','interest_coverage','cfo_debt','net_debt_ebitda','operating_margin','fcf_lakh','owc_lakh','altman_zprime']))
corp=[]
for purpose,amt,term,r,c in [('Working capital',100,12,.11,150),('Machinery',150,60,.105,200),('Expansion',250,84,.12,300)]:
 payment=emi(amt,r,term); debtservice=12*payment; corp.append([purpose,amt,term,r,c,payment,debtservice,(305.168493+60)/(120+debtservice),(650+amt)/844,119.168493-debtservice,amt/c])
save('corporate_applications',pd.DataFrame(corp,columns=['purpose','loan_lakh','tenure_months','annual_rate','collateral_lakh','monthly_payment_lakh','annual_new_service_lakh','budget_dscr_proxy','opening_proforma_debt_equity','closing_cash_after_service_lakh','ltv']))
print(pd.DataFrame(metrics));print(sr.to_string(index=False));print(corp);print('defaults',y.sum())
