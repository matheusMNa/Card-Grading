"""Calibracao de P(10) e acuracia por cobertura da camada de decisao (so CPU, so `weekly`, sem `fixed`; D31).
Uso: python3 calibracao_cobertura.py rede2_fanatics_predicoes.csv ablacao_abl_anel_predicoes.csv manifesto.csv
"""
import sys
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
A=pd.read_csv(sys.argv[1])
N=pd.read_csv(sys.argv[2])[['lote','B2']].rename(columns={'B2':'anel'})
M=pd.read_csv(sys.argv[3])[['lote','rho_F']]
d=A.merge(N,on='lote').merge(M,on='lote'); d=d[d.conjunto=='treino'].reset_index(drop=True); d['nota']=d.nota.astype(int); d['negrho']=-d.rho_F
y=d.nota.values; fold=d.fold.values
z=lambda x:(x-x.mean())/x.std()
X=d[['anel','negrho']].apply(z).values
P=np.zeros((len(d),3))
for f in np.unique(fold):
    tr,te=fold!=f,fold==f
    P[te]=LogisticRegression(C=10,max_iter=2000).fit(X[tr],y[tr]).predict_proba(X[te])
pr=np.array([8,9,10])[P.argmax(1)]; conf=P.max(1)
o=np.argsort(-conf)
print('acc total',(pr==y).mean().round(3))
for cov in (1.0,.75,.5,.25,.1):
    k=int(cov*len(d)); idx=o[:k]; print('cobertura',cov,'acc',(pr[idx]==y[idx]).mean().round(3),'prev',np.bincount(pr[idx],minlength=11)[[8,9,10]],'conf min',conf[idx].min().round(3))
# P(10) calibrada: AUC e Brier, e acuracia 10 vs resto
p10=P[:,2]; yb=(y==10).astype(int)
print('AUC P10',round(roc_auc_score(yb,p10),3),'Brier',((p10-yb)**2).mean().round(3),'Brier clima',((yb.mean()-yb)**2).mean().round(3))
bins=np.quantile(p10,np.linspace(0,1,6)); b=np.digitize(p10,bins[1:-1])
print(pd.DataFrame({'bin':b,'p':p10,'y':yb}).groupby('bin').agg(p_med=('p','mean'),freq10=('y','mean'),n=('y','size')).round(3).to_string())
# esperado vs real da nota
Eg=P@np.array([8,9,10]); print('corr Spearman E[g] x nota',pd.Series(Eg).corr(pd.Series(y),method='spearman').round(3))
# 9 vs 8 por rho_F
m=d.nota.isin([9,8]); print('AUC 9x8 -rho_F',round(roc_auc_score((d.nota[m]==9).astype(int),d.negrho[m]),3),'n',m.sum())
