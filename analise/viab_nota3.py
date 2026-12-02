"""Viabilidade de uma nota de 3 classes (10, 9, 8) a partir de escores ja existentes (so CPU, so `weekly`; D30).
Uso: python3 viab_nota3.py rede2_fanatics_predicoes.csv ablacao_abl_anel_predicoes.csv manifesto.csv
Camada: regressao logistica multinomial sobre os escores padronizados, folds por carta; IC por bootstrap de cartas.
Nao usa `fixed`.
"""
import sys
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score, f1_score
A=pd.read_csv(sys.argv[1])
N=pd.read_csv(sys.argv[2])[['lote','B2']].rename(columns={'B2':'anel'})
M=pd.read_csv(sys.argv[3])[['lote','rho_F']]
d=A.merge(N,on='lote').merge(M,on='lote'); d=d[d.conjunto=='treino'].reset_index(drop=True)
d['nota']=d.nota.astype(int); d['full']=d.B2
print(len(d), d.nota.value_counts().to_dict(), d.chave.nunique())
d['negrho']=-d.rho_F
def zs(x): return (x-x.mean())/x.std()
feats={'rho_F':['negrho'],'B2 anel':['anel'],'B2 inteira (com moldura)':['full'],'anel + rho_F':['anel','negrho']}
rng=np.random.default_rng(0)
y=d.nota.values; fold=d.fold.values
def cv_pred(cols):
    X=d[cols].apply(zs).values; P=np.zeros((len(d),3)); cl=[8,9,10]
    for f in np.unique(fold):
        tr,te=fold!=f,fold==f
        m=LogisticRegression(C=10,max_iter=2000).fit(X[tr],y[tr]); P[te]=m.predict_proba(X[te])
    return P  # colunas 8,9,10
def met(P,idx):
    yy=y[idx]; pr=np.array([8,9,10])[P[idx].argmax(1)]
    return dict(acc=(pr==yy).mean(), erro2=(abs(pr-yy)==2).mean(), qwk=cohen_kappa_score(yy,pr,weights='quadratic'), f1=f1_score(yy,pr,average='macro'))
chaves=d.chave.unique(); grp={c:np.where(d.chave.values==c)[0] for c in chaves}
for nome,cols in feats.items():
    P=cv_pred(cols); pt=met(P,np.arange(len(d)))
    bs=[]
    for b in range(1000):
        cs=rng.choice(chaves,len(chaves)); idx=np.concatenate([grp[c] for c in cs]); bs.append(met(P,idx))
    out={k:(round(pt[k],3),)+tuple(np.round(np.percentile([x[k] for x in bs],[2.5,97.5]),3)) for k in pt}
    pr=np.array([8,9,10])[P.argmax(1)]
    cm=pd.crosstab(pd.Series(y,name='real'),pd.Series(pr,name='prev'))
    print('\n',nome,out); print(cm.to_string())
