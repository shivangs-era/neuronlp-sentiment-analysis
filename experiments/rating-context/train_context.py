"""Reproduce validation, lock the selection, then compare once on the Week 2 split."""
from pathlib import Path
import argparse
import hashlib
import json
import platform
import time
from concurrent.futures import ProcessPoolExecutor
import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.stats import binomtest
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits
from neuronlp_data import load_split
from scoring import folds, fit_scorer
from review_signals import features, ratings
from model import (SPECS, CANDIDATES, SentimentModel, benchmark, train_head, measure, slices)

HERE = Path(__file__).resolve().parent
CSV_DIGEST = 'dfc447764f82be365fa9c2beef4e8df89d3919e3da95f5088004797d79695aa2'
WEEK2 = [[4492,447],[372,4605]]

def crossfit_one(task):
    fit, hold = task
    scorer = fit_scorer(fit.review, fit.label.to_numpy())
    return pd.DataFrame(features(scorer, hold.review), index=hold.index)

def crossfit(data, jobs):
    # Each review must be scored by a model that did not see it, even for vocabulary.
    tasks = [(data.iloc[i], data.iloc[j]) for i,j in folds(data.label.to_numpy())]
    if jobs==1:
        parts=[crossfit_one(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            parts=list(pool.map(crossfit_one,tasks))
    result=pd.concat(parts,verify_integrity=True).loc[data.index]
    if not result.index.equals(data.index) or not np.isfinite(result.to_numpy()).all():
        raise RuntimeError('Invalid cross-fitted features')
    return result

def paired(y, before, after, mask):
    a,b=(before[mask]==y[mask]),(after[mask]==y[mask])
    wins,losses=int((~a & b).sum()),int((a & ~b).sum())
    n=len(a)
    trials=wins+losses
    rng=np.random.default_rng(2601)
    boot=rng.multinomial(n,[wins/n,losses/n,(n-trials)/n],size=20000)
    ci=np.quantile(100*(boot[:,0]-boot[:,1])/n,[.025,.975])
    return {'fixed':wins,'new_errors':losses,'net':wins-losses,
            'delta_percentage_points':100*(wins-losses)/n,
            'paired_bootstrap_95_pp':ci.tolist(),
            'exact_mcnemar_p':float(binomtest(wins,trials,.5).pvalue if trials else 1.)}

def final_comparison(model, test, reference=None):
    f=pd.DataFrame(features(model.scorer,test.review))
    y=test.label.to_numpy()
    refit=(f['Whole review'].to_numpy()>0).astype(int)
    old=refit if reference is None else np.asarray(reference,dtype=int)
    if old.shape!=y.shape or not np.isin(old,[0,1]).all():
        raise ValueError('Check the reference predictions.')
    pred=model.head.predict(f[SPECS[model.name]])
    groups=slices(test.review)
    sampled=pd.Series(np.flatnonzero(old!=y)).sample(n=5,random_state=42).to_numpy()
    groups['excluding_five']=~np.isin(np.arange(len(test)),sampled)
    before=measure(y,old,groups)
    if reference is not None and before['all']['confusion']!=WEEK2:
        raise RuntimeError('Week 2 confusion matrix changed. Check data and package versions.')
    after=measure(y,pred,groups)
    changes={k:paired(y,old,pred,m) for k,m in groups.items() if m.any()}
    # Include no IMDb review text, IDs or external rating metadata.
    examples=[{'number':j+1,'expected':int(y[i]),'week2':int(old[i]),'new':int(pred[i]),
               'text_ratings_out_of_ten':ratings(test.review.iloc[i])}
              for j,i in enumerate(sampled)]
    return {'reference':'saved_week2' if reference is not None else 'local_refit',
            'week2':before,'updated':after,'paired':changes,'five_previous_errors':examples,
            'local_refit':measure(y,refit,groups)['all'],
            'refit_disagreements_with_reference':int((old!=refit).sum())}

def choose(scores):
    return max(CANDIDATES,key=lambda k:scores[k]['all']['macro_f1'])

def save_outputs(model, validation, test, out):
    out.mkdir(exist_ok=True,parents=True)
    report={'selected':model.name,'validation':validation,'comparison':test,
            'versions':{'python':platform.python_version(),'numpy':np.__version__,
                        'scipy':scipy.__version__,'pandas':pd.__version__,
                        'sklearn':sklearn.__version__,'joblib':joblib.__version__},
            'csv_sha256':CSV_DIGEST,'model_weights':dict(zip(SPECS[model.name],model.head.coef_[0].tolist())),
            'intercept':float(model.head.intercept_[0])}
    (out/'context_results.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    joblib.dump(model,out/'context_sentiment.joblib',compress=3)
    print('Selected:',model.name)
    for group,m in test['updated'].items():
        print(f"{group:>18}  n={m['n']:4d}  {test['week2'][group]['accuracy']:.3%} -> {m['accuracy']:.3%}")
    print('Original five, new labels:', [e['new'] for e in test['five_previous_errors']])
    print('Saved the new model and metrics to',out)

def run(csv, jobs, out):
    then=time.monotonic()
    with csv.open('rb') as fh:
        digest=hashlib.file_digest(fh,'sha256').hexdigest()
    if digest!=CSV_DIGEST:
        raise ValueError('This comparison requires the original IMDb CSV in the recorded order. Check its SHA-256.')
    train,test=load_split(csv)
    dev,val=train_test_split(train,test_size=.2,random_state=7,stratify=train.label)
    print('Four-fold training for validation...',flush=True)
    x=crossfit(dev,jobs)
    base=fit_scorer(dev.review,dev.label.to_numpy())
    v=pd.DataFrame(features(base,val.review),index=val.index)
    scores=benchmark(x,dev.label.to_numpy(),v,val,SPECS)
    selected=choose(scores)
    print('Validation accuracy and macro F1')
    for name,res in scores.items():
        print(f"{name:>16} {res['all']['accuracy']:.3%} {res['all']['macro_f1']:.3%}")
    print('Frozen choice:',selected,'• Refit on 39,660 reviews...',flush=True)
    final_x=crossfit(train,jobs)
    head=train_head(final_x,train.label.to_numpy(),selected)
    final=SentimentModel(fit_scorer(train.review,train.label.to_numpy()),head,selected)
    results=final_comparison(final,test)
    save_outputs(final,scores,results,out)
    print('Elapsed seconds:',round(time.monotonic()-then,1))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv',type=Path)
    parser.add_argument('--jobs',type=int,choices=[1,2],default=1)
    parser.add_argument('--out',type=Path,default=HERE)
    args=parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.csv,args.jobs,args.out)
