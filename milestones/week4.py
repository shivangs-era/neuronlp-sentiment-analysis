"""Fair reference benchmark. The selected classical model and transformer see the same 300 locked test rows."""
import json,time,sys
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import accuracy_score,f1_score
from joblib import load
from transformers import pipeline
from neuronlp_data import load_split

ROOT=Path(__file__).resolve().parent
CSV=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT.parent/'data'/'IMDB Dataset.csv'
_,test=load_split(CSV); sample=test.sample(n=300,random_state=42)
texts=sample.review.tolist(); labels=sample.label.tolist()
classical=load(ROOT/'sentiment_pipeline.joblib')
modelname='distilbert/distilbert-base-uncased-finetuned-sst-2-english'
revision='714eb0fa89d2f80546fda750413ed43d93601a13'
torch.set_num_threads(2)
transformer=pipeline('sentiment-analysis',model=modelname,revision=revision,device=-1)
# Both models warm up once. Time single-review predictions excluding downloads/loading.
classical.predict([texts[0]]); transformer(texts[0],truncation=True,max_length=512)
start=time.perf_counter(); cp=[int(classical.predict([t])[0]) for t in texts]; t1=time.perf_counter()-start
start=time.perf_counter(); hp=[]
for i,t in enumerate(texts):
    result=transformer(t,truncation=True,max_length=512)[0];hp.append(1 if result['label']=='POSITIVE' else 0)
    if (i+1)%50==0: print('Transformer',i+1,'/ 300',flush=True)
t2=time.perf_counter()-start
results=[{'model':'Selected classical classifier','accuracy':accuracy_score(labels,cp),'macro_f1':f1_score(labels,cp,average='macro'),'ms_per_review':1000*t1/len(texts)},{'model':modelname,'accuracy':accuracy_score(labels,hp),'macro_f1':f1_score(labels,hp,average='macro'),'ms_per_review':1000*t2/len(texts)}]
metrics={'n':300,'seed':42,'device':'CPU; torch threads=2','timing':'single-review inference after one warmup; model load excluded','transformer_max_tokens':512,'transformer_revision':revision,'results':results,'disagreements':int(np.sum(np.array(cp)!=np.array(hp))),'sample_indices':sample.index.tolist()}
(ROOT/'week4_metrics.json').write_text(json.dumps(metrics,indent=2));print(json.dumps(metrics,indent=2))
