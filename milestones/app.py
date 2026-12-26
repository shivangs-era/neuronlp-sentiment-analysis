"""NeuroNLP Streamlit reference app. Uses a trusted model artifact generated locally."""
import io
import hashlib
from pathlib import Path
import pandas as pd
import streamlit as st
from joblib import load
import numpy as np
from neuronlp_data import clean_text

ROOT=Path(__file__).resolve().parent
MODEL='distilbert/distilbert-base-uncased-finetuned-sst-2-english'
MODEL_REVISION='714eb0fa89d2f80546fda750413ed43d93601a13'
MAX_BYTES=2*1024*1024
MAX_ROWS=5000
MAX_WORDS=15000

@st.cache_resource
def get_model():
    return load(ROOT/'sentiment_pipeline.joblib')

@st.cache_resource
def get_transformer():
    from transformers import pipeline
    return pipeline('sentiment-analysis',model=MODEL,revision=MODEL_REVISION,device=-1)

def valid_text(value):
    if not isinstance(value,str): return False
    return 3<=len(clean_text(value).split())<=MAX_WORDS

def classify(model,texts):
    proba=model.predict_proba(texts)
    indices=proba.argmax(axis=1)
    return [('Positive' if model.classes_[i]==1 else 'Negative',float(proba[j,i])) for j,i in enumerate(indices)]

def analyze_csv(data, filename):
    if not filename.lower().endswith('.csv'): raise ValueError('Choose a .csv file.')
    if not data: raise ValueError('Your CSV is empty.')
    if len(data)>MAX_BYTES: raise ValueError('Use a CSV smaller than 2 MB.')
    try: df=pd.read_csv(io.BytesIO(data),nrows=MAX_ROWS+1,keep_default_na=False)
    except (pd.errors.EmptyDataError,pd.errors.ParserError,UnicodeDecodeError) as e: raise ValueError('Could not read this CSV. Check that it has a header and valid rows.') from e
    if df.empty: raise ValueError('Your CSV contains no data rows.')
    if len(df)>MAX_ROWS: raise ValueError(f'Use at most {MAX_ROWS:,} rows per file.')
    return df

def batch_predictions(model,df,column):
    out=df.copy()
    valid=out[column].map(valid_text)
    out['sentiment_label']='Skipped'; out['model_score']=np.nan
    if valid.any():
        results=classify(model,out.loc[valid,column].tolist())
        out.loc[valid,'sentiment_label']=[r[0] for r in results]
        out.loc[valid,'model_score']=[r[1] for r in results]
    return out

def evidence(model,text):
    vec=model.steps[0][1]; clf=model.steps[-1][1]; x=vec.transform([text]).tocoo()
    weights=clf.coef_[0] if hasattr(clf,'coef_') else clf.feature_log_prob_[1]-clf.feature_log_prob_[0]
    if len(model.steps)==3 and hasattr(model.steps[1][1],'r_'): weights=weights*model.steps[1][1].r_
    terms=vec.get_feature_names_out()
    entries=[(terms[col],float(val*weights[col])) for col,val in zip(x.col,x.data)]
    return pd.DataFrame(sorted(entries,key=lambda p:abs(p[1]),reverse=True)[:8],columns=['Feature','Contribution']).set_index('Feature')

def display_prediction(label,score):
    (st.success if label=='Positive' else st.error)(f'{label} · model score {score:.1%}')


def main():
    st.set_page_config(page_title='NeuroNLP | Sentiment Studio',page_icon='💬',layout='wide')
    st.title('NeuroNLP · Sentiment Studio')
    st.caption('A small experiment in language understanding, reliability and speed.')
    with st.expander('How it works'):
        st.write('The classical model uses word-feature weights and a trained classifier. The optional DistilBERT model was pretrained and fine-tuned on a separate sentiment dataset. A model score is not a calibrated probability of correctness. Neither model understands every kind of text; sarcasm and mixed opinions can be difficult.')
    try: classical=get_model()
    except (FileNotFoundError, OSError, ValueError): st.error('Model file is unavailable. Run the Week 2 training script first.'); return
    single,batch,compare=st.tabs(['Single review','CSV batch','Compare models'])
    with single:
        examples=['The performances were brilliant, and the ending was unforgettable.','This movie was not good at all.','The visuals were impressive, but the story was painfully dull.']
        chosen=st.selectbox('Try an example', ['Write my own']+examples)
        review=st.text_area('Movie or product review',value='' if chosen=='Write my own' else chosen,key='single-review',height=150)
        if st.button('Analyze',key='single-analyze',type='primary'):
            if not valid_text(review): st.warning('Enter at least three words (up to 15,000 words).')
            else:
                label,score=classify(classical,[review])[0]; display_prediction(label,score)
                ev=evidence(classical,review)
                if len(ev): st.subheader('Features influencing this prediction');st.bar_chart(ev, horizontal=True)
                else: st.info('No recognized features in this text.')
    with batch:
        uploaded=st.file_uploader('Upload a review CSV',type=['csv'])
        if uploaded:
            try: df=analyze_csv(uploaded.getvalue(),uploaded.name)
            except ValueError as exc: st.error(str(exc))
            else:
                column=st.selectbox('Which column contains the review text?',df.columns.tolist())
                if st.button('Analyze CSV',type='primary'):
                    result=batch_predictions(classical,df,column)
                    st.session_state['batch_result']=result
                    st.session_state['batch_key']=(hashlib.sha256(uploaded.getvalue()).hexdigest(),column)
                if st.session_state.get('batch_key')==(hashlib.sha256(uploaded.getvalue()).hexdigest(),column):
                    result=st.session_state['batch_result']; counts=result.sentiment_label.value_counts()
                    if counts.get('Skipped',0): st.warning(f"Skipped {counts['Skipped']} blank, short or overlong reviews.")
                    st.dataframe(result,use_container_width=True)
                    st.bar_chart(counts.rename('Reviews'))
                    # Prevent spreadsheet formula execution when results are opened in common spreadsheet apps.
                    safe=result.copy()
                    for c in safe.select_dtypes(include='object'):
                        safe[c]=safe[c].map(lambda x: "'"+x if isinstance(x,str) and x.startswith(('=','+','-','@','\t','\r')) else x)
                    st.download_button('Download results',safe.to_csv(index=False).encode(),file_name='sentiment-results.csv',mime='text/csv')
    with compare:
        comparison=st.text_area('Review for comparison',key='compare-review',height=125)
        if st.button('Compare models',key='compare-analyze',type='primary'):
            if not valid_text(comparison): st.warning('Enter at least three words (up to 15,000 words).')
            else:
                a,b=st.columns(2)
                with a:
                    st.subheader('Classical classifier'); display_prediction(*classify(classical,[comparison])[0])
                with b:
                    st.subheader('DistilBERT')
                    try:
                        result=get_transformer()(comparison,truncation=True,max_length=512)[0]
                        display_prediction(result['label'].title(),result['score'])
                    except Exception as exc: st.warning(f'Transformer is currently unavailable ({type(exc).__name__}). Classical prediction still works.')
                st.caption('The transformer uses up to 512 tokens. Long text may be truncated.')

if __name__=='__main__': main()
