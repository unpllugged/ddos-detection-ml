"""PR6: reproduce PR5 Random Forest baseline; default requires real MLflow."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[key]='1'
import argparse,hashlib,json,platform,subprocess,time
from pathlib import Path
from contextlib import nullcontext
import numpy as np,pandas as pd,sklearn,joblib,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score,precision_score,recall_score,accuracy_score,roc_auc_score,confusion_matrix,classification_report,ConfusionMatrixDisplay
from scripts.verify_data import verify
ROOT=Path(__file__).resolve().parent

def git_commit():
    if os.getenv('GIT_COMMIT','unknown')!='unknown': return os.environ['GIT_COMMIT']
    try: return subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True,stderr=subprocess.DEVNULL).strip()
    except (OSError,subprocess.CalledProcessError): return 'unknown'

def main():
    p=argparse.ArgumentParser(); p.add_argument('--local-only',action='store_true'); p.add_argument('--repeat',type=int,default=2); p.add_argument('--output',default='results'); args=p.parse_args()
    if args.repeat<1: p.error('--repeat must be >= 1')
    checksum=verify(ROOT/'data')
    df=pd.read_csv(ROOT/'data/dataset.csv',float_precision='round_trip'); X=df.drop(columns='label').to_numpy(); y=df.label.to_numpy()
    Xtr,Xva,ytr,yva=train_test_split(X,y,test_size=.2,stratify=y,random_state=42)
    params=dict(model='RandomForest',n_estimators=100,max_depth='None',random_state=42,n_jobs=1,test_size=.2,stratify=True,n_train=len(ytr),n_val=len(yva),preprocess='median + StandardScaler')
    tags=dict(git_commit=git_commit(),data_md5=checksum['md5'],data_sha256=checksum['sha256'],python=platform.python_version(),sklearn=sklearn.__version__,numpy=np.__version__,pandas=pd.__version__,platform=platform.platform(),dataset='synthetic_PR4_PR5')
    out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    mlflow=None
    if not args.local_only:
        import mlflow
        import mlflow.sklearn
        from mlflow.models import infer_signature
        mlflow.set_tracking_uri(os.getenv('MLFLOW_TRACKING_URI',(ROOT/'mlruns').as_uri()))
        mlflow.set_experiment('reproducibility-benchmark'); tags['mlflow']=mlflow.__version__
    rows=[]
    for i in range(args.repeat):
        name='rf_baseline' if i==0 else f'rf_repeatability_check_{i}'
        folder=out/name; folder.mkdir(exist_ok=True)
        with (mlflow.start_run(run_name=name) if mlflow else nullcontext()) as run:
            if mlflow: mlflow.log_params(params); mlflow.set_tags(tags)
            model=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),RandomForestClassifier(n_estimators=100,random_state=42,n_jobs=1))
            start=time.perf_counter(); model.fit(Xtr,ytr); elapsed=time.perf_counter()-start
            pred=model.predict(Xva); prob=model.predict_proba(Xva)[:,1]
            tn,fp,fn,tp=confusion_matrix(yva,pred,labels=[0,1]).ravel()
            metrics=dict(f1_score=f1_score(yva,pred,average='weighted'),f1_macro=f1_score(yva,pred,average='macro'),f1_attack=f1_score(yva,pred),precision_macro=precision_score(yva,pred,average='macro'),recall_macro=recall_score(yva,pred,average='macro'),accuracy=accuracy_score(yva,pred),roc_auc=roc_auc_score(yva,prob),train_time_s=elapsed,tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp))
            pd.DataFrame({'y_true':yva,'y_pred':pred,'p_attack':prob}).to_csv(folder/'predictions.csv',index=False,float_format='%.17g')
            ph=hashlib.sha256((folder/'predictions.csv').read_bytes()).hexdigest()
            joblib.dump(model,folder/'model.joblib',compress=3)
            (folder/'classification.txt').write_text(classification_report(yva,pred),encoding='utf-8')
            disp=ConfusionMatrixDisplay.from_predictions(yva,pred,display_labels=['Normal (0)','Attack (1)'],colorbar=False,cmap='Blues'); disp.ax_.set_title('Random Forest — synthetic PR4/PR5'); disp.figure_.tight_layout(); disp.figure_.savefig(folder/'confusion.png',dpi=180); plt.close(disp.figure_)
            record=dict(name=name,tracking='MLflow' if mlflow else 'local JSON (not MLflow)',run_id=run.info.run_id if mlflow else None,params=params,tags=tags,metrics=metrics,prediction_sha256=ph)
            (folder/'run.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
            if mlflow:
                mlflow.log_metrics(metrics); mlflow.set_tag('prediction_sha256',ph)
                for f in ('predictions.csv','classification.txt','confusion.png','run.json'): mlflow.log_artifact(str(folder/f))
                mlflow.sklearn.log_model(model,'random_forest_model',signature=infer_signature(Xtr[:10],model.predict(Xtr[:10])),input_example=Xtr[:5])
            rows.append(dict(run=name,**metrics,prediction_sha256=ph))
            print(json.dumps(rows[-1]),flush=True)
    pd.DataFrame(rows).to_csv(out/'runs.csv',index=False)
    invariant=[k for k in rows[0] if k not in ('run','train_time_s')]
    equal=all(all(r[k]==rows[0][k] for k in invariant) for r in rows)
    (out/'repeatability.json').write_text(json.dumps(dict(runs=len(rows),equal_quality_and_predictions=equal,excluded_from_equality=['train_time_s']),indent=2))
    assert equal, 'Quality or prediction mismatch'
if __name__=='__main__': main()
