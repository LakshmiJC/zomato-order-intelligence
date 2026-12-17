"""Part B Stage 2: cancellation-risk classification with cost-sensitive thresholding."""
from __future__ import annotations
import json, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import accuracy_score, average_precision_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.base import clone
from joblib import dump
warnings.filterwarnings("ignore")
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from src.features import build_preprocessor, add_order_features, FORBIDDEN_FEATURES
DATA=ROOT/"data"; MODELS=ROOT/"models"; REPORTS=ROOT/"reports"
for p in (MODELS,REPORTS): p.mkdir(exist_ok=True)
SEED=42; FN_COST=120; FP_COST=15

def cost_per_1000(y,p,t):
    pred=(p>=t).astype(int)
    return float(1000*np.sum(((y==1)&(pred==0))*FN_COST + ((y==0)&(pred==1))*FP_COST)/len(y))
def calc_metrics(y,p,t):
    pred=(p>=t).astype(int)
    return {"precision":float(precision_score(y,pred,zero_division=0)),"recall":float(recall_score(y,pred,zero_division=0)),
    "F1":float(f1_score(y,pred,zero_division=0)),"PR_AUC":float(average_precision_score(y,p)),
    "ROC_AUC":float(roc_auc_score(y,p)),"accuracy":float(accuracy_score(y,pred)),"cost_INR_per_1000":cost_per_1000(y,p,t)}
def make_x(train,other):
    freq=train.restaurant_id.value_counts(normalize=True).to_dict()
    a=add_order_features(train,freq); b=add_order_features(other,freq)
    for frame in (a,b):
        frame["hour_sin"]=np.sin(2*np.pi*frame.order_hour/24)
        frame["hour_cos"]=np.cos(2*np.pi*frame.order_hour/24)
        frame["distance_rain_interaction"]=frame.distance_km*frame.weather.isin(["rain","heavy_rain"]).astype(int)
    drop=[c for c in FORBIDDEN_FEATURES if c in a.columns]
    return a.drop(columns=drop),b.drop(columns=drop)
def main():
    train=pd.read_csv(DATA/"train.csv"); test=pd.read_csv(DATA/"test.csv")
    y=train.cancelled.astype(int).to_numpy(); yt=test.cancelled.astype(int).to_numpy()
    X,Xt=make_x(train,test)
    assert not ({"refund_issued","delivery_time_min","cancelled","order_id","customer_id"} & set(X.columns))
    counts=pd.Series(y).value_counts().sort_index(); dummy=np.zeros(len(yt),dtype=int)
    dummy_acc=float(accuracy_score(yt,dummy)); no_skill=float(y.mean())
    cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=SEED); pre=build_preprocessor(X,True)
    candidates={
      "logistic_default":Pipeline([("pre",pre),("model",LogisticRegression(max_iter=3000,random_state=SEED))]),
      "logistic_balanced":Pipeline([("pre",pre),("model",LogisticRegression(max_iter=3000,class_weight="balanced",random_state=SEED))]),
      "random_forest_balanced":Pipeline([("pre",pre),("model",RandomForestClassifier(n_estimators=350,min_samples_leaf=2,class_weight="balanced",random_state=SEED,n_jobs=-1))])}
    try:
        from imblearn.pipeline import Pipeline as ImbPipeline
        from imblearn.over_sampling import SMOTE, ADASYN
        candidates["logistic_smote"]=ImbPipeline([("pre",pre),("sampler",SMOTE(random_state=SEED)),("model",LogisticRegression(max_iter=3000,random_state=SEED))])
        candidates["logistic_adasyn"]=ImbPipeline([("pre",pre),("sampler",ADASYN(random_state=SEED)),("model",LogisticRegression(max_iter=3000,random_state=SEED))])
    except Exception as exc: print("imblearn approaches unavailable:",repr(exc))
    try:
        from xgboost import XGBClassifier
        scale=float((y==0).sum()/max(1,(y==1).sum()))
        candidates["xgboost_weighted"]=Pipeline([("pre",pre),("model",XGBClassifier(n_estimators=500,max_depth=4,learning_rate=.04,subsample=.85,colsample_bytree=.85,scale_pos_weight=scale,eval_metric="aucpr",random_state=SEED,n_jobs=-1))])
    except Exception as exc: print("XGBoost unavailable:",repr(exc))
    # Explicit leakage demonstration only; never used for model selection or deployment.
    leak_cols=["refund_issued","delivery_time_min"]
    leak_x=X.copy()
    for col in leak_cols:
        leak_x[col]=train[col]
    leak_pre=build_preprocessor(leak_x,True)
    leak_pipe=Pipeline([("pre",leak_pre),("model",LogisticRegression(max_iter=3000,random_state=SEED))])
    leak_prob=cross_val_predict(clone(leak_pipe),leak_x,y,cv=cv,method="predict_proba",n_jobs=1)[:,1]
    leak_auc=float(roc_auc_score(y,leak_prob))
    cv_rows=[]; oof={}
    for name,model in candidates.items():
        try:
            prob=cross_val_predict(clone(model),X,y,cv=cv,method="predict_proba",n_jobs=1)[:,1]; oof[name]=prob
            fold=[]
            for tr,va in cv.split(X,y):
                m=clone(model).fit(X.iloc[tr],y[tr]); fold.append(average_precision_score(y[va],m.predict_proba(X.iloc[va])[:,1]))
            cv_rows.append({"approach":name,"PR_AUC_mean":float(np.mean(fold)),"PR_AUC_std":float(np.std(fold)),"OOF_PR_AUC":float(average_precision_score(y,prob))})
        except Exception as exc: print("Approach skipped",name,repr(exc))
    if not oof: raise RuntimeError("No candidate model completed CV.")
    table=pd.DataFrame(cv_rows).sort_values(["PR_AUC_mean","PR_AUC_std"],ascending=[False,True])
    best_name=str(table.iloc[0].approach); best=candidates[best_name]; oofp=oof[best_name]
    thresholds=np.round(np.arange(.05,.951,.01),2)
    cost=pd.DataFrame([{"threshold":float(t),"cost_INR_per_1000":cost_per_1000(y,oofp,t),
      "precision":precision_score(y,(oofp>=t).astype(int),zero_division=0),"recall":recall_score(y,(oofp>=t).astype(int),zero_division=0),
      "F1":f1_score(y,(oofp>=t).astype(int),zero_division=0)} for t in thresholds])
    threshold=float(cost.loc[cost.cost_INR_per_1000.idxmin(),"threshold"])
    best.fit(X,y); p=best.predict_proba(Xt)[:,1]
    locked=calc_metrics(yt,p,threshold); default=calc_metrics(yt,p,.5)
    cm=confusion_matrix(yt,(p>=threshold).astype(int),labels=[0,1]); tn,fp,fn,tp=cm.ravel()
    hp=tp/(tp+fp) if tp+fp else 0.; hr=tp/(tp+fn) if tp+fn else 0.; hf=2*hp*hr/(hp+hr) if hp+hr else 0.
    assert np.isclose(hp,locked["precision"]) and np.isclose(hr,locked["recall"]) and np.isclose(hf,locked["F1"])
    shap_text="Selected model is not tree-based; SHAP tree explainer is not applicable."
    shap_table=pd.DataFrame()
    if "random_forest" in best_name or "xgboost" in best_name:
        try:
            import shap
            trf=best.named_steps["pre"].transform(X.sample(min(300,len(X)),random_state=SEED))
            expl=shap.TreeExplainer(best.named_steps["model"]); sv=expl.shap_values(trf)
            if isinstance(sv,list): sv=sv[-1]
            arr=np.asarray(sv)
            if arr.ndim==3: arr=arr[:,:,1]
            try: names=best.named_steps["pre"].get_feature_names_out()
            except Exception: names=[f"feature_{i}" for i in range(arr.shape[1])]
            shap_table=pd.DataFrame({"feature":names,"mean_abs_shap":np.abs(arr).mean(axis=0)}).sort_values("mean_abs_shap",ascending=False).head(5)
            shap_text="Tree SHAP mean absolute contribution computed on a fixed 300-row training sample."
        except Exception as exc: shap_text=f"SHAP unavailable in this runtime: {type(exc).__name__}: {exc}"
    dump(best,MODELS/"cancel_pipeline.joblib",compress=3)
    (MODELS/"cancel_threshold.json").write_text(json.dumps({"threshold":threshold,"false_negative_cost_inr":FN_COST,"false_positive_cost_inr":FP_COST,"selected_model":best_name},indent=2))
    size=(MODELS/"cancel_pipeline.joblib").stat().st_size
    lines=["# Part B — Stage 2: cancellation-risk classification","",
    "Positive class: cancelled=1. False negative cost is INR 120; false positive cost is INR 15.",
    f"Class counts train: {json.dumps({str(k):int(v) for k,v in counts.items()})}; test: {json.dumps({str(k):int(v) for k,v in pd.Series(yt).value_counts().sort_index().items()})}. Never-cancelled dummy test accuracy: {dummy_acc:.4f}. No-skill PR-AUC baseline (training positive prevalence): {no_skill:.4f}.",
    "Accuracy is misleading for a rare positive class because a majority predictor can score well while detecting no cancellations. ROC-AUC may look optimistic under imbalance; PR-AUC focuses on precision and recall for cancellations.",
    f"Leakage demonstration OOF ROC-AUC with refund_issued and delivery_time_min: {leak_auc:.5f}. This inflated diagnostic is intentionally excluded from the operational model.",
    "## Leakage demonstration","The leakage demonstration is a separate diagnostic only: train a logistic regression with refund_issued and delivery_time_min to show the artificially inflated ROC-AUC, then exclude both from the operational model. They are unavailable at order time; refund_issued is derived from cancellation.",
    "## Five-fold stratified CV comparison (seed 42)","",table.round(4).to_markdown(index=False),"",
    "SMOTE and ADASYN are placed inside the imbalanced-learn pipeline, so they operate only on training folds. Validation and test folds are never oversampled.",
    "## Cost threshold sweep from out-of-fold training probabilities","",cost.to_markdown(index=False),"",
    f"Chosen threshold: {threshold:.2f}; selected using training OOF probabilities only.",
    "## Locked test results","At selected threshold: "+json.dumps(locked,indent=2),"At default 0.50: "+json.dumps(default,indent=2),
    f"Confusion matrix TN={tn}, FP={fp}, FN={fn}, TP={tp}. Hand metrics: precision={hp:.6f}, recall={hr:.6f}, F1={hf:.6f}; equality assertions passed.",
    "## SHAP","",shap_text,"",shap_table.to_markdown(index=False) if not shap_table.empty else "No global SHAP table produced.","",
    f"Saved models/cancel_pipeline.joblib ({size} bytes; under 25 MB: {size<25*1024*1024}) and models/cancel_threshold.json.",
    "Only load model files from a trusted repository source."]
    (REPORTS/"partb_cancel_risk.md").write_text("\\n".join(lines),encoding="utf-8")
    print("Cancellation Stage 2 complete:",best_name,"threshold",threshold,"test metrics",locked)
if __name__=="__main__": main()
