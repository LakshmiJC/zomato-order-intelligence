"""Part B Stage 1: ETA regression. Run from repository root."""
from __future__ import annotations
import hashlib, json, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, KFold, cross_val_score, GridSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from joblib import dump
warnings.filterwarnings("ignore")
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from src.features import make_model_frame, build_preprocessor, leakage_register
DATA=ROOT/"data"; MODELS=ROOT/"models"; REPORTS=ROOT/"reports"; EXP=ROOT/"experiments"
for p in (MODELS,REPORTS,EXP): p.mkdir(exist_ok=True)

def rmse(y,p): return float(np.sqrt(mean_squared_error(y,p)))
def metrics(y,p): return {"RMSE":rmse(y,p),"MAE":float(mean_absolute_error(y,p)),"R2":float(r2_score(y,p))}

def main():
    train=pd.read_csv(DATA/"train_imputed.csv"); test=pd.read_csv(DATA/"test_imputed.csv")
    Xall,Xtest,_=make_model_frame(train,test); yall=train.delivery_time_min.astype(float); ytest=test.delivery_time_min.astype(float)
    Xtr,Xval,ytr,yval=train_test_split(Xall,yall,test_size=.20,random_state=42)
    prep=build_preprocessor(Xtr,True); A=prep.fit_transform(Xtr); V=prep.transform(Xval); T=prep.transform(Xtest)
    cv=KFold(n_splits=5,shuffle=True,random_state=42); runs=[]
    baseline=metrics(ytest,np.full(len(ytest),ytr.mean()))
    lin=LinearRegression().fit(A,ytr); runs.append(("LinearRegression",lin,metrics(yval,lin.predict(V))))
    knn_rows=[]
    for k in range(3,32,2):
        scores=-cross_val_score(KNeighborsRegressor(n_neighbors=k,weights="distance"),A,ytr,cv=cv,scoring="neg_root_mean_squared_error",n_jobs=-1)
        knn_rows.append({"k":k,"cv_rmse_mean":scores.mean(),"cv_rmse_std":scores.std()})
    knn_table=pd.DataFrame(knn_rows); best_k=int(knn_table.loc[knn_table.cv_rmse_mean.idxmin(),"k"])
    knn=KNeighborsRegressor(n_neighbors=best_k,weights="distance").fit(A,ytr); runs.append((f"KNN_k{best_k}",knn,metrics(yval,knn.predict(V))))
    reg_rows=[]
    for name,est,grid in [("Ridge",Ridge(),{"alpha":np.logspace(-3,3,10)}),("Lasso",Lasso(max_iter=20000),{"alpha":np.logspace(-3,2,10)}),("ElasticNet",ElasticNet(max_iter=20000),{"alpha":np.logspace(-3,2,10),"l1_ratio":[.2,.5,.8]})]:
        gs=GridSearchCV(est,grid,cv=cv,scoring="neg_root_mean_squared_error",n_jobs=-1).fit(A,ytr)
        runs.append((name,gs.best_estimator_,metrics(yval,gs.best_estimator_.predict(V))))
        reg_rows.append({"model":name,"best_params":json.dumps(gs.best_params_),"cv_rmse":-gs.best_score_,"zero_coefficients":int(np.sum(np.isclose(gs.best_estimator_.coef_,0))) if name=="Lasso" else "n/a"})
    rf=RandomForestRegressor(n_estimators=300,min_samples_leaf=2,max_features=.8,bootstrap=True,oob_score=True,random_state=42,n_jobs=-1).fit(A,ytr)
    runs.append(("RandomForest",rf,metrics(yval,rf.predict(V))))
    xgb=None
    try:
        from xgboost import XGBRegressor
        xgb=XGBRegressor(n_estimators=1000,max_depth=5,learning_rate=.035,subsample=.85,colsample_bytree=.85,reg_lambda=2,objective="reg:squarederror",eval_metric="rmse",early_stopping_rounds=40,random_state=42,n_jobs=-1)
        xgb.fit(A,ytr,eval_set=[(V,yval)],verbose=False); runs.append(("XGBoost",xgb,metrics(yval,xgb.predict(V))))
    except Exception as exc: print("XGBoost not run:",repr(exc))
    val=pd.DataFrame([{"model":n,**m} for n,_,m in runs]).sort_values("RMSE")
    chosen_name=str(val.iloc[0].model); chosen={n:m for n,m,_ in runs}[chosen_name]
    prep.fit(Xall); Aall=prep.transform(Xall)
    if chosen_name=="XGBoost":
        from xgboost import XGBRegressor
        best_iter=int(getattr(chosen,"best_iteration",999))
        chosen=XGBRegressor(n_estimators=max(1,best_iter+1),max_depth=5,learning_rate=.035,subsample=.85,colsample_bytree=.85,reg_lambda=2,objective="reg:squarederror",eval_metric="rmse",random_state=42,n_jobs=-1)
    chosen.fit(Aall,yall); pred=chosen.predict(prep.transform(Xtest)); final=metrics(ytest,pred)
    test_table=pd.DataFrame([{"model":"Training-mean baseline",**baseline},{"model":chosen_name,**final}])
    raw_test=pd.read_csv(DATA/"test.csv"); err=np.abs(ytest.to_numpy()-pred)
    bands=pd.cut(raw_test.distance_km,[-np.inf,2,5,10,np.inf],labels=["0-2 km","2-5 km","5-10 km",">10 km"])
    slices=pd.DataFrame({"distance_band":bands.astype(str),"abs_error":err}).groupby("distance_band",observed=False).agg(n=("abs_error","size"),mae=("abs_error","mean"),error_sd=("abs_error","std")).reset_index()
    miss=raw_test.distance_km.isna().to_numpy()
    missing=pd.DataFrame([{"group":"distance missing","n":int(miss.sum()),"mae":float(err[miss].mean()) if miss.any() else np.nan},{"group":"distance observed","n":int((~miss).sum()),"mae":float(err[~miss].mean())}])
    try:
        fi=pd.DataFrame({"feature":prep.get_feature_names_out(),"importance":rf.feature_importances_}).sort_values("importance",ascending=False).head(15)
        co=pd.DataFrame({"feature":prep.get_feature_names_out(),"coefficient":lin.coef_})
    except Exception:
        fi=pd.DataFrame({"feature":[f"feature_{i}" for i in range(len(rf.feature_importances_))],"importance":rf.feature_importances_})
        co=pd.DataFrame({"feature":[f"feature_{i}" for i in range(len(lin.coef_))],"coefficient":lin.coef_})
    co=co.reindex(co.coefficient.abs().sort_values(ascending=False).index).head(3)
    dump(Pipeline([("preprocessor",prep),("model",chosen)]),MODELS/"eta_pipeline.joblib",compress=3)
    size=(MODELS/"eta_pipeline.joblib").stat().st_size; digest=hashlib.sha256((DATA/"train.csv").read_bytes()).hexdigest()
    # Record genuine candidate experiments, including every KNN k tested by 5-fold CV.
    # Validation rows are model-selection evidence; test metrics are recorded only
    # for the single selected final model to preserve the locked-test protocol.
    experiment_rows=[]
    for row in knn_rows:
        experiment_rows.append({
            "run_id":f"KNN_k{int(row['k'])}","model":"KNeighborsRegressor",
            "params_json":json.dumps({"n_neighbors":int(row["k"]),"weights":"distance"},sort_keys=True),
            "data_version":digest,"cv_rmse_mean":float(row["cv_rmse_mean"]),
            "cv_rmse_std":float(row["cv_rmse_std"]),"val_rmse":np.nan,
            "test_rmse":np.nan,"test_mae":np.nan,"test_r2":np.nan,
            "notes":"Five-fold CV on training partition; no test evaluation."
        })
    for name, estimator, score in runs:
        experiment_rows.append({
            "run_id":f"VAL_{name}","model":name,
            "params_json":json.dumps(estimator.get_params(deep=True),default=str,sort_keys=True),
            "data_version":digest,"cv_rmse_mean":np.nan,"cv_rmse_std":np.nan,
            "val_rmse":float(score["RMSE"]),"test_rmse":np.nan,
            "test_mae":np.nan,"test_r2":np.nan,
            "notes":"Fixed validation split used for model selection; test not inspected."
        })
    experiment_rows.append({
        "run_id":"FINAL_LOCKED_TEST","model":chosen_name,
        "params_json":json.dumps(chosen.get_params(deep=True),default=str,sort_keys=True),
        "data_version":digest,"cv_rmse_mean":np.nan,"cv_rmse_std":np.nan,
        "val_rmse":float(val.loc[val.model==chosen_name,"RMSE"].iloc[0]),
        "test_rmse":final["RMSE"],"test_mae":final["MAE"],"test_r2":final["R2"],
        "notes":"One locked test evaluation after validation-based selection."
    })
    pd.DataFrame(experiment_rows).to_csv(EXP/"experiment_log.csv",index=False)
    lines=["# Part B — Stage 1: ETA regression","",
    "Problem: predict delivery_time_min in minutes at order placement. Primary metric is RMSE; baseline predicts the training-partition mean.",
    f"Baseline test RMSE: {baseline['RMSE']:.4f} min. Selected model: {chosen_name}. Final test RMSE: {final['RMSE']:.4f} min. MAE: {final['MAE']:.4f} min. R²: {final['R2']:.4f}. Relative RMSE reduction: {100*(1-final['RMSE']/baseline['RMSE']):.2f}%. Thirty-percent target met: {final['RMSE']<=.70*baseline['RMSE']}.",
    "## Leakage register","",leakage_register(list(train.columns)).to_markdown(index=False),"",
    "order_ts is transformed to hour, weekday and peak-hour features. prep_time_min is treated as the restaurant's quoted preparation estimate; rider_load is treated as a live dispatch signal. refund_issued, cancelled, delivery_time_min and identifiers are excluded. Restaurant frequency is learned from training rows only.",
    "## Validation model comparison","",val.round(4).to_markdown(index=False),"",
    "## KNN cross-validation, k=3..31","",knn_table.round(4).to_markdown(index=False),"",
    "## Regularisation results","",pd.DataFrame(reg_rows).to_markdown(index=False),"",
    f"Random-forest OOB R²: {rf.oob_score_:.4f}. XGBoost best iteration: {getattr(xgb,'best_iteration','not run') if xgb is not None else 'not run'}.",
    "## Final test results","",test_table.round(4).to_markdown(index=False),"",
    "## Random-forest feature importance","",fi.head(15).round(5).to_markdown(index=False),"",
    "## Linear model: three largest coefficients by absolute value","",co.round(5).to_markdown(index=False),"",
    "## Error by distance band","",slices.round(4).to_markdown(index=False),"","## Distance-missing comparison","",missing.round(4).to_markdown(index=False),"",
    f"Saved models/eta_pipeline.joblib: {size} bytes (under 25 MB: {size<25*1024*1024}). SHA-256 data/train.csv: {digest}. Never load joblib files from untrusted sources.",
    "RMSE is the square-root mean squared error and penalises large misses; MAE is average absolute error. ETA is a decision-support estimate, not a delivery guarantee."]
    (REPORTS/"partb_eta_model.md").write_text("\n".join(lines),encoding="utf-8")
    print("ETA Stage 1 complete:",chosen_name,final,"baseline",baseline,"model bytes",size)
if __name__=="__main__": main()
