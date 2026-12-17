"""Part B Stage 3: PyTorch neural-network challenger for cancellation risk."""
from __future__ import annotations
import json, sys, random
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from sklearn.model_selection import train_test_split
from sklearn.metrics import average_precision_score, roc_auc_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from joblib import dump
DATA=ROOT/"data"; MODELS=ROOT/"models"; REPORTS=ROOT/"reports"
for p in (MODELS,REPORTS): p.mkdir(exist_ok=True)
SEED=42
def seed_everything(seed=SEED):
    random.seed(seed); np.random.seed(seed)
    import torch
    torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
def main():
    import torch
    from torch import nn
    from torch.utils.data import TensorDataset, DataLoader
    seed_everything()
    train=pd.read_csv(DATA/"train.csv"); test=pd.read_csv(DATA/"test.csv")
    y=train.cancelled.astype("float32").to_numpy(); yt=test.cancelled.astype(int).to_numpy()
    freq=train.restaurant_id.value_counts(normalize=True).to_dict()
    def transform(df):
        x=df.copy(); ts=pd.to_datetime(x.order_ts,errors="coerce")
        x["hour_sin"]=np.sin(2*np.pi*ts.dt.hour.fillna(0)/24)
        x["hour_cos"]=np.cos(2*np.pi*ts.dt.hour.fillna(0)/24)
        x["weekday"]=ts.dt.dayofweek.fillna(0)
        x["is_peak"]=ts.dt.hour.fillna(0).between(19,21).astype(int)
        x["restaurant_frequency"]=x.restaurant_id.map(freq).fillna(0)
        return x.drop(columns=[c for c in ["order_id","customer_id","delivery_time_min","cancelled","refund_issued","order_ts"] if c in x])
    X=transform(train); Xt=transform(test)
    numeric=X.select_dtypes(include=["number","bool"]).columns.tolist()
    categorical=[c for c in X.columns if c not in numeric]
    pre=ColumnTransformer([
      ("num",Pipeline([("imp",SimpleImputer(strategy="median")),("scale",StandardScaler())]),numeric),
      ("cat",Pipeline([("imp",SimpleImputer(strategy="most_frequent")),("oh",OneHotEncoder(handle_unknown="ignore",sparse_output=False))]),categorical)])
    # Keep the validation split separate; all transforms fit on training partition only.
    itr,iva=train_test_split(np.arange(len(y)),test_size=.20,random_state=SEED,stratify=y)
    pre.fit(X.iloc[itr]); A=np.asarray(pre.transform(X.iloc[itr]),dtype=np.float32); V=np.asarray(pre.transform(X.iloc[iva]),dtype=np.float32)
    T=np.asarray(pre.transform(Xt),dtype=np.float32)
    ytr=y[itr]; yva=y[iva]
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    class Net(nn.Module):
        def __init__(self,n):
            super().__init__()
            self.layers=nn.Sequential(nn.Linear(n,128),nn.ReLU(),nn.BatchNorm1d(128),nn.Dropout(.25),
                nn.Linear(128,64),nn.ReLU(),nn.BatchNorm1d(64),nn.Dropout(.20),nn.Linear(64,1))
        def forward(self,x): return self.layers(x).squeeze(1)
    model=Net(A.shape[1]).to(device)
    pos=max(1,int((ytr==1).sum())); neg=max(1,int((ytr==0).sum()))
    loss_fn=nn.BCEWithLogitsLoss(pos_weight=torch.tensor([neg/pos],device=device))
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
    ds=TensorDataset(torch.tensor(A),torch.tensor(ytr))
    loader=DataLoader(ds,batch_size=256,shuffle=True,drop_last=False)
    vx=torch.tensor(V,device=device); vy=torch.tensor(yva,device=device)
    best_ap=-1; best_state=None; wait=0; history=[]
    for epoch in range(1,101):
        model.train(); losses=[]
        for xb,yb in loader:
            xb,yb=xb.to(device),yb.to(device)
            opt.zero_grad(); logits=model(xb); loss=loss_fn(logits,yb); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.0); opt.step(); losses.append(float(loss.detach().cpu()))
        model.eval()
        with torch.no_grad(): pv=torch.sigmoid(model(vx)).cpu().numpy()
        ap=float(average_precision_score(yva,pv))
        history.append({"epoch":epoch,"train_loss":float(np.mean(losses)),"validation_pr_auc":ap})
        if ap>best_ap+1e-5:
            best_ap=ap; best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}; wait=0
        else: wait+=1
        if wait>=12: break
    model.load_state_dict(best_state); model.eval()
    # Lock threshold using validation probabilities, then apply once to held-out test.
    with torch.no_grad(): pv=torch.sigmoid(model(vx)).cpu().numpy(); pt=torch.sigmoid(model(torch.tensor(T,device=device))).cpu().numpy()
    cost_fn,cost_fp=120,15
    def cost(yv,p,t):
        pr=p>=t
        return float(1000*(np.sum((yv==1)&(~pr))*cost_fn+np.sum((yv==0)&pr)*cost_fp)/len(yv))
    tsweep=np.round(np.arange(.05,.951,.01),2)
    vals=[cost(yva,pv,t) for t in tsweep]; threshold=float(tsweep[int(np.argmin(vals))])
    pred=pt>=threshold
    precision=float(precision_score(yt,pred,zero_division=0)); recall=float(recall_score(yt,pred,zero_division=0))
    f1=float(f1_score(yt,pred,zero_division=0)); cm=confusion_matrix(yt,pred,labels=[0,1]); tn,fp,fn,tp=cm.ravel()
    test_metrics={"PR_AUC":float(average_precision_score(yt,pt)),"ROC_AUC":float(roc_auc_score(yt,pt)),
      "precision":precision,"recall":recall,"F1":f1,"cost_INR_per_1000":cost(yt,pt,threshold)}
    # Save state dict and preprocessing object separately; trusted repository artefacts only.
    torch.save({"state_dict":model.state_dict(),"input_dim":A.shape[1],"hidden":[128,64],"seed":SEED},MODELS/"cancel_mlp.pt")
    dump(pre,MODELS/"cancel_mlp_preprocessor.joblib",compress=3)
    pd.DataFrame(history).to_csv(REPORTS/"partb_neural_training_history.csv",index=False)
    report=["# Part B — Stage 3: neural-network challenger","",
      "A compact PyTorch multilayer perceptron (128 and 64 hidden units, ReLU, batch normalisation, dropout) is trained on the same Part A training split. The 20% stratified validation subset is used for early stopping and cost-threshold selection; the Part A test split is used only for final evaluation.",
      f"Runtime device: {device}. Best validation PR-AUC: {best_ap:.5f}. Epochs run: {len(history)}. Positive-class weight: {neg/pos:.4f}.",
      f"Validation-selected threshold: {threshold:.2f}; costs are FN=INR {cost_fn}, FP=INR {cost_fp}.",
      "## Test metrics","",json.dumps(test_metrics,indent=2),"",
      f"Confusion matrix TN={tn}, FP={fp}, FN={fn}, TP={tp}.",
      "## Comparison protocol","",
      "Compare these metrics with the Part B Stage 2 classical classifier. Both use the same Part A test orders and the same business cost assumptions. The threshold is selected on validation data only; no test-based threshold tuning.",
      "## Limitations","",
      "The synthetic dataset is modest in size. Neural networks are not automatically superior to tree ensembles on tabular data. Model selection should be based on held-out PR-AUC and expected business cost, not architecture complexity.",
      "Saved artefacts: models/cancel_mlp.pt and models/cancel_mlp_preprocessor.joblib. Do not load model files from untrusted sources."]
    (REPORTS/"partb_neural_challenger.md").write_text("\\n".join(report),encoding="utf-8")
    print("Neural challenger complete:",test_metrics,"threshold",threshold)
if __name__=="__main__": main()
