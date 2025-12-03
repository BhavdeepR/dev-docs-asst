import argparse, json, os, numpy as np
from sklearn.metrics import accuracy_score, f1_score
import torch, tensorflow as tf
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TFAutoModelForSequenceClassification

INTENT_LABELS = ["how_to","api_usage","install_setup","bug_error","performance"]

def load_jsonl(p):
    rows=[]
    with open(p,"r",encoding="utf-8") as f:
        for line in f: rows.append(json.loads(line))
    return rows

def eval_torch(model_dir, rows, max_len=256):
    tok = AutoTokenizer.from_pretrained(model_dir); model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.eval(); preds=[]; gold=[]
    for r in rows:
        enc = tok(r["text"], return_tensors="pt", truncation=True, padding="max_length", max_length=max_len)
        with torch.no_grad(): logits = model(**enc).logits
        preds.append(int(torch.argmax(logits, dim=-1))); gold.append(INTENT_LABELS.index(r["label"]))
    return preds, gold

def eval_tf(model_dir, rows, max_len=256):
    tok = AutoTokenizer.from_pretrained(model_dir); model = TFAutoModelForSequenceClassification.from_pretrained(model_dir)
    preds=[]; gold=[]
    for r in rows:
        enc = tok(r["text"], return_tensors="tf", truncation=True, padding="max_length", max_length=max_len)
        logits = model(enc).logits; preds.append(int(tf.argmax(logits, axis=-1))); gold.append(INTENT_LABELS.index(r["label"]))
    return preds, gold

if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", required=True); ap.add_argument("--torch", default=""); ap.add_argument("--tf", default=""); ap.add_argument("--max_len", type=int, default=256)
    args = ap.parse_args()
    rows = load_jsonl(args.val)
    if args.torch and os.path.isdir(args.torch):
        tp,g = eval_torch(args.torch, rows, args.max_len); print("[Torch]  acc=%.4f  macroF1=%.4f"%(accuracy_score(g,tp), f1_score(g,tp,average="macro")))
    if args.tf and os.path.isdir(args.tf):
        tp,g = eval_tf(args.tf, rows, args.max_len); print("[TF]     acc=%.4f  macroF1=%.4f"%(accuracy_score(g,tp), f1_score(g,tp,average="macro")))
