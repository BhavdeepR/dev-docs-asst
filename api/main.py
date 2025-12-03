from fastapi import FastAPI
from pydantic import BaseModel
import os, json

app = FastAPI(title="Intent Classifier API")

TORCH_DIR = os.getenv("TORCH_MODEL_DIR", "models/torch_intent")
TF_DIR    = os.getenv("TF_MODEL_DIR", "models/tf_intent")

INTENT_LABELS = ["how_to","api_usage","install_setup","bug_error","performance"]

# Try Torch
torch_loaded=False
try:
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    if os.path.isdir(TORCH_DIR):
        torch_tok = AutoTokenizer.from_pretrained(TORCH_DIR)
        torch_model = AutoModelForSequenceClassification.from_pretrained(TORCH_DIR)
        torch_model.eval(); torch_loaded=True
except Exception as e:
    print("Torch unavailable:", e)

# Try TF
tf_loaded=False
try:
    import tensorflow as tf
    from transformers import TFAutoModelForSequenceClassification, AutoTokenizer as TFAutoTokenizer
    if os.path.isdir(TF_DIR):
        tf_tok = TFAutoTokenizer.from_pretrained(TF_DIR)
        tf_model = TFAutoModelForSequenceClassification.from_pretrained(TF_DIR)
        tf_loaded=True
except Exception as e:
    print("TF unavailable:", e)

class Inp(BaseModel):
    text: str
    framework: str | None = "auto"

def run_torch(text:str):
    enc = torch_tok(text, return_tensors="pt", truncation=True)
    with torch.no_grad():
        logits = torch_model(**enc).logits
        probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]
    idx=int(probs.argmax())
    return INTENT_LABELS[idx], {INTENT_LABELS[i]: float(p) for i,p in enumerate(probs)}

def run_tf(text:str):
    enc = tf_tok(text, return_tensors="tf", truncation=True)
    logits = tf_model(enc).logits
    probs = tf.nn.softmax(logits, axis=-1).numpy()[0]
    idx=int(probs.argmax())
    return INTENT_LABELS[idx], {INTENT_LABELS[i]: float(p) for i,p in enumerate(probs)}

@app.post("/classify")
def classify(inp: Inp):
    fw = (inp.framework or "auto").lower()
    if fw=="torch":
        if not torch_loaded: return {"error":"Torch model not loaded. Train and save to models/torch_intent."}
        intent, probs = run_torch(inp.text); return {"intent":intent, "probs":probs, "framework":"torch"}
    if fw=="tf":
        if not tf_loaded: return {"error":"TF model not loaded. Train and save to models/tf_intent."}
        intent, probs = run_tf(inp.text); return {"intent":intent, "probs":probs, "framework":"tf"}
    # auto
    if torch_loaded:
        intent, probs = run_torch(inp.text); return {"intent":intent, "probs":probs, "framework":"torch"}
    if tf_loaded:
        intent, probs = run_tf(inp.text); return {"intent":intent, "probs":probs, "framework":"tf"}
    return {"error":"No model available. Train Torch or TF model first."}
