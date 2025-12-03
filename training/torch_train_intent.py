import argparse, json, os, numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from sklearn.metrics import f1_score, accuracy_score
import torch
from training._common.labels import LABEL2ID, ID2LABEL

def load_jsonl(path):
    rows = []
    with open(path,"r",encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows

class JsonlDataset(torch.utils.data.Dataset):
    def __init__(self, rows, tokenizer, max_len=256):
        self.rows = rows; self.tok = tokenizer; self.max_len = max_len
    def __len__(self): return len(self.rows)
    def __getitem__(self, idx):
        r = self.rows[idx]
        enc = self.tok(r["text"], truncation=True, padding="max_length", max_length=self.max_len)
        enc = {k: torch.tensor(v) for k,v in enc.items()}
        enc["labels"] = torch.tensor(LABEL2ID[r["label"]], dtype=torch.long)
        return enc

def compute_metrics(p):
    preds = np.argmax(p.predictions, axis=1)
    labels = p.label_ids
    acc = accuracy_score(labels, preds)
    macro_f1 = f1_score(labels, preds, average="macro")
    return {"accuracy": acc, "macro_f1": macro_f1}

def main(args):
    os.makedirs(args.out, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.base_model)
    train = JsonlDataset(load_jsonl(args.train), tok, args.max_len)
    val   = JsonlDataset(load_jsonl(args.val), tok, args.max_len)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.base_model, num_labels=len(LABEL2ID), id2label=ID2LABEL, label2id=LABEL2ID
    )
    targs = TrainingArguments(
        output_dir=os.path.join(args.out,"runs"),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        logging_steps=50,
        report_to=[],
    )
    trainer = Trainer(model=model, args=targs, train_dataset=train, eval_dataset=val, tokenizer=tok, compute_metrics=compute_metrics)
    trainer.train()
    print(trainer.evaluate())
    trainer.save_model(args.out); tok.save_pretrained(args.out)
    with open(os.path.join(args.out,"label_mapping.json"),"w") as f:
        json.dump({"label2id":LABEL2ID,"id2label":ID2LABEL}, f)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True); ap.add_argument("--val", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--base_model", default="distilbert-base-uncased")
    ap.add_argument("--max_len", type=int, default=256); ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=3); ap.add_argument("--lr", type=float, default=5e-5)
    main(ap.parse_args())
