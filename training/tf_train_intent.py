import argparse, json, os, tensorflow as tf
from transformers import AutoTokenizer, TFAutoModelForSequenceClassification
from training._common.labels import LABEL2ID, ID2LABEL

def load_jsonl(path):
    rows = []
    with open(path,"r",encoding="utf-8") as f:
        for line in f: rows.append(json.loads(line))
    return rows

def make_tfds(rows, tok, max_len=256, batch_size=16, shuffle=True):
    texts = [r["text"] for r in rows]
    labels = [LABEL2ID[r["label"]] for r in rows]
    enc = tok(texts, truncation=True, padding="max_length", max_length=max_len, return_tensors="tf")
    ds = tf.data.Dataset.from_tensor_slices((dict(enc), tf.constant(labels, dtype=tf.int32)))
    if shuffle: ds = ds.shuffle(len(rows), reshuffle_each_iteration=True)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)

def main(args):
    os.makedirs(args.out, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.base_model)
    model = TFAutoModelForSequenceClassification.from_pretrained(
        args.base_model, num_labels=len(LABEL2ID), id2label=ID2LABEL, label2id=LABEL2ID
    )
    train = make_tfds(load_jsonl(args.train), tok, args.max_len, args.batch_size, True)
    val   = make_tfds(load_jsonl(args.val), tok, args.max_len, args.batch_size, False)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=args.lr),
                  loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                  metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="acc")])
    ckpt = tf.keras.callbacks.ModelCheckpoint(os.path.join(args.out,"ckpt"), save_weights_only=True, save_best_only=True, monitor="val_acc", mode="max")
    model.fit(train, validation_data=val, epochs=args.epochs, callbacks=[ckpt])
    model.save_pretrained(args.out); tok.save_pretrained(args.out)
    with open(os.path.join(args.out,"label_mapping.json"),"w") as f:
        json.dump({"label2id":LABEL2ID,"id2label":ID2LABEL}, f)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True); ap.add_argument("--val", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--base_model", default="distilbert-base-uncased")
    ap.add_argument("--max_len", type=int, default=256); ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=3); ap.add_argument("--lr", type=float, default=5e-5)
    main(ap.parse_args())
