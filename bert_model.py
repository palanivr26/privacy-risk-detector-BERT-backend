import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification, Trainer, TrainingArguments
from sklearn.metrics import classification_report, accuracy_score
from torch.utils.data import Dataset

class TextDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        return len(self.labels)

def preprocess_data(df):
    df.columns = ['id', 'source', 'text', 'label']
    df = df[['text', 'label']]
    df = df.dropna(subset=['text', 'label'])
    df = df[df['label'].str.strip() != '']
    df = df[df['text'].str.strip() != '']
    df = df.reset_index(drop=True)
    return df

def expand_multilabel_rows(df):
    df['label'] = df['label'].str.replace('[', '').str.replace(']', '').str.replace("'", "")
    df['label'] = df['label'].str.split(',')
    df = df.explode('label')
    df['label'] = df['label'].str.strip()
    df = df[df['label'] != ""]
    df = df.reset_index(drop=True)
    return df

if __name__ == "__main__":
    print("Using dataset: gdpr_dataset_1.2.csv")
    print("Using model: distilbert-base-uncased")

    df_raw = pd.read_csv("gdpr_dataset_1.2.csv", low_memory=False)
    df = preprocess_data(df_raw)
    df = expand_multilabel_rows(df)

    print(f"After expansion: {len(df)} samples")
    label_encoder = LabelEncoder()
    df['label_encoded'] = label_encoder.fit_transform(df['label'])
    num_labels = len(label_encoder.classes_)
    print(f"Filtered dataset: {len(df)} samples, {num_labels} unique labels")

    train_texts, test_texts, train_labels, test_labels = train_test_split(
        df['text'].tolist(),
        df['label_encoded'].tolist(),
        test_size=0.2,
        random_state=42,
        stratify=df['label_encoded']
    )

    tokenizer = DistilBertTokenizerFast.from_pretrained('distilbert-base-uncased')
    train_encodings = tokenizer(train_texts, truncation=True, padding=True, max_length=256)
    test_encodings = tokenizer(test_texts, truncation=True, padding=True, max_length=256)

    train_dataset = TextDataset(train_encodings, train_labels)
    test_dataset = TextDataset(test_encodings, test_labels)

    model = DistilBertForSequenceClassification.from_pretrained(
        'distilbert-base-uncased',
        num_labels=num_labels
    )

    training_args = TrainingArguments(
        output_dir='./results',
        num_train_epochs=5,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        warmup_steps=500,
        weight_decay=0.01,
        save_total_limit=2,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        logging_dir='./logs',
        logging_steps=200
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        tokenizer=tokenizer,
        compute_metrics=lambda p: {
            "accuracy": (p.predictions.argmax(-1) == p.label_ids).mean()
        }
    )

    print("Training model...")
    trainer.train()

    print("Evaluating model...")
    preds_output = trainer.predict(test_dataset)
    y_pred = preds_output.predictions.argmax(axis=1)
    y_true = preds_output.label_ids

    acc = accuracy_score(y_true, y_pred)
    print(f"Final Accuracy: {acc * 100:.2f}%")

    unique_labels = sorted(set(y_true) | set(y_pred))
    print("\nClassification Report:")
    print(classification_report(
        y_true,
        y_pred,
        labels=unique_labels,
        target_names=[label_encoder.inverse_transform([i])[0] for i in unique_labels],
        zero_division=0
    ))

    model.save_pretrained("bert_saved")
    tokenizer.save_pretrained("bert_saved")
    label_map = {i: label for i, label in enumerate(label_encoder.classes_)}
    import json
    with open("bert_labelmap.json", "w") as f:
        json.dump(label_map, f)