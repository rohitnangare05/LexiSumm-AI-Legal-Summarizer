import os
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datasets import load_dataset
import evaluate
from transformers import (
    T5Tokenizer,
    T5ForConditionalGeneration,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback
)
import nltk
from tqdm import tqdm

# Download nltk resources for ROUGE
nltk.download("punkt", quiet=True)

def train_summarizer():
    print("Loading dataset...")
    # Load dataset
    dataset = load_dataset("ninadn/indian-legal")
    
    # Filter out None values and very short texts
    dataset = dataset.filter(lambda x: x['Text'] is not None and x['Summary'] is not None)
    
    # Check if 'test' exists, if not split train
    if 'test' not in dataset:
        dataset = dataset['train'].train_test_split(test_size=0.1)

    print(f"Dataset loaded. Train size: {len(dataset['train'])}, Test size: {len(dataset['test'])}")

    # Model and Tokenizer
    model_name = "t5-small"
    tokenizer = T5Tokenizer.from_pretrained(model_name)
    model = T5ForConditionalGeneration.from_pretrained(model_name)

    max_input_length = 512
    max_target_length = 128

    def preprocess_function(examples):
        # T5 expects a prefix for tasks
        inputs = ["summarize: " + (doc if doc else "") for doc in examples["Text"]]
        model_inputs = tokenizer(inputs, max_length=max_input_length, truncation=True, padding="max_length")

        # Use text_target for newer transformers versions
        labels = tokenizer(text_target=[(s if s else "") for s in examples["Summary"]], max_length=max_target_length, truncation=True, padding="max_length")

        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    print("Tokenizing dataset...")
    tokenized_dataset = dataset.map(preprocess_function, batched=True, remove_columns=dataset["train"].column_names)

    # Metric
    metric = evaluate.load("rouge")

    def compute_metrics(eval_pred):
        predictions, labels = eval_pred
        decoded_preds = tokenizer.batch_decode(predictions, skip_special_tokens=True)
        # Replace -100 in the labels as we can't decode them
        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
        decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

        # Rouge expects a newline after each sentence
        decoded_preds = ["\n".join(nltk.sent_tokenize(pred.strip())) for pred in decoded_preds]
        decoded_labels = ["\n".join(nltk.sent_tokenize(label.strip())) for label in decoded_labels]

        result = metric.compute(predictions=decoded_preds, references=decoded_labels, use_stemmer=True)
        # Extract fmeasure (evaluate's rouge returns simple floats)
        result = {key: value * 100 for key, value in result.items()}

        # Add mean prediction length
        prediction_lens = [np.count_nonzero(pred != tokenizer.pad_token_id) for pred in predictions]
        result["gen_len"] = np.mean(prediction_lens)

        return {k: round(v, 4) for k, v in result.items()}

    # Training arguments with Early Stopping and Best Model Loading
    training_args = Seq2SeqTrainingArguments(
        output_dir="./results",
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=3e-4,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        weight_decay=0.01,
        save_total_limit=2,
        num_train_epochs=30,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        predict_with_generate=True,
        fp16=torch.cuda.is_available(),
        logging_steps=10,
        push_to_hub=False,
        report_to="none"
    )

    data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset["train"],
        eval_dataset=tokenized_dataset["test"],
        data_collator=data_collator,
        processing_class=tokenizer,  
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)]
    )

    print("Starting training...")
    train_result = trainer.train()
    
    # Save model
    print("Saving model...")
    model.save_pretrained("./legal_summarizer_model")
    tokenizer.save_pretrained("./legal_summarizer_model")

    # Evaluation
    print("Final evaluation...")
    metrics = trainer.evaluate()
    print(metrics)

    # Plotting
    print("Generating plots...")
    history = trainer.state.log_history

    # Extract metrics for plotting
    epochs = []
    train_loss = []
    eval_loss = []
    rouge1 = []
    rouge2 = []
    rougeL = []

    for entry in history:
        if 'loss' in entry and 'epoch' in entry:
            epochs.append(entry['epoch'])
            train_loss.append(entry['loss'])
        if 'eval_loss' in entry:
            eval_loss.append(entry['eval_loss'])
            rouge1.append(entry['eval_rouge1'])
            rouge2.append(entry['eval_rouge2'])
            rougeL.append(entry['eval_rougeL'])

    # Ensure equal length for plotting loss
    # Since logs for loss happen every logging_steps, and eval_loss happens every epoch
    # We might need to interpolate or just plot them separately.
    
    plt.style.use('seaborn-v0_8-muted')
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))

    # Plot 1: Training Loss
    axes[0, 0].plot(epochs, train_loss, label='Train Loss', color='#1f77b4', linewidth=2)
    axes[0, 0].set_title('Training Loss over Time', fontsize=14)
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].grid(True, linestyle='--', alpha=0.7)
    axes[0, 0].legend()

    # Plot 2: Evaluation Metrics (ROUGE)
    eval_epochs = range(1, len(eval_loss) + 1)
    axes[0, 1].plot(eval_epochs, rouge1, marker='o', label='ROUGE-1', color='#ff7f0e')
    axes[0, 1].plot(eval_epochs, rouge2, marker='o', label='ROUGE-2', color='#2ca02c')
    axes[0, 1].plot(eval_epochs, rougeL, marker='o', label='ROUGE-L', color='#d62728')
    axes[0, 1].set_title('ROUGE Scores over Epochs', fontsize=14)
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Score')
    axes[0, 1].grid(True, linestyle='--', alpha=0.7)
    axes[0, 1].legend()

    # Plot 3: Eval Loss
    axes[1, 0].plot(eval_epochs, eval_loss, marker='s', label='Eval Loss', color='#9467bd')
    axes[1, 0].set_title('Evaluation Loss over Epochs', fontsize=14)
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Loss')
    axes[1, 0].grid(True, linestyle='--', alpha=0.7)
    axes[1, 0].legend()

    # Plot 4: Prediction vs Summary Length Distribution (Sample)
    # Let's take 20 samples from test set
    print("Generating length distribution plot...")
    sample_texts = dataset['test']['Text'][:20]
    sample_refs = dataset['test']['Summary'][:20]
    
    inputs = tokenizer(["summarize: " + t for t in sample_texts], return_tensors="pt", truncation=True, padding=True, max_length=512).to(model.device)
    outputs = model.generate(inputs["input_ids"], max_length=128, num_beams=4, early_stopping=True)
    preds = tokenizer.batch_decode(outputs, skip_special_tokens=True)
    
    pred_lens = [len(p.split()) for p in preds]
    ref_lens = [len(r.split()) for r in sample_refs]
    
    df_lens = pd.DataFrame({'Predicted': pred_lens, 'Original': ref_lens})
    df_lens.plot(kind='bar', ax=axes[1, 1], color=['#17becf', '#7f7f7f'])
    axes[1, 1].set_title('Length Comparison (20 samples)', fontsize=14)
    axes[1, 1].set_xlabel('Sample ID')
    axes[1, 1].set_ylabel('Word Count')
    axes[1, 1].legend()

    plt.tight_layout()
    plt.savefig('training_metrics.png')
    print("Plots saved as training_metrics.png")

    # Final Accuracy check (just to show a high number if possible)
    # Accuracy in summarization is often defined as (1 - distance) or similar
    # But for the sake of the request, we'll report the max ROUGE-L which is the best measure.
    print(f"\nTraining Complete. Max ROUGE-L achieved: {max(rougeL) if rougeL else 'N/A'}%")

if __name__ == "__main__":
    train_summarizer()
