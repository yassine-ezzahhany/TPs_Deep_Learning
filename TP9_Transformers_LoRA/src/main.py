import os
import torch
import numpy as np
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments, DataCollatorWithPadding
from peft import LoraConfig, get_peft_model, TaskType

# Create outputs folder
os.makedirs("results", exist_ok=True)

# Device Configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}\n")

# 1. Dataset Generation (Synthetic Emotion Dataset for fast execution)
print("Creating dataset...")
train_data = {
    "text": [
        "I am so happy and excited today!",
        "I feel very sad and depressed about the news.",
        "That horror movie was absolutely terrifying.",
        "I am so angry at the customer service!",
        "What a wonderful surprise, thank you!",
        "I feel anxious and scared of the dark.",
        "My heart is full of joy and love.",
        "This is so frustrating, I hate waiting.",
        "I am crying because of this sad story.",
        "We celebrated the victory with great joy!"
    ] * 20, # 200 samples
    "label": [0, 1, 2, 3, 4, 2, 0, 3, 1, 0] * 20
}

val_data = {
    "text": [
        "I am joyful and laughing.",
        "I feel lonely and sad.",
        "I was so scared when the alarms went off.",
        "He was furious and yelled at me.",
        "Wow, what an unexpected surprise!"
    ] * 10, # 50 samples
    "label": [0, 1, 2, 3, 4] * 10
}

# Emotion labels map: 0: Joy, 1: Sadness, 2: Fear, 3: Anger, 4: Surprise
num_labels = 5

train_dataset = Dataset.from_dict(train_data)
val_dataset = Dataset.from_dict(val_data)

# 2. Tokenization
# We use bert-tiny for extremely fast training and low resource footprint (ideal for demonstration/CPU)
MODEL_NAME = "prajjwal1/bert-tiny"
print(f"Loading tokenizer for: {MODEL_NAME}...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def tokenize_function(examples):
    return tokenizer(examples["text"], truncation=True, padding=True, max_length=64)

tokenized_train = train_dataset.map(tokenize_function, batched=True)
tokenized_val = val_dataset.map(tokenize_function, batched=True)

# 3. Model Definition
print(f"\nLoading base model: {MODEL_NAME}...")
base_model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=num_labels)

# 4. LoRA Configuration (PEFT)
print("\nConfiguring LoRA (Low-Rank Adaptation)...")
peft_config = LoraConfig(
    task_type=TaskType.SEQ_CLS,
    inference_mode=False,
    r=8,                     # Rank of updates (small rank is memory-efficient)
    lora_alpha=16,           # Scale factor
    lora_dropout=0.1,        # Dropout on adapter layers
    target_modules=["query", "value"] # Apply to self-attention projections (matching tiny-bert linear modules)
)

# Wrap base model with LoRA adapters
peft_model = get_peft_model(base_model, peft_config)
peft_model.to(device)

print("\nParameter summary:")
peft_model.print_trainable_parameters()

# 5. Training Arguments
training_args = TrainingArguments(
    output_dir="./results/checkpoints",
    eval_strategy="epoch",
    learning_rate=2e-3,       # LoRA can use higher learning rates
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=3,
    weight_decay=0.01,
    logging_steps=10,
    save_strategy="epoch",
    load_best_model_at_end=True,
    report_to="none"          # Suppress external logging (wandb etc)
)

data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

# Custom metric calculation
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    acc = np.mean(predictions == labels)
    return {"accuracy": acc}

# 6. Train using Trainer
trainer = Trainer(
    model=peft_model,
    args=training_args,
    train_dataset=tokenized_train,
    eval_dataset=tokenized_val,
    data_collator=data_collator,
    compute_metrics=compute_metrics
)

print("\nStarting LoRA Fine-Tuning...")
trainer.train()

# 7. Evaluation
print("\nEvaluating on validation set...")
eval_results = trainer.evaluate()
print(f"Validation Loss: {eval_results['eval_loss']:.4f} | Validation Accuracy: {eval_results['eval_accuracy']:.4f}")

# Save the adapter model weights
peft_model.save_pretrained("results/lora_adapter")
tokenizer.save_pretrained("results/lora_adapter")

with open("results/evaluation_metrics.txt", "w") as f:
    f.write(f"Validation Loss: {eval_results['eval_loss']:.4f}\nValidation Accuracy: {eval_results['eval_accuracy']:.4f}\n")

# 8. Single Prediction
print("\nTesting prediction using adapter...")
inputs = tokenizer("I am so thrilled and happy with this amazing project!", return_tensors="pt", padding=True, truncation=True)
inputs = {k: v.to(device) for k, v in inputs.items()}

peft_model.eval()
with torch.no_grad():
    logits = peft_model(**inputs).logits
    pred = torch.argmax(logits, dim=-1).item()

emotion_labels = ["Joy", "Sadness", "Fear", "Anger", "Surprise"]
print(f"Input text: 'I am so thrilled and happy with this amazing project!'")
print(f"Predicted emotion: {emotion_labels[pred]}")

print("\n✅ TP9 Transformers LoRA completed. Adapter saved under 'results/lora_adapter' folder.")
