from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForQuestionAnswering,
    TrainingArguments,
    Trainer
)

from src.preprocessing import preprocess_function

MODEL_NAME = "distilbert-base-uncased"


def train():

    # load dataset
    dataset = load_dataset("squad")

    train_dataset = dataset["train"]
    val_dataset = dataset["validation"]

    # reduce dataset (faster training on CPU)
    train_dataset = train_dataset.select(range(500))
    val_dataset = val_dataset.select(range(100))
    
    # tokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    # preprocess dataset
    train_dataset = train_dataset.map(preprocess_function, batched=True)
    val_dataset = val_dataset.map(preprocess_function, batched=True)

    # model
    model = AutoModelForQuestionAnswering.from_pretrained(MODEL_NAME)

    # training arguments
    training_args = TrainingArguments(
    output_dir="outputs/models",
    eval_strategy="epoch",
    learning_rate=3e-5,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=4,
    num_train_epochs=1,
    weight_decay=0.01,
    report_to="none"
)

    # trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
    )

    trainer.train()

    trainer.save_model("outputs/models/bert_qa_model")


if __name__ == "__main__":
    train()