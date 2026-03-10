from datasets import load_dataset

def load_squad():

    dataset = load_dataset("squad")

    train_data = dataset["train"]
    val_data = dataset["validation"]

    return train_data, val_data