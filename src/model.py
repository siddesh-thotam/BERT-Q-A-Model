from transformers import AutoModelForQuestionAnswering

def load_model():
    model = AutoModelForQuestionAnswering.from_pretrained(
        "distilbert-base-uncased"
    )
    return model