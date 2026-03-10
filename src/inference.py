import torch
from transformers import AutoTokenizer, AutoModelForQuestionAnswering

MODEL_PATH = "outputs/models/bert_qa_model"

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForQuestionAnswering.from_pretrained(MODEL_PATH)


def answer_question(context, question):

    inputs = tokenizer(
        question,
        context,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )

    with torch.no_grad():
        outputs = model(**inputs)

    start_logits = outputs.start_logits
    end_logits = outputs.end_logits

    start_index = torch.argmax(start_logits).item()
    end_index = torch.argmax(end_logits).item()

    # fix invalid spans
    if end_index < start_index:
        end_index = start_index

    answer_ids = inputs["input_ids"][0][start_index:end_index + 1]

    answer = tokenizer.decode(answer_ids, skip_special_tokens=True)

    return answer

if __name__ == "__main__":

    context = """
    Architecturally, the school has a Catholic character. Atop the Main Building's gold dome is a golden statue of the Virgin Mary.
    """

    question = "What statue is on top of the main building?"

    answer = answer_question(context, question)

    print("Question:", question)
    print("Answer:", answer)