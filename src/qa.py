from transformers import BigBirdForQuestionAnswering, BigBirdTokenizer
from retriever import retrieve
import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tokenizer = BigBirdTokenizer.from_pretrained(
    "vasudevgupta/bigbird-roberta-natural-questions"
)
model = BigBirdForQuestionAnswering.from_pretrained(
    "vasudevgupta/bigbird-roberta-natural-questions"
).to(device)
model.eval()


def answer_question(question, top_k=1):
    results = retrieve(question, top_k=top_k)
    doc_id, title, context, similarity = results[0]

    inputs = tokenizer(
        question,
        context,
        return_tensors="pt",
        max_length=4096,
        truncation=True,
        padding="max_length",
    ).to(device)

    with torch.no_grad():
        outputs = model(**inputs)

    start = torch.argmax(outputs.start_logits)
    end = torch.argmax(outputs.end_logits) + 1
    # Add padding around the answer span for more context
    padding = 20
    start_padded = max(0, start - padding)
    end_padded = min(inputs["input_ids"].shape[1], end + padding)
    answer = tokenizer.decode(inputs["input_ids"][0][start_padded:end_padded])
    print(f"\nQuestion: {question}")
    print(f"Answer: {answer}")
    print(f"From doc {doc_id} (similarity: {similarity:.4f})")


if __name__ == "__main__":
    answer_question("Who is the main character in the story?")
