from qa import answer_question

print("BigBird QA System")
print("Type 'quit' to exit\n")

while True:
    question = input("Question: ").strip()
    if question.lower() == "quit":
        break
    if question:
        answer_question(question)
