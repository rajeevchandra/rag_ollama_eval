from rag_bot import rag_bot
from langsmith import Client
from langchain_ollama import OllamaLLM
from typing_extensions import Annotated, TypedDict

# Define evaluation schema
class CorrectnessGrade(TypedDict):
    explanation: Annotated[str, ..., "Explain your reasoning for the score"]
    correct: Annotated[bool, ..., "True if the answer is correct, False otherwise."]

correctness_instructions = """You are a teacher grading a quiz.
You will be given a QUESTION, the GROUND TRUTH, and the STUDENT ANSWER.
Grade strictly on factual correctness and consistency."""

grader_llm = OllamaLLM(model="gemma3:1b", temperature=0).with_structured_output(
    CorrectnessGrade, method="json_schema", strict=True
)

def correctness(inputs: dict, outputs: dict, reference_outputs: dict) -> bool:
    content = f"QUESTION: {inputs['question']}\nGROUND TRUTH: {reference_outputs['answer']}\nSTUDENT ANSWER: {outputs['answer']}"
    grade = grader_llm.invoke([
        {"role": "system", "content": correctness_instructions},
        {"role": "user", "content": content},
    ])
    return grade["correct"]

# Run evaluation
client = Client()
results = client.evaluate(
    rag_bot,
    data="Lilian Weng Blogs Q&A",
    evaluators=[correctness],
    experiment_prefix="rag-ollama-eval",
)
print("Evaluation completed.")
