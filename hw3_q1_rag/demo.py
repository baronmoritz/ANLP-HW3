import math
import sys

import ollama

EMBEDDING_MODEL = "hf.co/CompendiumLabs/bge-base-en-v1.5-gguf"
LANGUAGE_MODEL = "hf.co/bartowski/Llama-3.2-1B-Instruct-GGUF"

VECTOR_DB = []


def load_dataset(path):
    with open(path, "r", encoding="utf-8") as file:
        return [line.strip() for line in file if line.strip()]


def add_chunk_to_database(chunk):
    embedding = ollama.embed(model=EMBEDDING_MODEL, input=chunk)["embeddings"][0]
    VECTOR_DB.append((chunk, embedding))


def build_database(dataset):
    VECTOR_DB.clear()
    total = len(dataset)
    for i, chunk in enumerate(dataset, start=1):
        add_chunk_to_database(chunk)
        print(f"\rEmbedding chunk {i}/{total}", end="", flush=True)
    print()


def cosine_similarity(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def retrieve(query, top_n=3):
    query_embedding = ollama.embed(model=EMBEDDING_MODEL, input=query)["embeddings"][0]
    similarities = []
    for chunk, embedding in VECTOR_DB:
        score = cosine_similarity(query_embedding, embedding)
        similarities.append((chunk, score))
    similarities.sort(key=lambda item: item[1], reverse=True)
    return similarities[:top_n]


def build_prompt(retrieved_knowledge):
    context = "\n".join(f"- {chunk}" for chunk, _score in retrieved_knowledge)
    return f"""You are a grounded question-answering assistant.
Use only the context below to answer the user's question.
If the context does not contain enough evidence, say that the answer is not in the knowledge base.
When records conflict, prefer a clearly dated newer record and explain the update briefly.

Context:
{context}
"""


def answer(input_query, instruction_prompt):
    stream = ollama.chat(
        model=LANGUAGE_MODEL,
        messages=[
            {"role": "system", "content": instruction_prompt},
            {"role": "user", "content": input_query},
        ],
        stream=True,
    )
    print("\nAnswer:")
    for response_chunk in stream:
        print(response_chunk["message"]["content"], end="", flush=True)
    print()


def main():
    kb_file = sys.argv[1] if len(sys.argv) > 1 else "cat-facts.txt"

    dataset = load_dataset(kb_file)
    print(f"Loaded {len(dataset)} chunks from {kb_file}")
    build_database(dataset)

    input_query = input("\nAsk a question: ")
    retrieved_knowledge = retrieve(input_query, top_n=3)

    print("\nRetrieved knowledge:")
    for chunk, score in retrieved_knowledge:
        print(f"- ({score:.3f}) {chunk}")

    instruction_prompt = build_prompt(retrieved_knowledge)
    answer(input_query, instruction_prompt)


# quick self-check for cosine_similarity, does not need ollama
def _test_cosine():
    assert abs(cosine_similarity([1, 2, 3], [1, 2, 3]) - 1.0) < 1e-9
    assert abs(cosine_similarity([1, 0], [0, 1]) - 0.0) < 1e-9
    assert cosine_similarity([0, 0], [1, 1]) == 0.0
    print("cosine_similarity tests passed")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--test":
        _test_cosine()
    else:
        main()
