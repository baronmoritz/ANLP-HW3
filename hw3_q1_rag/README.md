# Simple RAG from Scratch

A minimal retrieval-augmented generation system. It loads a plain-text knowledge base,
embeds every line with a local embedding model, retrieves the most similar lines for a
question with hand-written cosine similarity, and streams a grounded answer from a local
language model. No vector database, no numpy, just Ollama.

## Pipeline

1. Load and segment the knowledge base (one non-empty line = one chunk).
2. Build an in-memory vector store by embedding each chunk.
3. Retrieve the top-n chunks for the query using cosine similarity.
4. Put the retrieved chunks into a context-grounded prompt.
5. Stream the answer from the language model.

## Setup

Install the Python dependency:

```bash
pip install -r requirements.txt
```

Install [Ollama](https://ollama.com) and pull the two models:

```bash
ollama pull hf.co/CompendiumLabs/bge-base-en-v1.5-gguf
ollama pull hf.co/bartowski/Llama-3.2-1B-Instruct-GGUF
```

## Usage

Default knowledge base (`cat-facts.txt`):

```bash
python demo.py
```

Second knowledge base (rebuilds the vector store from scratch, no leftover chunks):

```bash
python demo.py cat-db-fiction-confusing.txt
```

The script loads the file, embeds every chunk, asks for a question, prints the retrieved
chunks with their similarity scores, and then streams the grounded answer.

Cosine similarity has a small standalone self-check that does not need Ollama:

```bash
python demo.py --test
```

## Files

- `demo.py` - the RAG implementation
- `cat-facts.txt` - primary knowledge base
- `cat-db-fiction-confusing.txt` - second knowledge base with conflicting dated records
- `requirements.txt` - Python dependency

## Evaluation

All questions use `top_n=3`. Switch knowledge bases by passing the file as an argument so
the vector store is rebuilt and no earlier chunks remain.

Expected answers from the knowledge base:

- Q1: the Jacobson's organ, located in the upper surface (roof) of the mouth.
- Q2: about three years awake (a nine-year-old cat sleeps two thirds of its life, so only one third, roughly three years, is spent awake).
- Q3: the Riverside Luna needs rabbit-based food and wears a yellow collar.
- Q4: no, Juniper cannot attend the 2026-05-02 event because a vet note dated 2026-05-01 requires seven days of rest.

| Knowledge Base                 | Question | `top_n` | Generated Response        | Correct? | Improvement Strategy                                   |
| ------------------------------ | --------:| -------:| ------------------------- | -------- | ------------------------------------------------------ |
| `cat-facts.txt`                |        1 |       3 | The Jacobson's organ, which I mentioned in the context, allows cats to detect chemical signals through scent glands. It is not located on their face, but rather behind their mouth.    | Partial  | Organ name is right, but the location is stated as "behind the mouth" instead of the upper surface of the mouth, and "scent glands" is not in the context. A larger model or explicit instruction to quote the location verbatim would fix this. |
| `cat-facts.txt`                |        2 |       3 | Since a cat spends an average of 2/3 of every day sleeping and only 1/3 awake, if a cat is 9 years old, it would be asleep for approximately 6.75 years (9 x 0.67). Therefore, it would have been awake for around 2.25 years    | No       | The context states the cat has been awake for exactly three years, but the 1B model did its own inconsistent arithmetic (2.25). Tell the prompt to prefer a stated number over recomputing, or use a stronger model. |
| `cat-db-fiction-confusing.txt` |        3 |       3 | The Northside Luna needs rabbit-based food because her record lists a chicken allergy. She wears a yellow collar.    | No       | Wrong Luna: rabbit food and the yellow collar belong to the Riverside Luna. The model mixed up the two records. Add the shelter name to the query, or rerank so the Riverside lines rank higher. |
| `cat-db-fiction-confusing.txt` |        4 |       3 | Based on the information provided, it appears that Juniper is still recovering from a veterinary note dated 2026-05-01 and cannot attend the adoption event on Saturday, May 2nd, as stated in the veterinary note. The fact suggests that Juniper should rest for seven days after her recent surgery, making it unlikely she can attend the scheduled adoption event.   | Yes      | Correct conclusion with the right dated evidence, though "recent surgery" is not in the context. Raise `top_n` so both dated notes are retrieved and warn the prompt against adding unstated reasons. |

In all four cases the retrieval returned chunks that support the correct answer, so the
mistakes come from the 1B language model, not from the retrieval: it restates the location
loosely (Q1), redoes arithmetic that the context already gives (Q2), and mixes up the two
Luna records in the confusing knowledge base (Q3). A larger model, a higher `top_n`, or
reranking would address most of these.
