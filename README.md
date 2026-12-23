# LLM Wiki

Turn a collection of notes into a Markdown wiki you can question from the command line. During ingestion, Claude combines related material into pages. A query retrieves those pages by similarity and uses them to generate an answer. You can inspect the pages behind each answer with `--verbose`.

[Architecture diagram](llm_wiki_architecture.png) · [Example sources](sources/) · [Wiki pages](wiki/) · [MIT license](LICENSE)

## Try the included machine learning example

Use Python 3.12 or later. From a fresh checkout, create a virtual environment and install the CLI. The package includes dotenv and YouTube transcript support. For a locked environment use `uv sync --locked`.

```sh
python -m venv .venv
# On macOS or Linux
source .venv/bin/activate
# In Windows PowerShell use .\.venv\Scripts\Activate.ps1 instead
python -m pip install -e .
python main.py init
python main.py status
```

Before ingestion, set two environment variables in your shell. Keep credentials outside version control.

| Variable | Used for |
| --- | --- |
| `ANTHROPIC_API_KEY` | Claude page synthesis and answers |
| `OPENAI_API_KEY` | OpenAI embeddings with `text-embedding-3-small` |

The [embedding client](llm_wiki/embeddings.py) also accepts the legacy `API_KEY`. Ingestion and queries send content to external providers and can incur charges. Start with the public examples in a disposable checkout because ingestion updates wiki files.

```sh
python main.py ingest sources/transformer_applications.md sources/attention_paper_excerpt.txt sources/backprop_notes.md
python main.py query "How does attention relate to neural network training?" --verbose
python main.py lint
python main.py status
```

Compare the retrieved page titles and similarity scores with the answer. Check whether the answer explains both how attention weights information and how training changes the model parameters. The exact wording depends on the model and current wiki.

Run `python test_offline.py` to check the pipeline with simulated API responses in a temporary directory.

## Trace the pipeline

1. [Ingestion](llm_wiki/ingest.py) routes notes to relevant pages and synthesizes updates.
2. [Embeddings](llm_wiki/embeddings.py) represent page text as vectors.
3. [Query](llm_wiki/query.py) retrieves related pages and streams an answer.
4. [CLI](llm_wiki/cli.py) exposes maintenance commands including `lint` and `status`.

## Example screenshots

<img width="1625" height="906" alt="image" src="https://github.com/user-attachments/assets/ab1e8322-45b7-4def-b724-7d399cddd884" />

<img width="1918" height="862" alt="image" src="https://github.com/user-attachments/assets/f9b4268d-da3e-45c5-a50d-3f298b81b61b" />
