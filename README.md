# LLM Wiki

Turn a collection of notes into a Markdown wiki you can question from the command line. During ingestion, Claude combines related material into pages. A query retrieves those pages by similarity and uses them to generate an answer. You can inspect the pages behind each answer with `--verbose`.

[Architecture diagram](llm_wiki_architecture.png) · [Example sources](sources/) · [Wiki pages](wiki/) · [MIT license](LICENSE)

## Run locally without API keys

The local mode uses a downloaded chat model for summaries and answers. It ranks Markdown and text files by cosine similarity over hashed word counts. It stores one page per source in `wiki-local/` and leaves the cloud index in `wiki/` untouched. This mode is useful for small collections with overlapping terms.

### Set up once

From the repository root, use Python 3.12 with uv. The following commands install the tested CPU stack and download about 1 GB of model weights from [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct). The model is a separate download.

```sh
uv venv --python 3.12
uv pip install -e . transformers==4.57.6
uv pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
```

Activate the environment with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in Bash, then run

```sh
python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-0.5B-Instruct',revision='7ae557604adf67be50417f59c2c2f167def9a775',allow_patterns=['*.json','*.safetensors','*.txt'],local_dir='qwen')"
```

Set the model directory in each shell before running the CLI.

- PowerShell — `$env:LLM_WIKI_MODEL = (Resolve-Path qwen).Path`
- Bash — `export LLM_WIKI_MODEL="$PWD/qwen"`

### Ingest and query offline

```sh
python main.py init
python main.py ingest sources/attention_paper_excerpt.txt sources/backprop_notes.md
python main.py query "How does attention work?" --verbose --save
python main.py status
python main.py lint
python test_local.py
```

The end-to-end test uses a temporary workspace with provider keys removed and Hugging Face offline mode enabled. It checks two ingested pages, retrieval of a known fact, saved output and lint. The first CPU run can take several minutes.

Local ingestion copies external source files into `sources/`. Keep personal notes outside version control by setting `LLM_WIKI_ROOT` to a separate working directory. Use unique filenames. The source excerpt is capped at 50,000 characters and generation uses the first 3,072 prompt tokens. Verify answers against the stored text. URL ingestion and deep lint are cloud-only features. Unset `LLM_WIKI_MODEL` to return to cloud mode.

## Cloud mode with the included machine learning example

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
