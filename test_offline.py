"""Run from the project root. No network calls or API keys required."""
import json
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from click.testing import CliRunner

os.environ.pop("LLM_WIKI_MODEL", None)

with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, {"LLM_WIKI_ROOT": root}):
    from llm_wiki.cli import cli
    from llm_wiki import embeddings, ingest, query
    from llm_wiki.index import EmbeddingIndex

    def run(*args):
        result = CliRunner().invoke(cli, args)
        if result.exception:
            raise result.exception
        return result.output

    run("init")
    source = Path(root) / "sources" / "example.md"
    source.write_text("A network learns weights.", encoding="utf-8")
    responses = [json.dumps(["neural_networks"]), "A network learns weights.", "# Index"]
    with patch.object(ingest, "_get_client") as client, patch.object(
        embeddings, "embed", return_value=[1.0] + [0.0] * 1535
    ), patch.object(query.anthropic, "Anthropic") as provider:
        client.return_value.messages.create.side_effect = [
            SimpleNamespace(content=[SimpleNamespace(text=text)]) for text in responses
        ]
        run("ingest", str(source))
        assert "neural_networks" in EmbeddingIndex.load().entries
        stream = provider.return_value.messages.stream.return_value
        stream.__enter__.return_value.text_stream = ["Learned weights"]
        assert "Learned weights" in run("query", "What changes?", "--verbose")
        run("status")
        run("lint")
    print("Offline CLI ingestion, retrieval and maintenance passed")
