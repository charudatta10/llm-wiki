"""Run an isolated, real-model CLI round trip with LLM_WIKI_MODEL set."""
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

root = Path(__file__).resolve().parent
model = Path(os.environ["LLM_WIKI_MODEL"]).resolve()
with TemporaryDirectory() as work:
    env = dict(os.environ, LLM_WIKI_ROOT=work, LLM_WIKI_MODEL=str(model),
               HF_HUB_OFFLINE="1", PYTHONUTF8="1")
    for key in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "API_KEY"):
        env.pop(key, None)

    def run(*args):
        result = subprocess.run([sys.executable, str(root / "main.py"), *args],
                                check=False, capture_output=True, encoding="utf8", env=env)
        assert result.returncode == 0, result.stderr
        print(result.stdout, flush=True)
        return result.stdout

    run("init")
    source = Path(work) / "sources" / "observatory.txt"
    source.write_text("The observatory telescope is named Juniper. Its mirror measures four meters.", encoding="utf8")
    run("ingest", str(source), str(root / "sources" / "attention_paper_excerpt.txt"))
    wiki = Path(work) / "wiki-local"
    assert not (Path(work) / "wiki").exists()
    assert "## Summary" in (wiki / "source_observatory_txt.md").read_text(encoding="utf8")
    answer = run("query", "What is the name of the observatory telescope?", "--top-k", "1", "--verbose", "--save")
    assert "Juniper" in answer and "Observatory" in answer
    assert "Juniper" in (wiki / "what_is_the_name_of_the_observatory_telescope.md").read_text(encoding="utf8")
    run("status")
    assert "All checks passed" in run("lint")
    print("Real local model round trip passed")
