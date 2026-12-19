import os, tempfile

_tmp = tempfile.mkdtemp()
os.environ["DATABASE_URL"] = f"sqlite:///{_tmp}/test.db"
os.environ["EMBEDDING_BACKEND"] = "hash"      # offline: no model download
os.environ["RERANKER_BACKEND"] = "lexical"
os.environ["ANTHROPIC_API_KEY"] = ""
