"""Step 1 of RAG: download a GitHub repo, cut it into chunks, embed them, store them in a vector database."""
import ast
import os
import subprocess
import sys
import chromadb
from common import embed
 
CODE_EXTENSIONS = {".py", ".js", ".ts", ".java", ".cpp", ".c", ".go", ".rb", ".cs"}
SKIP_DIRS = {".git", "node_modules", "venv", ".venv", "__pycache__", "dist", "build"}
MAX_CHUNKS = 150          # keeps us inside the free tier's limits
WINDOW = 40               # lines per chunk for non-Python files
 
 
# ---------- 1. Download the repo ----------
def clone(url):
    name = url.rstrip("/").removesuffix(".git").split("/")[-1]
    path = os.path.join("repos", name)
    if not os.path.exists(path):
        print(f"Cloning {url} ...")
        subprocess.run(["git", "clone", "--depth", "1", url, path], check=True)
    return name, path
 
 
# ---------- 2. Chunking: cut files into meaningful pieces ----------
def chunk_python(source, filename):
    """Python: one chunk per top-level function or class, using Python's own parser (ast)."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return chunk_lines(source, filename)
    lines = source.splitlines()
    chunks, covered = [], set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            code = "\n".join(lines[node.lineno - 1 : node.end_lineno])
            chunks.append({"name": f"{filename}:{node.name}", "line": node.lineno, "code": code})
            covered.update(range(node.lineno - 1, node.end_lineno))
    # Code outside any function (imports, main loop...) still matters, so keep it too.
    rest = "\n".join(l if i not in covered else "" for i, l in enumerate(lines))
    for c in chunk_lines(rest, filename):
        c["code"] = "\n".join(l for l in c["code"].splitlines() if l.strip())
        c["name"] = c["name"].replace(":lines", ":top-level lines")
        chunks.append(c)
    return chunks
 
 
def chunk_lines(source, filename):
    """Other languages: simple fixed windows of lines."""
    lines = source.splitlines()
    return [
        {"name": f"{filename}:lines {i + 1}-{min(i + WINDOW, len(lines))}", "line": i + 1,
         "code": "\n".join(lines[i : i + WINDOW])}
        for i in range(0, len(lines), WINDOW)
        if "\n".join(lines[i : i + WINDOW]).strip()
    ]
 
 
def collect_chunks(repo_path):
    chunks = []
    for root, dirs, files in os.walk(repo_path):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for f in sorted(files):
            ext = os.path.splitext(f)[1]
            if ext not in CODE_EXTENSIONS:
                continue
            full = os.path.join(root, f)
            rel = os.path.relpath(full, repo_path).replace("\\", "/")
            with open(full, encoding="utf-8", errors="ignore") as fh:
                source = fh.read()
            chunks += chunk_python(source, rel) if ext == ".py" else chunk_lines(source, rel)
    return chunks
 
 
# ---------- 3. Embed every chunk and store it in the vector database ----------
def main():
    if len(sys.argv) < 2:
        print("Usage: python index_repo.py <github_repo_url>")
        sys.exit(1)
    name, path = clone(sys.argv[1])
    chunks = collect_chunks(path)
    print(f"Found {len(chunks)} chunks.")
    if len(chunks) > MAX_CHUNKS:
        print(f"That's a lot for the free tier, so only the first {MAX_CHUNKS} will be indexed.")
        chunks = chunks[:MAX_CHUNKS]
 
    db = chromadb.PersistentClient(path="vector_db")        # saved to disk in a folder
    try:
        db.delete_collection(name)                            # re-indexing starts fresh
    except Exception:
        pass
    collection = db.create_collection(name, metadata={"hnsw:space": "cosine"})
 
    for i, c in enumerate(chunks, 1):
        print(f"  [{i}/{len(chunks)}] embedding {c['name']}")
        collection.add(
            ids=[str(i)],
            embeddings=[embed(f"{c['name']}\n{c['code']}")],
            documents=[c["code"]],
            metadatas=[{"name": c["name"], "line": c["line"]}],
        )
    print(f"\nDone! Indexed {len(chunks)} chunks into collection '{name}'.")
    print(f"Now run: python grill_repo.py {name}")
 
 
if __name__ == "__main__":
    main()
 