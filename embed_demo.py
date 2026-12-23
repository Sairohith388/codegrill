import math
from google import genai
from google.genai import types
 
client = genai.Client(http_options=types.HttpOptions(timeout=30_000))
EMBED_MODELS = ["gemini-embedding-2", "gemini-embedding-001"]
 
# A few tiny "chunks" of code, like pieces of a repo.
chunks = [
    "def login(user, password):\n    return check_hash(password, user.pw_hash)",
    "def add_to_cart(cart, item):\n    cart.items.append(item)\n    cart.total += item.price",
    "def max_subarray(nums):\n    cur = best = nums[0]\n    for x in nums[1:]:\n        cur = max(x, cur + x)\n        best = max(best, cur)\n    return best",
    "def send_email(to, subject, body):\n    smtp.sendmail(FROM, to, f'Subject: {subject}\\n\\n{body}')",
]
 
 
def embed(texts):
    """Turn a list of texts into a list of vectors (lists of numbers)."""
    return [embed_one(t) for t in texts]   # one call per text = one vector per text
 
 
def embed_one(text):
    for model in EMBED_MODELS:
        try:
            result = client.models.embed_content(
                model=model,
                contents=text,
                config=types.EmbedContentConfig(output_dimensionality=768),
            )
            return result.embeddings[0].values
        except Exception as e:
            print(f"  ({model} failed: {str(e)[:80]}... trying next)")
    raise SystemExit("No embedding model available right now.")
 
 
def cosine_similarity(a, b):
    """How much two vectors point the same way: 1 = same meaning, 0 = unrelated."""
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))
 
 
chunk_vectors = embed(chunks)
assert len(chunk_vectors) == len(chunks), "Expected one vector per chunk!"
print(f"Each chunk became a list of {len(chunk_vectors[0])} numbers.")
print("First 5 numbers of chunk 1:", [round(v, 3) for v in chunk_vectors[0][:5]], "\n")
 
while True:
    query = input("Search the code by MEANING (or 'quit'): ")
    if query.strip().lower() == "quit":
        break
    q = embed([query])[0]
    ranked = sorted(zip(chunks, chunk_vectors), key=lambda cv: cosine_similarity(q, cv[1]), reverse=True)
    for chunk, vec in ranked:
        print(f"  {cosine_similarity(q, vec):.3f}  {chunk.splitlines()[0]}")
    print()
 