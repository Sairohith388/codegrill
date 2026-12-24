"""Entry point for Hugging Face Spaces (free tier).

The free Space runs `python app.py` and expects a web server on port 7860.
We simply start our own FastAPI app there: no Gradio UI needed.
"""
import os

# Public-demo settings: smaller indexes, and a repo that's ready as soon as the server starts
os.environ.setdefault("MAX_CHUNKS", "80")
os.environ.setdefault("DEMO_REPO", "https://github.com/Sairohith388/codegrill")

# Free "ZeroGPU" Spaces refuse to start unless at least one function asks for a GPU.
# We never need a GPU (Gemini runs in Google's cloud), so this is just a harmless placeholder.
try:
    import spaces

    @spaces.GPU
    def _gpu_placeholder():
        pass

    # ZeroGPU normally waits for Gradio's launch() to say "startup done".
    # We run plain uvicorn instead, so we send that signal ourselves.
    if spaces.zero.zerogpu_mode_enabled():
        spaces.zero.startup()
except ImportError:  # running locally, where the `spaces` package isn't installed
    pass

import uvicorn
from server import app

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 7860)))
