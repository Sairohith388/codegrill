# How the cloud builds and runs CodeGrill (Hugging Face Spaces, Render, or any Docker host).
FROM python:3.13-slim

# git is needed to clone the repos we index
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*

# Hugging Face Spaces runs containers as user 1000
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH
WORKDIR $HOME/app

# Install libraries first (cached between builds), then copy the code
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY --chown=user . .

# Public-demo settings: smaller indexes, and a repo that's ready as soon as the server starts
ENV MAX_CHUNKS=80 DEMO_REPO=https://github.com/Sairohith388/codegrill
EXPOSE 7860
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "7860"]
