# MoSSGA — Deployment Guide

## Run Locally

```bash
# 1. Install dependencies (CPU-only PyTorch + prebuilt spaCy wheel included)
pip install -r requirements.txt

# 2. (Optional) Create .env file for higher GitHub API rate limits
copy .env.example .env
# Edit .env and add your GITHUB_TOKEN

# 3. Run the app
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## Option 1: Streamlit Community Cloud (Free & Easiest)

**Best for:** Quick demos and sharing (`mossga.streamlit.app`).

1. Push your repo to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **New app**, select your repo, and set **Main file path** to `app.py`.
4. *(Recommended)* Under **Advanced settings**, choose **Python 3.11** and optionally add `GITHUB_TOKEN` under **Secrets**.
5. Click **Deploy**.

> **About Sleep / Hibernation on Streamlit Cloud:** Free-tier Streamlit Community Cloud apps automatically go to sleep after **12 hours of inactivity** (no official toggle disables this). Open the URL once 5–10 minutes before interviews or recruiter demos to wake it. `requirements.txt` uses CPU-only PyTorch (`--extra-index-url https://download.pytorch.org/whl/cpu`) and the prebuilt `en_core_web_sm` wheel so cold rebuilds and wakeups stay fast without downloading CUDA libraries.

---

## Option 2: Docker / 24-7 Cloud Hosting (No Sleep)

Use the included `Dockerfile` on **Render**, **Railway**, **Google Cloud Run**, or any VPS when you want zero hibernation or pre-baked models:

```bash
docker build -t mossga-pro .
docker run -p 8501:8501 -e PORT=8501 mossga-pro
```

- `Dockerfile` pre-caches `all-MiniLM-L6-v2` and installs `en_core_web_sm` during image build, so container startups do not wait for model downloads.
- Also works with **Hugging Face Spaces (Docker SDK)** (`PORT=7860` default, 48-hour inactivity window with automatic wake-up on page visit).

---

## Option 3: Render.com / Railway.app (Python Runtime)

1. Connect your GitHub repository.
2. **Build Command:** `pip install -r requirements.txt`
3. **Start Command:** `streamlit run app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true`
4. Optional environment variables:
   - `GITHUB_TOKEN`: GitHub Personal Access Token (raises GitHub REST API limit from 60 to 5,000 req/hr)
   - `HF_HUB_DISABLE_SYMLINKS_WARNING`: `1`
