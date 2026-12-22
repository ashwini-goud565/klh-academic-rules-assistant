# KLH Academic Rules Assistant — Streamlit Community Cloud

This is a cloud-ready RAG chatbot for the Y25 B.Tech. Artificial Intelligence and Data Science academic regulations.

## Important: add the correct source PDF
The uploaded hackathon handout specifies that the only source for academic-rule answers must be `KLH_Document.pdf`. The handout itself is not that regulations document. Add the official regulations PDF to:

`data/KLH_Document.pdf`

The app will not pretend that the handout contains the academic rules. Until the actual regulations PDF is added, the chatbot cannot answer the ten regulation questions accurately.

## Files
- `app.py` — complete Streamlit application
- `requirements.txt` — Python dependencies
- `data/KLH_Document.pdf` — add the official regulations PDF here
- `.gitignore` — excludes secrets and local files

The app includes all PO1–PO11 and PSO1–PSO3 descriptions supplied with the project, plus all ten hackathon test questions.

## Step 1 — Create a GitHub account
Go to https://github.com and create a free account if you do not already have one.

## Step 2 — Create a repository
1. Sign in to GitHub.
2. Click the `+` icon → `New repository`.
3. Repository name: `klh-academic-rules-assistant`.
4. Choose Public (simplest for a hackathon) or Private.
5. Click `Create repository`.

## Step 3 — Upload the project files
Upload these items to the root of the GitHub repository:
- `app.py`
- `requirements.txt`
- `.gitignore`
- `data/KLH_Document.pdf` (the actual official regulations PDF)

Create the `data` folder in GitHub if it does not exist, then upload the PDF into it. Keep the filename exactly `KLH_Document.pdf`.

Do not upload API keys, `.streamlit/secrets.toml`, or other passwords to GitHub.

If GitHub rejects the PDF because it is too large, do not rename it or silently omit it. Use a supported Git LFS workflow or ask for an alternate hosting approach; the app needs access to the PDF at runtime.

## Step 4 — Get a Gemini API key
1. Open https://aistudio.google.com/app/apikey
2. Sign in with your Google account.
3. Select `Create API key`.
4. Copy the key and keep it private.

Gemini API usage has model-specific rate limits and terms. Check the current pricing and limits in Google AI Studio before your demonstration. Do not assume unlimited free usage.

## Step 5 — Create your Streamlit Community Cloud account
1. Open https://share.streamlit.io
2. Click `Continue with GitHub`.
3. Authorize Streamlit to access the repository.
4. Finish account setup.

## Step 6 — Deploy the app
1. In Streamlit Community Cloud, click `Create app`.
2. Select `Yup, I have an app`.
3. Choose your GitHub repository: `klh-academic-rules-assistant`.
4. Branch: `main`.
5. Main file path: `app.py`.
6. Optional custom app URL: `klh-academic-rules-assistant` (if available).
7. Open `Advanced settings` before deployment if needed.
8. In the Secrets field, paste this TOML (replace the placeholder with your real key):

```toml
GEMINI_API_KEY = "PASTE_YOUR_REAL_GEMINI_API_KEY_HERE"
```

9. Click `Deploy`.

The app will install the dependencies and start. First deployment can take several minutes.

## Step 7 — Test your public URL
Streamlit will provide a public URL ending in `.streamlit.app`. Open it in an incognito/private browser window to confirm that it is publicly accessible.

## Step 8 — Test all ten questions
Open the `10 hackathon test queries` tab. Select each question, copy it to the chatbot tab, and run it. Confirm:
- the answer matches the actual regulations;
- the cited section is correct;
- the cited page is correct;
- unsupported questions are marked unavailable.

Do not present unverified citations as correct. The quality of retrieval depends on the text extraction quality of the supplied PDF.

## Step 9 — Update the deployed app
When you edit `app.py` or `requirements.txt`, commit and push the changes to GitHub. Streamlit Community Cloud detects repository updates and redeploys the app.

## How the RAG implementation works
- **Extraction:** PDFPlumber extracts page text and tables.
- **Chunking:** approximately 1,200-character chunks with 180-character overlap; each chunk retains original page and detected heading metadata.
- **Index:** scikit-learn TF-IDF creates a sparse searchable index. This avoids downloading a large embedding model into the free cloud runtime.
- **Retrieval:** cosine similarity returns the six highest-scoring chunks.
- **Generation:** Gemini receives only the retrieved chunks, with a strict prompt requiring grounded answers and section/page citations.
- **Out-of-scope:** a relevance threshold rejects unrelated questions; the model is instructed to say when the retrieved evidence does not support an answer.

TF-IDF is a lexical retrieval method, not a dense semantic embedding model. It is lightweight and practical for a small regulations PDF. If testing shows weak retrieval for paraphrased questions, upgrade the retriever to a hosted embedding API or a compact embedding model.

## Important operational notes
- The Streamlit app's local filesystem is not a permanent database. This app rebuilds its in-memory index from the repository PDF when the app starts.
- Never put your Gemini key in source code or commit it to GitHub.
- The Gemini API is an external service; network access, quotas, rate limits, and model availability can affect answers.
- Scanned/image-only PDFs may require OCR. Check that the PDF text is extractable.
- Always verify the ten benchmark answers and citations against the original PDF before the judging session.
