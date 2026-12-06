# PolicyGuard 🛡️
Human-in-the-loop content moderation assistant: AI suggests, a human decides, mistakes are tracked.

## Features
- 5 categories: safe, harassment, hate, spam, misinformation
- Local NLP (TF-IDF word and character n-grams + Logistic Regression), no key needed
- Optional Groq LLM mode that follows your written policy
- Escalation of low-confidence and high-severity cases
- Review queue, batch CSV check, insights and CSV audit log

## Run on your computer
1. Install Python 3.10 or newer.
2. In this folder: `pip install -r requirements.txt`
3. `streamlit run app.py`

## Put it online (free)
1. Create a public GitHub repository and upload `app.py`, `requirements.txt`, `README.md`.
2. Add a file named `.streamlit/config.toml` (Add file > Create new file, type that full name, paste the content).
3. Go to share.streamlit.io, sign in with GitHub, click Create app, pick the repository and `app.py`, then Deploy.

## Groq mode (optional)
Create a key at console.groq.com. In the Streamlit app settings, under Secrets, add:
`GROQ_API_KEY = "your key"`
Never upload the key to GitHub. Anyone using your public app would use your free quota,
so you can skip the secret and paste the key in the sidebar instead.

## Limitations
The local model is trained on a small set of made-up examples. It misses sarcasm, context and
unusual spelling, and it cannot check facts. This is a learning project, not a production moderator.
