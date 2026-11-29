# Deploy FinSight AI on Vercel (demo)

## 1. Put the code on GitHub
1. Go to github.com, sign in, click **+ > New repository**. Name it `finsight-ai`, keep it Public or Private, click **Create repository**.
2. Click **uploading an existing file**.
3. Open this project folder on your computer, select **everything inside it** (not the folder itself, not the zip) and drag it into the GitHub page.
   Make sure `api`, `website`, `finance_ai`, `seed`, `vercel.json`, `requirements.txt` and `.python-version` are all there.
4. Click **Commit changes**.

## 2. Connect Vercel
1. Go to vercel.com and sign up with **Continue with GitHub**.
2. Click **Add New > Project**, find `finsight-ai`, click **Import**.
3. Framework Preset: **Other**. Leave build settings empty.
4. Open **Environment Variables** and add:
   - `FINSIGHT_SECRET` = any long random text (40+ characters)  <- REQUIRED, otherwise login breaks
   - `FINSIGHT_HTTPS` = `1`
5. Click **Deploy**. After 1-3 minutes you get a link like `finsight-ai.vercel.app`.

From now on, every change you push to GitHub is deployed automatically.

## 3. Use it
Open the link, **Register**, then click **Load demo data**.

## Important limits (demo only)
- Vercel has no permanent disk. Accounts and data live in a temporary folder and can disappear when
  Vercel restarts or switches instance. If you are sent back to the login page, just register again
  and click **Load demo data**.
- Do your demo registration right before showing the teacher.
- For a permanent version, move the SQLite database to an online database (for example Neon Postgres)
  or deploy on Render / PythonAnywhere.

## What was changed for Vercel
- `api/index.py` and `vercel.json`: entry point and routing for Vercel.
- `finance_ai/config.py`: on Vercel, data is stored in `/tmp` (the only writable place).
- `seed/base_model.joblib`: pre-trained model shipped with the code, so there is no 15-second training on start.
- `website/store.py`: copies the shipped model (retrains only if it cannot be loaded).
- `website/__init__.py`: logs out sessions the current instance does not know.
- `requirements.txt`: only what the website needs. `requirements-dev.txt` has the extra tools for local work.
