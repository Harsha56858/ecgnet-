# Netlify deploy (read this first)

Your Git repo root is the **outer** folder (`ECG-Arrhythmia-Detection-main/`).
Netlify must use `netlify.toml` at that root — already configured.

## Step 1 — Backend on Render (required for ECG upload)

1. Push repo to GitHub
2. [Render](https://dashboard.render.com) → **New** → **Blueprint** → connect repo
3. Uses root `render.yaml` → creates `ecg-arrhythmia-api`
4. Copy URL, e.g. `https://ecg-arrhythmia-api.onrender.com`

## Step 2 — Frontend on Netlify

1. [Netlify](https://app.netlify.com) → **Add site** → **Import from Git**
2. Settings (auto from root `netlify.toml`):
   - **Base directory:** `ECG-Arrhythmia-Detection-main/webapp/frontend`
   - **Publish:** `dist`
3. **Site settings → Environment variables:**
   - `NETLIFY_BACKEND_URL` = your Render URL (no trailing slash)
4. **Deploy site**

## Step 3 — Verify (no broken links)

| URL | Expected |
|-----|----------|
| `https://YOUR-SITE.netlify.app/` | Home page |
| `https://YOUR-SITE.netlify.app/analyze` | Analyze page (not 404) |
| `https://YOUR-SITE.netlify.app/health` | Health page (not 404) |

## If you still see broken links

| Problem | Fix |
|---------|-----|
| 404 on `/analyze` | Redeploy after latest `netlify.toml` at **repo root** |
| Blank page | Publish dir must be `dist`, not repo root |
| API errors | Set `NETLIFY_BACKEND_URL` and redeploy |
