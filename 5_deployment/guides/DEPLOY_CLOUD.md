# Deploying to the cloud (Render, CPU-only)

Unattended cloud deployment, so you don't need to keep a laptop on and
tunneled (see the earlier ngrok setup, which this replaces for anything
long-term). Everything needed to deploy lives in this repo (`Dockerfile`,
`render.yaml`, `.gitignore`/`.dockerignore` tuned for it) — this doc is just
the account-side steps only you can do.

**CPU, not GPU**: `4_evaluation/pipeline/2_benchmark_speed.ipynb` measured GPU vs CPU
end-to-end latency as basically identical right now (720ms vs 705ms/image)
because classifier crops run one at a time, unbatched — GPU's advantage never
gets exercised. CPU is a few times cheaper on every cloud platform, so it's
the right call today. Revisit if/when the classifier is batched.

## What's in the repo already

- `Dockerfile` — CPU-only image (installs the CPU torch wheel specifically,
  not the CUDA one this dev machine uses), copies only `src/`,
  `artifacts/models/live/` — everything needed to serve, nothing else.
- `render.yaml` — Render Blueprint config: one web service, Docker runtime,
  `/health` as the health check path, auto-generates the access key as an
  env var.
- `.gitignore` updated to exclude `data/`, `artifacts/` (except `models/live/`), `reports/` (1.5GB+254MB+72MB,
  training artifacts, not needed to serve) and every model checkpoint variant
  except what the app loads from `artifacts/models/live/` (~12MB total).
- `src/backend/main.py`'s access key now reads `API_ACCESS_KEY` from the
  environment first — required on Render, since its filesystem resets on
  every redeploy (a file-persisted key would silently rotate and lock
  everyone out).

## Steps (yours to run — account/billing actions)

1. **Get this repo onto GitHub** (Render deploys from a git remote):
   ```bash
   git add -A
   git commit -m "Initial commit: coffee bean grading pipeline"
   gh repo create coffee-classify --private --source=. --remote=origin --push
   ```
   (`--private` keeps it out of public view; model files are small and
   non-sensitive but there's no reason to default to public. Change to
   `--public` if you want it visible.)

2. **Create a Render account** at render.com if you don't have one (free to
   sign up, the `starter` plan in `render.yaml` is the cheapest always-on
   tier — check current pricing on their site, it changes).

3. **New → Blueprint**, connect the GitHub repo you just pushed. Render reads
   `render.yaml` automatically and sets up the service.

4. **First deploy takes a few minutes** (Docker build + CPU torch download).
   Watch the build log in Render's dashboard for errors.

5. **Get your access key**: Render dashboard → your service → Environment
   tab → `API_ACCESS_KEY` value (it auto-generated one per `render.yaml`'s
   `generateValue: true`). Share this with whoever should be able to run
   predictions, same as the ngrok setup — paste it into the page's "Access
   key" field.

6. **Your permanent URL** is shown at the top of the service page
   (`https://coffee-bean-grading-xxxx.onrender.com` or similar — Render
   assigns the exact subdomain).

## After that

- **Redeploy on every push**: Render auto-deploys when you push to the
  connected branch. To ship a different model checkpoint, update
  `DETECTOR_CKPT`/`CLASSIFIER_CKPT` in `src/backend/inference.py`, copy the
  new file into `artifacts/models/live/` (git tracks that folder),
  commit, push.
- **Free tier caveat** (if you pick `free` instead of `starter` in
  `render.yaml`): the service spins down after 15 minutes idle and takes
  ~30-60s to wake on the next request (cold start + model loading) — fine for
  a low-traffic demo, not for anything latency-sensitive.
- **Rate limiting is still in-memory, single-process** (`src/backend/main.py`) —
  resets on every redeploy/restart, doesn't share state if you ever scale to
  multiple instances. Fine for current scale; revisit if traffic grows.
- **Logs**: Render dashboard → Logs tab, streams stdout (includes the startup
  line that used to print the access key — now that's an env var instead, so
  check the Environment tab, not the logs, for the key).

## Rollback / stopping billing

Render dashboard → service → Settings → Suspend (stops billing, keeps
config) or Delete (removes entirely). Nothing on this end needs cleanup — the
git remote and local repo are unaffected either way.
