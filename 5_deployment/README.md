# Phase 5: Deployment

The web app code is `src/backend/` and `src/frontend/`. `Dockerfile` and `render.yaml` stay at the repo root.

## `guides/`
| File | For |
|---|---|
| `BEGINNER_DEPLOY_GUIDE.md`, `shareable/*.docx` | Non-developers installing from the zip |
| `RUN_MODELS.md` | Running the models from the weight files |
| `API.md` | HTTP endpoints and access key |
| `DEPLOY_CLOUD.md` | Render |

## `tools/`
| File | Purpose |
|---|---|
| `build_local_website_zip.py` | `python 5_deployment/tools/build_local_website_zip.py` writes `dist/coffee-bean-grading-local.zip` |
| `standalone_inference.py` | Inference from the weight files only |

## GPU (NVIDIA)

The CUDA Toolkit is not needed, only a recent driver.

```bash
pip install torch torchvision --force-reinstall --index-url https://download.pytorch.org/whl/cu126
```

The zip installer (`1_install.bat`) installs the CPU build, so GPU users run this afterwards.
