# CPU-only image -- see 5_deployment/guides/DEPLOY_CLOUD.md for why (the pipeline's own
# benchmark, 4_evaluation/pipeline/2_benchmark_speed.ipynb, showed GPU gives no measured
# speedup today since classifier crops run unbatched; not worth the GPU cloud
# premium until that changes).
FROM python:3.11-slim

# libgl1/libglib2.0-0: opencv-python needs these even in headless use.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
# CPU-only torch/torchvision wheel -- avoids pulling multi-GB CUDA libraries
# into an image that will never see a GPU. Installed before the rest of
# requirements.txt so it wins over whatever torch version that file resolves.
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

# Only what's needed to serve predictions -- see .dockerignore for the (much
# longer) list of what's deliberately left out (data/, the phase folders, runs/,
# other model checkpoint variants, etc.).
COPY src/ src/
COPY artifacts/models/live/ artifacts/models/live/

# On a fractional-vCPU host (Render free = 0.1 vCPU), torch/OpenCV/numpy
# default to spawning threads for every core the *host machine* has, not the
# tiny slice the container is actually allotted -- causing severe context-
# switch contention that can make inference an order of magnitude slower than
# the raw CPU throttle alone would explain. Pinning to 1 thread avoids that.
ENV OMP_NUM_THREADS=1
ENV MKL_NUM_THREADS=1
ENV OPENBLAS_NUM_THREADS=1
ENV NUMEXPR_NUM_THREADS=1
ENV PYTHONUNBUFFERED=1
EXPOSE 8000

# Shell form so $PORT expands -- most PaaS hosts (Render included) inject
# their own PORT at runtime and expect the app to bind to it, not a fixed 8000.
CMD uvicorn src.backend.main:app --host 0.0.0.0 --port ${PORT:-8000}
