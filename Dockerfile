# Risk-Aware Network Traffic Forecasting -- reproduction environment
# GPU target: NVIDIA Blackwell (RTX 50-series, compute capability sm_120),
# which needs a CUDA 12.8+ runtime and a PyTorch cu128 build.
FROM nvidia/cuda:12.8.1-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-pip python3-dev libgomp1 build-essential && \
    ln -sf /usr/bin/python3 /usr/bin/python && \
    rm -rf /var/lib/apt/lists/*

RUN python -m pip install --no-cache-dir --upgrade pip

WORKDIR /workspace

# 1) PyTorch built for Blackwell (sm_120) -- CUDA 12.8 wheels
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cu128

# 2) Remaining scientific stack
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Library and tooling
COPY src/ ./src/
COPY tools/ ./tools/
COPY supplementary/ ./supplementary/

# Entry points, one per study plus the driver
COPY run_extension_pipeline.py run_crossdataset.py run_crossseries.py ./
COPY run_tau_sensitivity.py run_operational_ext.py run_horizon.py ./
COPY run_uncertainty_calibration.py check_before_push.py ./

# Neither the enterprise measurements nor the public benchmarks are baked into
# the image: `data.csv` is confidential and `dataset/` is hundreds of megabytes
# and rebuildable. Both are bind-mounted by docker-compose.yml instead.

CMD ["python", "run_extension_pipeline.py", "--preset", "full", \
     "--out", "results/ext_full"]
