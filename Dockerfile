# CPU MuJoCo runtime. Robot models download on first use into the mounted cache.
FROM python:3.12-slim-bookworm
COPY --from=ghcr.io/astral-sh/uv:0.12.7 /uv /usr/local/bin/uv
RUN apt-get update && apt-get install -y --no-install-recommends git libegl1 libgl1 libegl-mesa0 libgl1-mesa-dri \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /opt/deploybench
COPY pyproject.toml uv.lock README.md LICENSE ./
COPY deploybench ./deploybench
COPY configs/policies ./configs/policies
COPY docs/site/logos ./docs/site/logos
COPY docs/site/overview.css ./docs/site/overview.css
COPY docs/site/fonts ./docs/site/fonts
RUN uv sync --locked --no-editable --no-dev --extra mujoco --extra gym --extra viz && uv cache clean
ENV PATH="/opt/deploybench/.venv/bin:$PATH" MUJOCO_GL=egl DEPLOYBENCH_CACHE=/cache OPENBLAS_NUM_THREADS=1
WORKDIR /work
ENTRYPOINT ["deploybench"]
CMD ["list"]
