# Same runtime layers as the TileOPs CI runner, without its Actions agent.
FROM ghcr.io/tile-ai/tileops-dev:cuda13.2-torch2.14-tilelang0.1.16@sha256:10d53e02f953816b667a3620036bbe07e2408e0bb172caebbefca81a0b90d2ec

ENV MPLBACKEND=Agg PLAYWRIGHT_BROWSERS_PATH=/opt/playwright \
    PYTHONDONTWRITEBYTECODE=1 PIP_DISABLE_PIP_VERSION_CHECK=1

RUN python -m pip install --no-cache-dir --only-binary=:all: \
        matplotlib==3.11.2 playwright==1.63.0 \
    && python -c "from importlib.metadata import version; assert [version(p) for p in ('torch', 'tilelang', 'numpy')] == ['2.14.0+cu132', '0.1.16', '2.2.6']" \
    && nvcc --version | grep -F 'release 13.2,' \
    && command -v compute-sanitizer

# Use Ubuntu's repositories for browser libraries. The parent already supplies CUDA.
RUN set -eu; \
    sed -i 's|http://|https://|g' /etc/apt/sources.list; \
    echo 'Dir::Etc::sourceparts "-";' > /etc/apt/apt.conf.d/99tilelynx; \
    python -m playwright install --with-deps --no-shell chromium; \
    rm /etc/apt/apt.conf.d/99tilelynx; \
    rm -rf /var/lib/apt/lists/*; \
    chmod -R a+rX /opt/playwright

WORKDIR /work
ENTRYPOINT []
CMD ["bash"]
