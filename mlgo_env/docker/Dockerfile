# Containerized MLGO training environment
# Build (from the repo root):
#   docker build -t mlgo-env -f docker/Dockerfile .
# Run:
#   docker run -it mlgo-env
# Note: the image contains the LLVM build artifacts and is large
# (tens of GB); building it takes roughly 1-2 hours.
FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
      git curl ca-certificates cmake ninja-build build-essential \
      zlib1g-dev libxml2-dev sudo \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/mlgo-env
COPY config.env setup.sh activate.sh ./
COPY scripts/ ./scripts/

RUN bash setup.sh

# Drop into an activated environment on container start
RUN echo 'source /opt/mlgo-env/activate.sh' >> /root/.bashrc
CMD ["/bin/bash"]
