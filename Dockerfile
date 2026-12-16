# Base images are pinned by digest (the exact build of the tag), so a rebuild starts from the same files.
# scripts/update_check.sh (monthly) tries newer builds of the same tags and reports; see requirements-worker.lock.
ARG CUDA_IMAGE=nvidia/cuda:12.6.3-devel-ubuntu24.04@sha256:392c0df7b577ecae17a17f6ba7f2009c217bb4422f8431c053ae9af61a8c148a
ARG UBUNTU_IMAGE=ubuntu:24.04@sha256:b70dd3c4c01054b2d52f59986b17a9b070612a0a8eee1bc8a8dde885bd120e18
ARG PY_IMAGE=python:3.13-alpine@sha256:b47659d21a60135f52f162f9a9234784dcef99bdbaf6cd57c8486bfd0eddb29d
# Find_Orb (Bill Gray, projectpluto.com): orbit fitting for linked objects. Built in its own stage from
# pinned commits; `fo` (non-interactive) and `find_orb` (terminal UI) end up in /opt/findorb/bin.
FROM ${UBUNTU_IMAGE} AS findorb
ARG JPL_EPH_REF=a73f25e54d02b99b1c0d9a9d6c61acfbb2fa3a26
ARG LUNAR_REF=110ab53d46e3e5f1952318360e7bb01cb4884674
ARG SAT_CODE_REF=2814ea074e814d0f69b4ec1aab03425ea7a6d342
ARG FIND_ORB_REF=dc55f7c78add4acfa308db1a94269d4759eee12c
RUN apt-get update && apt-get install -y --no-install-recommends build-essential git ca-certificates curl libncurses-dev zlib1g-dev \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /src
RUN for r in jpl_eph:${JPL_EPH_REF} lunar:${LUNAR_REF} sat_code:${SAT_CODE_REF} find_orb:${FIND_ORB_REF}; do \
        n=${r%%:*}; c=${r#*:}; git clone -q https://github.com/Bill-Gray/$n.git && git -C $n checkout -q $c; done \
    && mkdir -p /opt/findorb/bin /opt/findorb/lib /opt/findorb/include
ENV P=/opt/findorb
# order matters: lunar, then jpl_eph (needs lunar), then lunar's integrator (needs jpl_eph), sat_code, find_orb
RUN cd lunar && make PREFIX=$P && make PREFIX=$P install
RUN cd jpl_eph && make PREFIX=$P libjpl.a && make PREFIX=$P install
RUN cd lunar && make PREFIX=$P integrat
RUN cd sat_code && make PREFIX=$P && make PREFIX=$P install
RUN cd find_orb && make PREFIX=$P && make PREFIX=$P install
# JPL DE440 planetary ephemeris (1550-2650, ~100 MB, downloaded once at build time) so Find_Orb doesn't fall
# back to its built-in approximations
RUN mkdir -p $P/de440 && curl -fsSL -A "asteroid-hunt/0.1 (python-requests)" \
        -o $P/de440/linux_p1550p2650.440 https://ssd.jpl.nasa.gov/ftp/eph/planets/Linux/de440/linux_p1550p2650.440 \
    && test "$(stat -c %s $P/de440/linux_p1550p2650.440)" = 102272352 \
    && sed -i "s#^LINUX_JPL_FILENAME=.*#LINUX_JPL_FILENAME=$P/de440/linux_p1550p2650.440#" $P/share/findorb/data/environ.def \
    && grep -q "^LINUX_JPL_FILENAME=$P/de440/" $P/share/findorb/data/environ.def

# ---------------------------------------------------------------------------------------------------------------
# SERVER image (target `server`, ~60 MB): the work server (hunt/server.py + hunt/ledger.py) and the small worker
# agent (hunt/worker.py) need only the Python standard library. No GPU, no astronomy libraries: it fits a NAS with
# little memory. Build both images together with scripts/build_images.sh (same version tag on both).
FROM ${PY_IMAGE} AS server
ARG UID=1000
ARG GID=1000
ARG VERSION=dev
LABEL org.opencontainers.image.title="asteroid-hunt server" org.opencontainers.image.version="${VERSION}"
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 ASTEROID_HUNT_VERSION=${VERSION}
COPY hunt/__init__.py hunt/ledger.py hunt/server.py hunt/worker.py hunt/bundle.py /app/hunt/
WORKDIR /app
USER ${UID}:${GID}
EXPOSE 8891
CMD ["python", "-m", "hunt.server", "--db", "/data/ledger.sqlite", "--tokens", "/data/tokens.json", \
     "--host", "0.0.0.0", "--port", "8891"]

# ---------------------------------------------------------------------------------------------------------------
# WORKER image (target `worker`, the default: last stage): everything that searches images.
# KBMOD (GPU shift-and-stack) + astro tooling + JupyterLab
# CUDA 12.6 devel image: provides nvcc for building KBMOD's kernels.
# Host driver (620.x / CUDA 13.5) is backward compatible with 12.x.
# Other GPUs: RTX 50xx (Blackwell, sm_120) needs CUDA >= 12.8, e.g.
#   docker build --build-arg CUDA_IMAGE=nvidia/cuda:12.8.1-devel-ubuntu24.04 --build-arg CUDA_ARCH=120 .
FROM ${CUDA_IMAGE} AS worker

# KBMOD's tagged releases are old; development happens on main. Pin a main commit.
ARG KBMOD_REF=7949ef1eb1df5ef23ad4b4ce2b604cf8334c217f
# RTX 3080 = Ampere = sm_86. KBMOD's CMakeLists builds for "all" archs by
# default, which is slow; we narrow it to this card.
ARG CUDA_ARCH=86
ARG UID=1000
ARG GID=1000

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-venv python3-dev build-essential git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Python packages: exact versions from requirements-worker.lock (+ requirements-build.lock for KBMOD's build
# tools). PIP_LOCK=0 empties both (newest versions): only scripts/update_check.sh does that, for a CANDIDATE image;
# UPDATE_STAMP makes such a build fetch again instead of reusing cached layers.
ARG PIP_LOCK=1
ARG UPDATE_STAMP=
COPY requirements-worker.lock requirements-build.lock /opt/req/
RUN if [ "${PIP_LOCK}" = 0 ]; then echo "candidate build ${UPDATE_STAMP}: newest versions"; \
        : > /opt/req/requirements-worker.lock; : > /opt/req/requirements-build.lock; fi
ARG PIP_LOCKS="-c /opt/req/requirements-worker.lock --build-constraint /opt/req/requirements-build.lock"
RUN python3 -m venv $VIRTUAL_ENV && pip install -c /opt/req/requirements-worker.lock --upgrade pip wheel setuptools

# Build KBMOD from source
RUN git clone https://github.com/dirac-institute/kbmod.git /opt/kbmod \
    && cd /opt/kbmod && git checkout ${KBMOD_REF} && git submodule update --init --recursive \
    && sed -i "s/CUDA_ARCHITECTURES \"all\"/CUDA_ARCHITECTURES \"${CUDA_ARCH}\"/" /opt/kbmod/CMakeLists.txt \
    && pip install $PIP_LOCKS "/opt/kbmod[analysis]"

# KBMOD allows torch <= 2.7.1, and that version's default (CUDA 12.6) build has no code for RTX 50 cards (sm_120:
# "no kernel image is available"). For those cards swap in the same torch version built with CUDA 12.8
# (not from the lock: the cu128 build needs other nvidia-* helper packages).
RUN if [ "${CUDA_ARCH}" -ge 100 ]; then \
      pip install "torch==2.7.1+cu128" "torchvision==0.22.1+cu128" --extra-index-url https://download.pytorch.org/whl/cu128 \
      && python -c "import torch; a = torch._C._cuda_getArchFlags(); print(a); assert 'sm_120' in a"; \
    fi

# Astro + notebook tooling
RUN pip install $PIP_LOCKS astropy astroquery sep jupyterlab

# Official IAU ADES tools (valsubmit etc.): check PSV/XML files against the MPC's schema before submitting
RUN pip install $PIP_LOCKS iau-ades

# Find_Orb from the build stage above (`fo` copies its data files to ~/.find_orb on first use)
COPY --from=findorb /opt/findorb /opt/findorb
RUN apt-get update && apt-get install -y --no-install-recommends libncursesw6 && rm -rf /var/lib/apt/lists/*
ENV PATH=/opt/findorb/bin:$PATH

# Run as a non-root user matching the host UID so files in mounted volumes stay yours
RUN (getent group ${GID} || groupadd -g ${GID} astro) \
    && (id -u ${UID} >/dev/null 2>&1 && usermod -l astro -d /home/astro -m $(id -nu ${UID}) || useradd -m -u ${UID} -g ${GID} astro) \
    && mkdir -p /work /data && chown ${UID}:${GID} /work /data
ARG VERSION=dev
LABEL org.opencontainers.image.title="asteroid-hunt worker" org.opencontainers.image.version="${VERSION}"
ENV ASTEROID_HUNT_VERSION=${VERSION}
USER ${UID}:${GID}
WORKDIR /work

EXPOSE 8888
CMD ["jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser", "--notebook-dir=/work"]
