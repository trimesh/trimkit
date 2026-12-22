# The toolchain behind every `uv run scripts` command but `lock` and `wheel`,
# so they run identically on any machine and in CI. Built by
# `uv run scripts image` (and automatically by those commands) from the
# repository root, see Dockerfile.dockerignore: every input is pinned by digest,
# snapshot date or the hash-locked uv.lock.
FROM debian:trixie@sha256:9c6e381421d0f48d1b8133e573f33c185ee16cbf505eda9c4a8a4791b25ea8a6

# clang (every build's compiler) with lld (its linker), its llvm tools,
# sanitizer and libFuzzer runtimes, analyzers, the Vulkan loader with Mesa's
# CPU device (lavapipe, which runs the GPU ray path in the gate) and glslang
# (which `generate` compiles the shader with), git (every command reads the
# files git tracks, never untracked ones), the 32-bit C and C++ libraries
# (`fuzz` replays the header-only harnesses as 32-bit programs, where size_t
# is 32 bits as on the x86 Windows wheel), and what CPython needs to build,
# from the Debian archive as it was on the day the base image was built, read
# from the snapshot date the image records: moving the image's digest moves
# its packages with it. Plain http, as the base image has no CA certificates:
# apt verifies every index against the archive keyring, and snapshots' Release
# files have expired
RUN snapshot="$(sed -n 's|^# http://snapshot.debian.org/archive/debian/\([0-9TZ]*\)$|\1|p' \
        /etc/apt/sources.list.d/debian.sources | head -n 1)" \
    && test -n "$snapshot" \
    && sed -i "s|^URIs: http://deb.debian.org/\(.*\)$|URIs: http://snapshot.debian.org/archive/\1/$snapshot|" \
        /etc/apt/sources.list.d/debian.sources \
    && apt-get -o Acquire::Check-Valid-Until=false update \
    && apt-get install -y --no-install-recommends \
        ca-certificates curl git make pkg-config \
        clang clang-format clang-tidy lld llvm libclang-rt-dev cppcheck \
        libc6-dev-i386 lib32gcc-14-dev lib32stdc++-14-dev \
        python3 zlib1g-dev libffi-dev liblzma-dev libbz2-dev \
        libvulkan1 mesa-vulkan-drivers glslang-tools \
    && rm -rf /var/lib/apt/lists/*

# wasi-sdk (clang for WebAssembly) and wabt (its wasm2c), which only `guest`
# runs: they turn the sandbox's guest (src/sandbox/sandbox.hpp) into the C in
# src/sandbox/generated/, which git doesn't hold and every build compiles
# without them. Each
# release by its sha256, for the machine the image is built on
RUN case "$(uname -m)" in \
        x86_64) sdk=x86_64-linux; sdk_sha=b761e3a0721dbae9c09a0059e5fdb2bf917d1b4a8a7b430fb3b5aafb0984b2c4; \
                wabt=linux-x64; wabt_sha=84895407a6bbb80e918f33b16b2fb2206021c150b6bc9ff6f761263a745ab131 ;; \
        aarch64) sdk=arm64-linux; sdk_sha=f7e243dff54d60bcc576e94d6166b69f410f2500ae4a9ceef34315be10e77971; \
                 wabt=linux-arm64; wabt_sha=a7632c1cc66f70886441842ecf5a2ffa91a98c79e026059458451234ad013ea8 ;; \
        *) echo "no wasi-sdk or wabt release for $(uname -m)"; exit 1 ;; \
    esac \
    && curl -fsSL -o /tmp/sdk.tar.gz \
        "https://github.com/WebAssembly/wasi-sdk/releases/download/wasi-sdk-34/wasi-sdk-34.0-$sdk.tar.gz" \
    && curl -fsSL -o /tmp/wabt.tar.gz \
        "https://github.com/WebAssembly/wabt/releases/download/1.0.42/wabt-1.0.42-$wabt.tar.gz" \
    && printf '%s  %s\n' "$sdk_sha" /tmp/sdk.tar.gz "$wabt_sha" /tmp/wabt.tar.gz | sha256sum -c \
    && mkdir -p /opt/wasi-sdk /opt/wabt \
    && tar -xzf /tmp/sdk.tar.gz -C /opt/wasi-sdk --strip-components=1 \
    && tar -xzf /tmp/wabt.tar.gz -C /opt/wabt --strip-components=1 \
    && rm /tmp/sdk.tar.gz /tmp/wabt.tar.gz

# Rust's standalone release (rustc, cargo, the standard library, clippy and
# rustfmt), which only `crate` runs: it builds and tests the Rust crate. Not
# Debian's rustc, which is older than nalgebra, whose types the crate's API
# takes, requires. By its sha256, for the machine the image is built on;
# cargo's downloads go under the writable build/docker
RUN case "$(uname -m)" in \
        x86_64) rust_sha=24ba1338a2d35c5a3247936546429e163fa674d726102af18bdf624582c57aea ;; \
        aarch64) rust_sha=f00ba576645cef658e1deed96fab8f707958e9d58808b16343448b5d1c4f7407 ;; \
        *) echo "no Rust release for $(uname -m)"; exit 1 ;; \
    esac \
    && rust="rust-1.98.1-$(uname -m)-unknown-linux-gnu" \
    && curl -fsSL -o /tmp/rust.tar.gz "https://static.rust-lang.org/dist/$rust.tar.gz" \
    && printf '%s  %s\n' "$rust_sha" /tmp/rust.tar.gz | sha256sum -c \
    && tar -xzf /tmp/rust.tar.gz -C /tmp \
    && "/tmp/$rust/install.sh" --prefix=/opt/rust --disable-ldconfig \
        --components="rustc,cargo,rust-std-$(uname -m)-unknown-linux-gnu,clippy-preview,rustfmt-preview" \
    && rm -rf /tmp/rust.tar.gz "/tmp/$rust"
ENV PATH=/opt/rust/bin:$PATH CARGO_HOME=/src/build/docker/cargo

COPY --from=ghcr.io/astral-sh/uv:0.13.7@sha256:96f40d3904aad8d0bd010539001d36c8e2188b981e1334471a90c4a1d93bb490 \
    /uv /uvx /usr/local/bin/

# uv's own state lives in the image, and builds run as the caller's uid with
# the repository mounted at /src, so caches go under the writable build/docker.
# A config file and Python 3.12 on PATH rather than UV_* variables, so the
# image's uv behaves the same however a command is started in it
ENV HOME=/tmp
RUN export UV_CACHE_DIR=/tmp/uv-cache UV_PYTHON_INSTALL_DIR=/opt/uv-python \
    && uv python install --no-bin 3.12 3.15t \
    && ln -s "$(uv python find --managed-python 3.12)" /usr/local/bin/python3.12 \
    && ln -s "$(uv python find --managed-python 3.15t)" /usr/local/bin/python3.15t \
    && rm -rf /tmp/uv-cache && chmod -R a+rX /opt/uv-python \
    && mkdir -p /etc/uv && printf '%s\n' \
        'cache-dir = "/src/build/docker/uv-cache"' \
        'python-downloads = "never"' > /etc/uv/uv.toml

# last, so editing pyproject.toml only re-runs this cheap layer
# ruff and zizmor at the versions and hashes in uv.lock's `lint` group
COPY pyproject.toml uv.lock /opt/tools-project/
RUN cd /opt/tools-project \
    && UV_CACHE_DIR=/tmp/uv-cache UV_PROJECT_ENVIRONMENT=/opt/tools \
       uv sync --frozen --no-install-project --no-default-groups --only-group lint --python 3.12 \
    && rm -rf /tmp/uv-cache \
    && ln -s /opt/tools/bin/ruff /opt/tools/bin/zizmor /usr/local/bin/

WORKDIR /src
