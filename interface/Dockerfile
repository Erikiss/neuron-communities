# Neuron Communities Interface: web page, REST API (/docs) and MCP endpoint (/mcp) in one container.
#
#   docker compose up -d                                   (from this directory; see docker-compose.yml)
#   docker build -t neuron-communities-interface .
#   docker run -d -p 127.0.0.1:8000:8000 -v nc-data:/data neuron-communities-interface
#
# The mirror of the release lives in the volume /data.  Unofficial: the data belongs to Goodfire AI;
# a server that other people can reach re-distributes it - ask Goodfire first (see README).
#
# A local release (built with `communities local build` from a run of the pipeline) instead:
#
#   docker run -d -p 127.0.0.1:8001:8000 -v /path/to/release:/release:ro -v nc-local-data:/data \
#       -e NC_LOCAL_RELEASE=/release neuron-communities-interface
#
# (or `docker compose --profile local up -d local`).  The release stays read-only; /data then keeps
# only the search index.  Restart the container after `communities local build --force`.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    NC_DATA_DIR=/data

# Host names.  The server answers only to names it knows: a defence against DNS rebinding, where a
# web page points a domain of its own at this server so that the browser talks to it.  localhost,
# 127.0.0.1 and ::1 are always known; that covers the published port on this computer
# (http://localhost:8000).  Containers on the same machine - hive agents - reach the server as
# host.docker.internal, so that name is known as well.  It adds no exposure: a rebinding page makes
# the browser send its own domain as the host name, never this one.  Add the names you use, comma
# separated (docker run -e NC_ALLOWED_HOSTS=host.docker.internal,communities.internal ...), and set
# NC_API_KEYS as soon as anything but this machine can reach the port.
ENV NC_ALLOWED_HOSTS=host.docker.internal

# Inside the container the server listens on 0.0.0.0, but who reaches it is decided by the port
# mapping (docker-compose.yml publishes 127.0.0.1:8000 unless NC_BIND says otherwise).  This flag
# turns the warning `serve` prints for 0.0.0.0 without NC_API_KEYS into a short note saying so; set
# NC_API_KEYS as soon as the port is published beyond 127.0.0.1.
ENV NC_IN_CONTAINER=1

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install ".[mcp]"

# An unprivileged user (uid and gid 10001) owns the data volume; the code stays read-only to it.
RUN groupadd --gid 10001 communities \
    && useradd --uid 10001 --gid 10001 --create-home --shell /usr/sbin/nologin communities \
    && mkdir -p /data \
    && chown 10001:10001 /data
USER 10001:10001
VOLUME ["/data"]
EXPOSE 8000

# /healthz needs neither a key nor a known host name.  No proxy: the check talks to this container.
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD ["python", "-c", "import sys, urllib.request as u; r = u.build_opener(u.ProxyHandler({})).open('http://127.0.0.1:8000/healthz', timeout=4); sys.exit(r.status != 200)"]

CMD ["nc-interface", "serve", "--host", "0.0.0.0", "--port", "8000"]
