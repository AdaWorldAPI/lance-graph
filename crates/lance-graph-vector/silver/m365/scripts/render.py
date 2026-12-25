"""Fill the ${NAME} settings of the Vector configurations and write them to a directory.
Usage: python3 -I render.py <out-dir> <settings.json> <config.yaml>...

Vector does not read environment variables in a configuration unless told to. Settings are checked here because the
tenant and the organization end up inside VRL text. Credentials are not settings: Vector reads them from M365_SECRETS.
"""
import json, os, re, sys
out, settings, files = sys.argv[1], json.load(open(sys.argv[2])), sys.argv[3:]
RULE = {
    "M365_TENANT": r"[a-z][a-z0-9_]{0,31}",
    "M365_ORG": r"[0-9a-fA-F]{8}(-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}",
    "O2_URL": r"https?://[A-Za-z0-9.:\-/_]+",
    "M365_DIR": r"/[^\"\\\n$]+", "M365_OUT": r"/[^\"\\\n$]+", "M365_SECRETS": r"/[^\"\\\n$]+",
    "M365_OTLP_GRPC": r"[0-9.]+:[0-9]+", "M365_OTLP_HTTP": r"[0-9.]+:[0-9]+", "M365_DATADOG": r"[0-9.]+:[0-9]+",
    "M365_PULL_EVERY_SECS": r"[0-9]+", "M365_PULL_TIMEOUT_SECS": r"[0-9]+", "M365_PULL_WINDOW_SECS": r"[0-9]+",
    "M365_PULL_SIZE": r"[1-9][0-9]*",
}
def value(m):
    k = m.group(1)
    if k not in RULE or k not in settings: sys.exit(f"no setting {k}")
    v = str(settings[k])
    if not re.fullmatch(RULE[k], v): sys.exit(f"bad setting {k}: {v!r}")
    return v
for f in files:
    s = re.sub(r"\$\{([A-Z0-9_]+)\}", value, open(f, encoding="utf-8").read())
    open(os.path.join(out, os.path.basename(f)), "w", encoding="utf-8").write(s)
