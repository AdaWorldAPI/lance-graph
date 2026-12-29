"""A local OpenObserve and Vector for the check scripts: started on 127.0.0.1 with a fresh password, stopped at the end."""
import base64, collections, json, os, secrets, signal, socket, subprocess, sys, time, urllib.request
M = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def port():
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); return s.getsockname()[1]
def stop(p):
    if p.poll() is None: p.send_signal(signal.SIGINT)
    try: p.wait(15)
    except subprocess.TimeoutExpired: p.kill(); p.wait()
def until(what, f, secs=40):
    end = time.time() + secs
    while time.time() < end:
        try:
            if f(): return
        except (OSError, KeyError, IndexError): pass
        time.sleep(0.2)
    raise SystemExit(f"timed out: {what}")
def listening(addr):
    h, p = addr.split(":"); socket.create_connection((h, int(p)), 1).close(); return True
def rows(path): return [json.loads(l) for l in open(path, encoding="utf-8")] if os.path.exists(path) else []
def bag(rs): return collections.Counter(json.dumps(r, sort_keys=True) for r in rs)
def post(url, body, headers, timeout=20):
    with urllib.request.urlopen(urllib.request.Request(url, body, headers), timeout=timeout) as r: return r.status
def datadog(es):
    """Envelopes as the Datadog Agent sends log lines."""
    out = []
    for e in es:
        _, _, _, prof, name = e["file"].split("/")
        out.append({"message": e["message"], "status": "info", "timestamp": int(time.time() * 1000), "hostname": "h", "service": "m365",
                    "ddsource": "m365", "ddtags": f"env:lab,filename:{name},m365_profile:{prof}"})
    return json.dumps(out).encode()

class Lab:
    def __init__(self, vector, openobserve, out):
        self.vec, self.o2, self.out, self.procs, self.fails = vector, openobserve, out, [], []
        os.makedirs(out); self.secrets = f"{out}/secrets"; os.makedirs(self.secrets, mode=0o700)
        self.user, self.password = "lab@example.invalid", secrets.token_urlsafe(18) + "Aa1!"
        # Vector reads both from its secret directory. The names there are links to in-memory files that only Vector
        # inherits (Linux), so the password is never written to disk.
        self.fds = []
        for n, v in (("user", self.user), ("password", self.password)):
            fd = os.memfd_create(n); os.write(fd, v.encode()); self.fds.append(fd); os.symlink(f"/proc/self/fd/{fd}", f"{self.secrets}/{n}")
        self.port = port(); self.url = f"http://127.0.0.1:{self.port}"
        self.auth = {"Authorization": "Basic " + base64.b64encode(f"{self.user}:{self.password}".encode()).decode(), "Content-Type": "application/json"}
    def spawn(self, cmd, log, **kw):
        p = subprocess.Popen(cmd, stdout=open(log, "wb"), stderr=subprocess.STDOUT, **kw); self.procs.append(p); return p
    def openobserve(self, **env):
        p = self.spawn([self.o2], f"{self.out}/o2.log", cwd=self.out, env=dict(
            os.environ, ZO_ROOT_USER_EMAIL=self.user, ZO_ROOT_USER_PASSWORD=self.password, ZO_DATA_DIR=f"{self.out}/o2/", ZO_LOCAL_MODE="true",
            ZO_HTTP_ADDR="127.0.0.1", ZO_GRPC_ADDR="127.0.0.1", ZO_HTTP_PORT=str(self.port), ZO_GRPC_PORT=str(port()),
            ZO_TELEMETRY="false", ZO_MMDB_DISABLE_DOWNLOAD="true", ZO_USAGE_REPORTING_ENABLED="false", **env))
        until("OpenObserve healthy", lambda: urllib.request.urlopen(f"{self.url}/healthz", timeout=1).status == 200, 60)
        return p
    def configure(self, name, tenant, org, files, **over):
        d = f"{self.out}/{name}"; os.makedirs(f"{d}/vector-data"); os.makedirs(f"{d}/conf")
        s = {"M365_TENANT": tenant, "M365_ORG": org, "O2_URL": self.url, "M365_DIR": M, "M365_OUT": d, "M365_SECRETS": self.secrets,
             "M365_OTLP_GRPC": f"127.0.0.1:{port()}", "M365_OTLP_HTTP": f"127.0.0.1:{port()}", "M365_DATADOG": f"127.0.0.1:{port()}",
             "M365_PULL_EVERY_SECS": 1, "M365_PULL_TIMEOUT_SECS": 1, "M365_PULL_WINDOW_SECS": 600, "M365_PULL_SIZE": 500, **over}
        with open(f"{d}/settings.json", "w") as f: json.dump(s, f)
        subprocess.run([sys.executable, "-I", f"{M}/scripts/render.py", f"{d}/conf", f"{d}/settings.json", *[f"{M}/vector/{f}" for f in files]], check=True)
        return d, s
    def vector(self, d): return self.spawn([self.vec, *sum((["--config", f"{d}/conf/{f}"] for f in sorted(os.listdir(f"{d}/conf"))), [])], f"{d}/vector.log", pass_fds=self.fds)
    def check(self, name, ok, note=""):
        print(("ok   " if ok else "FAIL ") + name + (f"  ({note})" if note else ""), flush=True)
        if not ok: self.fails.append(name)
    def close(self):
        for p in self.procs:
            if p.poll() is None: p.kill()
    def finish(self, verdict):
        files = [f"{d}/{f}" for d, _, fs in os.walk(self.out) for f in fs if not os.path.islink(f"{d}/{f}")]
        held = [f for f in files if self.password.encode() in open(f, "rb").read()]
        self.check("the password is in no file of this run", not held, ", ".join(held) or f"{len(files)} files read")
        print("FAILED: " + ", ".join(self.fails) if self.fails else verdict); sys.exit(bool(self.fails))
