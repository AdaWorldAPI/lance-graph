"""What PostgreSQL clients send: on connect, for one simple query and for one
query with a parameter (EXO-672).

A relay stands between each client and a real server, forwards every byte and
writes down the client's messages. The result is the list a server of ours
would have to answer before that client shows a row.

    PGHOST=<socket dir> PGUSER=<user> PGDATABASE=postgres python clients.py

Needs psql, psycopg, asyncpg and pg8000. The server must accept the user
without a password. One JSON object on stdout.
"""

import asyncio
import json
import os
import socket
import struct
import subprocess
import sys
import threading

NAMES = {
    "Q": "Query",
    "P": "Parse",
    "B": "Bind",
    "D": "Describe",
    "E": "Execute",
    "S": "Sync",
    "H": "Flush",
    "C": "Close",
    "X": "Terminate",
    "p": "PasswordMessage",
}
SPECIAL = {80877103: "SSLRequest", 80877104: "GSSENCRequest", 80877102: "CancelRequest"}


def read(sock, n):
    data = b""
    while len(data) < n:
        got = sock.recv(n - len(data))
        if not got:
            raise EOFError
        data += got
    return data


def hang_up(sock):
    """`close` alone leaves the line open while the other thread reads."""
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass


def text(body):
    return body.split(b"\0", 1)[0].decode()


def said(kind, body):
    """One client message, as the ledger spells it."""
    if kind == "Q":
        return f"Query {text(body)}"
    if kind == "P":
        name, rest = body.split(b"\0", 1)
        sql, rest = rest.split(b"\0", 1)
        types = struct.unpack(f"!{struct.unpack('!H', rest[:2])[0]}I", rest[2:])
        named = " named" if name else ""
        return f"Parse{named} types={list(types)} {sql.decode()}"
    if kind == "B":
        _, _, rest = body.split(b"\0", 2)
        n = struct.unpack("!H", rest[:2])[0]
        given = struct.unpack(f"!{n}H", rest[2 : 2 + 2 * n])
        rest = rest[2 + 2 * n :]
        (count,), rest = struct.unpack("!H", rest[:2]), rest[2:]
        for _ in range(count):
            (size,) = struct.unpack("!i", rest[:4])
            rest = rest[4 + max(size, 0) :]
        n = struct.unpack("!H", rest[:2])[0]
        asked = struct.unpack(f"!{n}H", rest[2 : 2 + 2 * n])
        return f"Bind parameters={list(given)} results={list(asked)}"
    if kind in "DC":
        return f"{NAMES[kind]} {'statement' if body[:1] == b'S' else 'portal'}"
    return NAMES.get(kind, kind)


class Relay:
    """Forwards one port to the server; `log` holds what clients sent."""

    def __init__(self, server):
        self.server, self.log, self.lines = server, [], []
        self.sock = socket.create_server(("127.0.0.1", 0))
        self.port = self.sock.getsockname()[1]
        threading.Thread(target=self.serve, daemon=True).start()

    def serve(self):
        while True:
            client, _ = self.sock.accept()
            server = socket.socket(socket.AF_UNIX)
            server.connect(self.server)
            line = threading.Thread(target=self.up, args=(client, server), daemon=True)
            self.lines.append(line)
            line.start()
            threading.Thread(target=self.down, args=(server, client), daemon=True).start()

    def up(self, client, server):
        try:
            while True:  # start-up: no type byte
                size = read(client, 4)
                body = read(client, struct.unpack("!I", size)[0] - 4)
                (code,) = struct.unpack("!I", body[:4])
                if code in SPECIAL:
                    self.log.append(SPECIAL[code])
                else:
                    keys = body[4:].rstrip(b"\0").split(b"\0")[::2]
                    keys = sorted(k.decode() for k in keys)
                    self.log.append(f"Startup {code >> 16}.{code & 0xFFFF} {' '.join(keys)}")
                server.sendall(size + body)
                if code not in SPECIAL:
                    break
            while True:
                kind, size = read(client, 1), read(client, 4)
                body = read(client, struct.unpack("!I", size)[0] - 4)
                server.sendall(kind + size + body)
                self.log.append(said(kind.decode(), body))
        except (EOFError, OSError):
            pass
        finally:
            hang_up(server)

    @staticmethod
    def down(server, client):
        try:
            while data := server.recv(65536):
                client.sendall(data)
        except OSError:
            pass
        hang_up(client)


PLAIN = "SELECT count(*) FROM t WHERE ip = 'ip-1'"


def psql(port, user, db):
    base = ["psql", "-X", "-At", "-h", "127.0.0.1", "-p", str(port), "-U", user, db]
    out = subprocess.run([*base, "-c", PLAIN], capture_output=True, text=True, check=True)
    subprocess.run(
        base,
        input="SELECT count(*) FROM t WHERE ip = $1 \\bind ip-1 \\g\n\\d t\n",
        capture_output=True,
        text=True,
        check=True,
    )
    return int(out.stdout)


def psycopg(port, user, db):
    import psycopg

    # Leaving the block commits and closes.
    with psycopg.connect(host="127.0.0.1", port=port, user=user, dbname=db) as con:
        n = con.execute(PLAIN).fetchone()[0]
        con.execute("SELECT count(*) FROM t WHERE ip = %s", ["ip-1"]).fetchone()
        return n


def asyncpg(port, user, db):
    import asyncpg

    async def run():
        con = await asyncpg.connect(host="127.0.0.1", port=port, user=user, database=db)
        n = await con.fetchval(PLAIN)
        await con.fetchval("SELECT count(*) FROM t WHERE ip = $1", "ip-1")
        await con.close()
        return n

    return asyncio.run(run())


def pg8000(port, user, db):
    import pg8000.native

    con = pg8000.native.Connection(user, host="127.0.0.1", port=port, database=db)
    n = con.run(PLAIN)[0][0]
    con.run("SELECT count(*) FROM t WHERE ip = :ip", ip="ip-1")
    con.close()
    return n


def main():
    user, db = os.environ["PGUSER"], os.environ["PGDATABASE"]
    server = f"{os.environ['PGHOST']}/.s.PGSQL.{os.environ.get('PGPORT', '5432')}"
    setup = ["psql", "-X", "-q", "-v", "ON_ERROR_STOP=1", "-c"]
    subprocess.run(
        [*setup, "CREATE TABLE t (id int, ip text); INSERT INTO t VALUES (1, 'ip-1'), (2, NULL)"],
        check=True,
    )
    result = {}
    try:
        for client in (psql, psycopg, asyncpg, pg8000):
            relay = Relay(server)
            if client(relay.port, user, db) != 1:
                sys.exit(f"{client.__name__} did not get its answer")
            for line in relay.lines:
                line.join(5)
            result[client.__name__] = list(relay.log)
    finally:
        subprocess.run([*setup, "DROP TABLE t"], check=True)
    json.dump(result, sys.stdout, indent=1, ensure_ascii=False)
    print()


if __name__ == "__main__":
    main()
