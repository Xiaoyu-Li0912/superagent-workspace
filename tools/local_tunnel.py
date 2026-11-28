"""Local CONNECT tunnel so WSL can reach the campus API without root.

Why this exists
---------------
The school API `aigc-api.hkust-gz.edu.cn` resolves only on the campus DNS
(10.121.10.250 via 10.90.63.2/10.90.63.3). This WSL distro points at public DNS
(223.5.5.5 / 1.1.1.1) and /etc/hosts is root-owned, so name resolution fails and
every model call raises URLError.

This tunnel is an ENVIRONMENT workaround only — no application code changes:
  * listens on 127.0.0.1:8899
  * for CONNECT <campus-host>:443 it dials the fixed campus IP
  * every other host uses normal DNS, so GitHub / Stack Exchange keep working

The permanent fix is one root command on the host:
    sudo sh -c 'echo "10.121.10.250 aigc-api.hkust-gz.edu.cn" >> /etc/hosts'

Usage:
    python local_tunnel.py &   # then export https_proxy=http://127.0.0.1:8899
"""
import select
import socket
import socketserver
import sys

LISTEN = ("127.0.0.1", 8899)
OVERRIDE = {"aigc-api.hkust-gz.edu.cn": "10.121.10.250"}


class Tunnel(socketserver.BaseRequestHandler):
    def handle(self):
        head = b""
        self.request.settimeout(30)
        try:
            while b"\r\n\r\n" not in head and len(head) < 8192:
                chunk = self.request.recv(2048)
                if not chunk:
                    return
                head += chunk
                if b"\r\n\r\n" in head:
                    break
        except OSError:
            return

        first = head.split(b"\r\n", 1)[0].decode("latin-1", "replace")
        if not first.upper().startswith("CONNECT "):
            self.request.sendall(b"HTTP/1.1 405 Method Not Allowed\r\n\r\n")
            return
        try:
            target = first.split()[1]
            host, _, port = target.rpartition(":")
            port = int(port or 443)
        except Exception:
            self.request.sendall(b"HTTP/1.1 400 Bad Request\r\n\r\n")
            return

        address = OVERRIDE.get(host)
        try:
            upstream = socket.create_connection(
                (address, port) if address else (host, port), timeout=30)
        except Exception as error:
            sys.stderr.write(f"[tunnel] dial {host}:{port} failed: {error}\n")
            self.request.sendall(b"HTTP/1.1 502 Bad Gateway\r\n\r\n")
            return

        self.request.sendall(b"HTTP/1.1 200 Connection Established\r\n\r\n")
        socks = [self.request, upstream]
        try:
            while True:
                readable, _, _ = select.select(socks, [], [], 120)
                if not readable:
                    break
                for sock in readable:
                    data = sock.recv(65536)
                    if not data:
                        return
                    (upstream if sock is self.request else self.request).sendall(data)
        except OSError:
            return
        finally:
            upstream.close()


class Server(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


if __name__ == "__main__":
    with Server(LISTEN, Tunnel) as server:
        sys.stderr.write(f"[tunnel] listening on {LISTEN[0]}:{LISTEN[1]}\n")
        server.serve_forever()
