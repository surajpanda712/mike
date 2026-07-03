import json
import os
import sys
from urllib.parse import urlparse

import requests

# Same URL as in the browser. If this hostname only resolves on VPN, connect VPN first.
HOST = os.environ.get("RANCHER_HOST", "https://rancher.realpage.com").rstrip("/")

ACCESS_KEY = "token-ht7z8"
SECRET_KEY = "bvh8bqbnzhlt582skrswnq8vd79mn8471676wm42xhzwbmrrr1888w"
CLUSTER_ID = "c-xks78"

BASE = f"{HOST}/k8s/clusters/{CLUSTER_ID}"
NODES = f"{BASE}/api/v1/nodes"
NS = f"{BASE}/api/v1/namespaces"


def get(url):
    ak, sk = ACCESS_KEY.strip(), SECRET_KEY.strip()
    s = requests.Session()
    s.headers["Authorization"] = f"Bearer {ak}:{sk}"
    r = s.get(url, timeout=60)
    if r.status_code == 200:
        return s, r

    s = requests.Session()
    s.auth = (ak, sk)
    r = s.get(url, timeout=60)
    return s, r


def gather_events(session):
    out = []
    r = session.get(NS, timeout=60)
    if r.status_code != 200:
        return out
    for ns in r.json().get("items", []):
        name = ns["metadata"]["name"]
        er = session.get(f"{BASE}/api/v1/namespaces/{name}/events", timeout=60)
        if er.status_code != 200:
            continue
        for ev in er.json().get("items", []):
            ev["_namespace"] = name
            out.append(ev)
    return out


def dump_events(events, n=50):
    events = sorted(
        events,
        key=lambda e: e.get("lastTimestamp") or e.get("firstTimestamp") or "",
        reverse=True,
    )[:n]
    print(f"\n--- {len(events)} recent events ---\n")
    for ev in events:
        o = ev.get("involvedObject", {})
        line = f"[{ev.get('_namespace')}] {ev.get('type')} {ev.get('reason')} {o.get('kind')}/{o.get('name')}"
        print(line)
        m = ev.get("message") or ""
        if m:
            print("   ", m.replace("\n", " "))
        print()


def main():
    try:
        sess, nr = get(NODES)

        if nr.status_code == 200:
            items = nr.json().get("items", [])
            print(len(items), "nodes")
            for node in items:
                print(json.dumps(node, indent=2)[:2000])
        else:
            print("no nodes, trying events…", file=sys.stderr)

        evs = gather_events(sess)
        if evs and nr.status_code == 200:
            print("\n--- events ---\n")
        if evs:
            dump_events(evs)

        if nr.status_code != 200 and not evs:
            print(nr.text[:1500])
            body = nr.text
            if "system:unauthenticated" in body:
                print(
                    "\nRancher is not accepting this key on the cluster URL (shows as "
                    "unauthenticated). Usually: wrong secret, typo, or key deleted. "
                    "Create a new key scoped to this cluster and update ACCESS_KEY / SECRET_KEY.",
                    file=sys.stderr,
                )
            else:
                print(
                    f"\n403 on cluster — scope in Rancher must be {CLUSTER_ID} for this token.",
                    file=sys.stderr,
                )
            sys.exit(1)

    except requests.exceptions.ConnectionError as e:
        host = urlparse(HOST).netloc or HOST.replace("https://", "").replace("http://", "")
        if "Failed to resolve" in str(e) or "getaddrinfo" in str(e).lower():
            print(
                f"DNS can't resolve {host!r}. Usually: turn on corporate VPN, "
                "or set the exact browser URL, e.g.\n"
                f'  export RANCHER_HOST="https://rancher.realpage.com"\n'
                f"(use whatever host works in Chrome when Rancher loads).",
                file=sys.stderr,
            )
        else:
            print(f"Can't reach {host}: {e}", file=sys.stderr)
        sys.exit(1)
    except requests.exceptions.Timeout:
        print("request timed out — vpn or firewall?", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
