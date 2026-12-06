"""Seed the ShopFlow corpus into Jira Cloud (project KAN) and Confluence (space SF).

One-off setup tool written by the coach (2026-12-04), not part of the app.

Usage (from knowledge/seed/):
  python3 seed_atlassian.py inspect        # read-only: project, issue types, link types, spaces
  python3 seed_atlassian.py jira           # create/update issues (idempotent via seed-* labels)
  python3 seed_atlassian.py confluence     # create/update pages (idempotent via title)
  python3 seed_atlassian.py record-jira    # save the real search/jql response as offline fixtures
  python3 seed_atlassian.py record-confluence  # save the real v2 pages (+labels) as offline fixtures

Credentials: ~/.config/atlassian/credentials with ATLASSIAN_EMAIL=... and ATLASSIAN_API_TOKEN=...
Never prints the token.
"""
from __future__ import annotations

import base64
import copy
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

SITE = "https://adarshashetty.atlassian.net"
PROJECT = "KAN"
SPACE_KEY = "SF"
SPACE_NAME = "ShopFlow Engineering"
KNOWLEDGE = Path(__file__).resolve().parent.parent  # knowledge/
SEED_JIRA = KNOWLEDGE / "seed" / "jira-issues.json"
SEED_CONFLUENCE = KNOWLEDGE / "seed" / "confluence"
KEY_MAP = KNOWLEDGE / "seed" / "jira-key-map.json"
PAGE_MAP = KNOWLEDGE / "seed" / "confluence-page-map.json"
SEED_LABEL = "shopflow-seed"


def creds() -> str:
    path = Path.home() / ".config" / "atlassian" / "credentials"
    values = dict(
        line.split("=", 1) for line in path.read_text().splitlines() if "=" in line and not line.startswith("#")
    )
    raw = f"{values['ATLASSIAN_EMAIL'].strip()}:{values['ATLASSIAN_API_TOKEN'].strip()}"
    return "Basic " + base64.b64encode(raw.encode()).decode()


AUTH = None


def call(method: str, path: str, body=None, ok=(200, 201, 204)):
    global AUTH
    AUTH = AUTH or creds()
    data = json.dumps(body).encode() if body is not None else None
    for attempt in range(6):
        req = urllib.request.Request(SITE + path, data=data, method=method)
        req.add_header("Authorization", AUTH)
        req.add_header("Accept", "application/json")
        if data is not None:
            req.add_header("Content-Type", "application/json")
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                text = resp.read().decode()
                return json.loads(text) if text else None
        except urllib.error.HTTPError as exc:
            if exc.code == 429 or exc.code >= 500:
                wait = int(exc.headers.get("Retry-After", 2 ** attempt))
                time.sleep(min(wait, 30))
                continue
            detail = exc.read().decode()[:800]
            raise SystemExit(f"{method} {path} -> {exc.code}: {detail}") from None
        except (TimeoutError, urllib.error.URLError) as exc:
            # A timed-out POST may have succeeded: re-running the script is idempotent, so stop.
            if method == "POST":
                raise SystemExit(f"{method} {path}: {exc}; re-run the script") from None
            time.sleep(2 ** attempt)
    raise SystemExit(f"{method} {path}: gave up after retries")


# ------------------------------------------------------------------ inspect
def inspect() -> None:
    me = call("GET", "/rest/api/3/myself")
    print("user:", me["displayName"])
    proj = call("GET", f"/rest/api/3/project/{PROJECT}")
    print("project:", proj["key"], proj["name"], "style:", proj.get("style"), "simplified:", proj.get("simplified"))
    types = call("GET", f"/rest/api/3/issue/createmeta/{PROJECT}/issuetypes")
    print("issue types:", [(t["id"], t["name"]) for t in types.get("issueTypes", types.get("values", []))])
    print("link types:", [t["name"] for t in call("GET", "/rest/api/3/issueLinkType")["issueLinkTypes"]])
    found = call("POST", "/rest/api/3/search/jql", {"jql": f"project = {PROJECT}", "fields": ["summary"], "maxResults": 100})
    print("existing issues:", [(i["key"], i["fields"]["summary"]) for i in found["issues"]])
    spaces = call("GET", "/wiki/api/v2/spaces?limit=50")
    print("spaces:", [(s["key"], s["name"], s["type"]) for s in spaces["results"]])


# ------------------------------------------------------------------ jira
def issue_types() -> dict[str, dict]:
    meta = call("GET", f"/rest/api/3/issue/createmeta/{PROJECT}/issuetypes")
    return {t["name"]: t for t in meta.get("issueTypes", meta.get("values", []))}


def allowed_fields(type_id: str) -> set[str]:
    meta = call("GET", f"/rest/api/3/issue/createmeta/{PROJECT}/issuetypes/{type_id}?maxResults=200")
    return {f["fieldId"] for f in meta.get("fields", meta.get("values", []))}


def rewrite_keys(node, key_map: dict[str, str]):
    """Replace SHOP-n references in ADF text nodes (deep copy)."""
    node = copy.deepcopy(node)

    def walk(n):
        if isinstance(n, dict):
            if n.get("type") == "text":
                n["text"] = re.sub(r"\bSHOP-\d+\b", lambda m: key_map.get(m.group(0), m.group(0)), n["text"])
            for v in n.values():
                walk(v)
        elif isinstance(n, list):
            for v in n:
                walk(v)

    walk(node)
    return node


def label_safe(text: str) -> str:
    return re.sub(r"\s+", "-", text.strip())


def build_description(f: dict, key_map: dict[str, str]) -> dict:
    """Description + acceptance criteria + traceability section, in ADF."""
    content = list(f["description"]["content"])
    if f.get("customfield_10101"):
        content.append({"type": "heading", "attrs": {"level": 3}, "content": [{"type": "text", "text": "Acceptance criteria"}]})
        content.extend(f["customfield_10101"]["content"])
    trace = []
    if f.get("customfield_10100"):
        trace.append("Requirement IDs: " + ", ".join(f["customfield_10100"]))
    if f.get("customfield_10102"):
        trace.append("Test tags: " + ", ".join(f["customfield_10102"]))
    if f.get("components"):
        trace.append("Components: " + ", ".join(c["name"] for c in f["components"]))
    if f.get("fixVersions"):
        trace.append("Fix versions: " + ", ".join(v["name"] for v in f["fixVersions"]))
    if f.get("security"):
        trace.append("Access: restricted (" + f["security"]["name"] + ")")
    if trace:
        content.append({"type": "heading", "attrs": {"level": 3}, "content": [{"type": "text", "text": "Traceability"}]})
        content.append({"type": "bulletList", "content": [
            {"type": "listItem", "content": [{"type": "paragraph", "content": [{"type": "text", "text": t}]}]} for t in trace
        ]})
    return rewrite_keys({"type": "doc", "version": 1, "content": content}, key_map)


def labels_for(issue: dict) -> list[str]:
    f = issue["fields"]
    labels = [SEED_LABEL, f"seed-{issue['key']}"] + list(f["labels"])
    labels += [f"component-{c['name']}" for c in f["components"]]
    labels += list(f["customfield_10100"])
    labels += [f"test-tag-{t.lstrip('@')}" for t in f["customfield_10102"]]
    labels.append("access-restricted" if f.get("security") else "access-internal")
    if f["issuetype"]["name"] == "Bug":
        labels.append("bug")
    return sorted({label_safe(x) for x in labels})


def existing_seeded() -> dict[str, str]:
    result, token = {}, None
    while True:
        body = {"jql": f'project = {PROJECT} AND labels = "{SEED_LABEL}"', "fields": ["labels"], "maxResults": 100}
        if token:
            body["nextPageToken"] = token
        page = call("POST", "/rest/api/3/search/jql", body)
        for i in page["issues"]:
            for lab in i["fields"]["labels"]:
                if lab.startswith("seed-SHOP-"):
                    result[lab.removeprefix("seed-")] = i["key"]
        token = page.get("nextPageToken")
        if not token or page.get("isLast", True):
            return result


def transition(key: str, target: str) -> None:
    current = call("GET", f"/rest/api/3/issue/{key}?fields=status")["fields"]["status"]["name"]
    if current.lower() == target.lower():
        return
    options = call("GET", f"/rest/api/3/issue/{key}/transitions")["transitions"]
    match = [t for t in options if t["to"]["name"].lower() == target.lower()]
    if not match:
        print(f"  ! {key}: no transition to {target!r} (have {[t['to']['name'] for t in options]})")
        return
    call("POST", f"/rest/api/3/issue/{key}/transitions", {"transition": {"id": match[0]["id"]}})


def seed_jira() -> None:
    seed = json.loads(SEED_JIRA.read_text())["issues"]
    types = issue_types()
    print("issue types:", list(types))
    fields_by_type = {n: allowed_fields(t["id"]) for n, t in types.items()}
    link_types = {t["name"] for t in call("GET", "/rest/api/3/issueLinkType")["issueLinkTypes"]}
    key_map = existing_seeded()
    print("already seeded:", len(key_map))

    def type_for(name: str) -> str:
        if name in types:
            return name
        return "Task"

    # Pass 1: create (epics first so children can reference their parent).
    ordered = sorted(seed, key=lambda i: (i["fields"]["issuetype"]["name"] != "Epic", int(i["key"].split("-")[1])))
    for issue in ordered:
        if issue["key"] in key_map:
            continue
        f = issue["fields"]
        tname = type_for(f["issuetype"]["name"])
        allowed = fields_by_type[tname]
        fields = {
            "project": {"key": PROJECT},
            "issuetype": {"id": types[tname]["id"]},
            "summary": f["summary"],
            "labels": labels_for(issue),
        }
        if "priority" in allowed and f.get("priority"):
            fields["priority"] = {"name": f["priority"]["name"]}
        if f.get("parent") and "parent" in allowed:
            fields["parent"] = {"key": key_map[f["parent"]["key"]]}
        created = call("POST", "/rest/api/3/issue", {"fields": fields})
        key_map[issue["key"]] = created["key"]
        print(f"  {issue['key']} -> {created['key']}  {f['summary']}")
    KEY_MAP.write_text(json.dumps(dict(sorted(key_map.items(), key=lambda kv: int(kv[0].split('-')[1]))), indent=2) + "\n")

    # Pass 2: descriptions (with rewritten keys), comments, links, status.
    for issue in ordered:
        f = issue["fields"]
        key = key_map[issue["key"]]
        call("PUT", f"/rest/api/3/issue/{key}", {"fields": {"description": build_description(f, key_map)}})
        have = call("GET", f"/rest/api/3/issue/{key}/comment")["total"]
        for c in f["comment"]["comments"][have:]:
            body = rewrite_keys(c["body"], key_map)
            body["content"].insert(0, {"type": "paragraph", "content": [
                {"type": "text", "text": f"Originally by {c['author']['displayName']} on {c['created'][:10]}:", "marks": [{"type": "em"}]}]})
            call("POST", f"/rest/api/3/issue/{key}/comment", {"body": body})
        transition(key, f["status"]["name"])
        print(f"  updated {key}")

    current_links = {}
    for issue in ordered:
        f = issue["fields"]
        key = key_map[issue["key"]]
        for link in f["issuelinks"]:
            other_old = (link.get("outwardIssue") or link.get("inwardIssue"))["key"]
            other = key_map[other_old]
            outward, inward = (key, other) if "outwardIssue" in link else (other, key)
            name = link["type"]["name"] if link["type"]["name"] in link_types else "Relates"
            sig = (name, *sorted((outward, inward))) if name == "Relates" else (name, outward, inward)
            if sig in current_links:
                continue
            if outward not in current_links.setdefault("_fetched", set()):
                for l in call("GET", f"/rest/api/3/issue/{outward}?fields=issuelinks")["fields"]["issuelinks"]:
                    o = (l.get("outwardIssue") or l.get("inwardIssue"))["key"]
                    pair = (outward, o) if "outwardIssue" in l else (o, outward)
                    s = (l["type"]["name"], *sorted(pair)) if l["type"]["name"] == "Relates" else (l["type"]["name"], *pair)
                    current_links[s] = True
                current_links["_fetched"].add(outward)
                if sig in current_links:
                    continue
            call("POST", "/rest/api/3/issueLink", {"type": {"name": name}, "outwardIssue": {"key": outward}, "inwardIssue": {"key": inward}})
            current_links[sig] = True
    print("jira done:", len(key_map), "issues; map ->", KEY_MAP)


# ------------------------------------------------------------------ confluence
class PageParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=False)
        self.meta, self.title, self._in_title, self._body, self._depth = {}, "", False, [], 0

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "meta" and a.get("name", "").startswith("confluence-"):
            self.meta[a["name"].removeprefix("confluence-")] = a.get("content", "")
        if tag == "title":
            self._in_title = True
        if self._depth:
            self._body.append(self.get_starttag_text())
            self._depth += 1
        elif tag == "div" and a.get("id") == "main-content":
            self._depth = 1

    def handle_endtag(self, tag):
        if tag == "title":
            self._in_title = False
        if self._depth:
            self._depth -= 1
            if self._depth:
                self._body.append(f"</{tag}>")

    def handle_data(self, data):
        if self._in_title:
            self.title += data
        if self._depth:
            self._body.append(data)

    def handle_entityref(self, name):
        if self._depth:
            self._body.append(f"&{name};")

    def handle_charref(self, name):
        if self._depth:
            self._body.append(f"&#{name};")

    @property
    def body(self) -> str:
        return "".join(self._body).strip()


def to_storage(body: str, key_map: dict[str, str]) -> str:
    def macro(m):
        kind = "warning" if "warning" in m.group(1) else "note" if "note" in m.group(1) else "info"
        return (f'<ac:structured-macro ac:name="{kind}"><ac:rich-text-body>{m.group(2)}'
                "</ac:rich-text-body></ac:structured-macro>")

    body = re.sub(r'<div class="(confluence-information-macro[^"]*)">(.*?)</div>', macro, body, flags=re.S)
    # Glossary <dl> -> table (safer in storage format).
    if "<dl>" in body:
        rows = re.findall(r"<dt>(.*?)</dt><dd>(.*?)</dd>", body, flags=re.S)
        table = "<table><tbody><tr><th>Term</th><th>Meaning</th></tr>" + "".join(
            f"<tr><td>{t}</td><td>{d}</td></tr>" for t, d in rows) + "</tbody></table>"
        body = re.sub(r"<dl>.*?</dl>", table, body, flags=re.S)
    body = re.sub(r'<table class="confluenceTable">', "<table><tbody>", body).replace("</table>", "</tbody></table>")
    body = body.replace("<tbody><tbody>", "<tbody>").replace("</tbody></tbody>", "</tbody>")
    body = re.sub(r"<h1>.*?</h1>\s*", "", body, count=1, flags=re.S)  # Confluence shows the title already
    return re.sub(r"\bSHOP-\d+\b", lambda m: key_map.get(m.group(0), m.group(0)), body)


def get_space() -> dict:
    found = call("GET", f"/wiki/api/v2/spaces?keys={SPACE_KEY}")["results"]
    if found:
        return found[0]
    call("POST", "/wiki/rest/api/space", {"key": SPACE_KEY, "name": SPACE_NAME,
         "description": {"plain": {"value": "ShopFlow knowledge corpus for the AI Application Knowledge Assistant (Project 2).", "representation": "plain"}}})
    return call("GET", f"/wiki/api/v2/spaces?keys={SPACE_KEY}")["results"][0]


def upsert_page(space_id: str, parent_id: str, title: str, storage: str) -> dict:
    q = urllib.parse.urlencode({"space-id": space_id, "title": title, "body-format": "storage"})
    found = call("GET", f"/wiki/api/v2/pages?{q}")["results"]
    if found:
        page = call("GET", f"/wiki/api/v2/pages/{found[0]['id']}?body-format=storage")
        if page["body"]["storage"]["value"].strip() == storage.strip():
            return page
        return call("PUT", f"/wiki/api/v2/pages/{page['id']}", {
            "id": page["id"], "status": "current", "title": title,
            "body": {"representation": "storage", "value": storage},
            "version": {"number": page["version"]["number"] + 1, "message": "seed update"}})
    return call("POST", "/wiki/api/v2/pages", {"spaceId": space_id, "status": "current", "title": title,
                "parentId": parent_id, "body": {"representation": "storage", "value": storage}})


def add_labels(page_id: str, labels: list[str]) -> None:
    call("POST", f"/wiki/rest/api/content/{page_id}/label",
         [{"prefix": "global", "name": label_safe(l).lower()} for l in labels])


def seed_confluence() -> None:
    key_map = json.loads(KEY_MAP.read_text()) if KEY_MAP.exists() else {}
    if not key_map:
        print("! no Jira key map yet: SHOP-n references stay unchanged (run `jira` first)")
    space = get_space()
    home = space["homepageId"]
    parents = {}
    for name in ("Business rules", "Quality", "Operations"):
        parents[name] = upsert_page(space["id"], home, name, f"<p>{name} pages for ShopFlow.</p>")["id"]
    page_map = {}
    for path in sorted(SEED_CONFLUENCE.glob("*.html")):
        p = PageParser()
        p.feed(path.read_text())
        ancestors = p.meta.get("ancestors", "").split(" > ")
        parent = parents.get(ancestors[-1], home)
        page = upsert_page(space["id"], parent, p.title, to_storage(p.body, key_map))
        labels = [l for l in p.meta.get("labels", "").split(",") if l] + [
            SEED_LABEL, f"access-{p.meta.get('restriction', 'internal')}", f"status-{p.meta.get('status', 'current')}"]
        add_labels(page["id"], labels)
        page_map[path.name] = {"id": page["id"], "title": p.title,
                               "url": f"{SITE}/wiki/spaces/{SPACE_KEY}/pages/{page['id']}"}
        print(f"  {path.name} -> {page['id']}  {p.title}")
    PAGE_MAP.write_text(json.dumps(page_map, indent=2) + "\n")
    print("confluence done ->", PAGE_MAP)


def strip_private(node):
    if isinstance(node, dict):
        return {k: strip_private(v) for k, v in node.items() if k not in ("emailAddress", "avatarUrls")}
    if isinstance(node, list):
        return [strip_private(v) for v in node]
    return node


JIRA_FIELDS = ["summary", "issuetype", "status", "priority", "labels", "parent", "description", "comment",
               "issuelinks", "created", "updated", "reporter", "assignee", "resolution", "project"]


def record_jira() -> None:
    """Save the real `search/jql` response pages as offline fixtures."""
    out = KNOWLEDGE / "jira"
    out.mkdir(exist_ok=True)
    token, n = None, 1
    while True:
        body = {"jql": f"project = {PROJECT} ORDER BY key ASC", "fields": JIRA_FIELDS, "expand": "names", "maxResults": 50}
        if token:
            body["nextPageToken"] = token
        page = strip_private(call("POST", "/rest/api/3/search/jql", body))
        (out / f"search_jql_page{n}.json").write_text(json.dumps(page, indent=2, ensure_ascii=False) + "\n")
        print("recorded page", n, len(page["issues"]), "issues")
        token = page.get("nextPageToken")
        if not token or page.get("isLast", True):
            return
        n += 1


def record_confluence() -> None:
    """Save the real REST v2 responses (pages with storage body + labels) as offline fixtures."""
    out = KNOWLEDGE / "confluence"
    out.mkdir(exist_ok=True)
    space = call("GET", f"/wiki/api/v2/spaces?keys={SPACE_KEY}")["results"][0]
    (out / "space.json").write_text(json.dumps(strip_private(space), indent=2, ensure_ascii=False) + "\n")
    path, n = f"/wiki/api/v2/spaces/{space['id']}/pages?body-format=storage&limit=25", 1
    while path:
        page = strip_private(call("GET", path))
        for item in page["results"]:
            item["labels"] = strip_private(call("GET", f"/wiki/api/v2/pages/{item['id']}/labels?limit=50"))
        (out / f"pages_page{n}.json").write_text(json.dumps(page, indent=2, ensure_ascii=False) + "\n")
        print("recorded page", n, len(page["results"]), "pages")
        nxt = page.get("_links", {}).get("next")
        path = nxt if nxt else None
        n += 1


if __name__ == "__main__":
    {"inspect": inspect, "jira": seed_jira, "confluence": seed_confluence, "record-jira": record_jira, "record-confluence": record_confluence}[sys.argv[1]]()
