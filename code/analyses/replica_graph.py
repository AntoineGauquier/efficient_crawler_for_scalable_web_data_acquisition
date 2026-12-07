import ast
import json
import os
import re
import sqlite3
import sys
from collections import deque
from multiprocessing import Pool
from urllib.parse import urljoin, urldefrag

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "local_crawlers", "crawlers"))
from generic_local_crawler import GenericLocalCrawler

TARGET_MIME_TYPES = {'application/octet-stream', 'application/pdf', 'text/csv', 'application/csv', 'text/x-csv', 'application/x-csv', 'text/x-comma-separated-values', 'text/comma-separated-values', 'application/vnd.ms-excel', 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet', 'application/vnd.oasis.opendocument.spreadsheet', 'application/x-pdf', 'application/zip', 'application/x-zip-compressed', 'application/zip-compressed', 'application/x-tar', 'application/x-gtar', 'application/x-gzip', 'application/xml', 'application/json', 'text/json', 'application/yaml', 'text/yaml', 'text/x-yaml', 'application/x-yaml', 'application/msword', 'application/vnd.openxmlformats-officedocument.wordprocessingml.document', 'application/vnd.openxmlformats-officedocument.wordprocessingml.template', 'application/vnd.openxmlformats-officedocument.presentationml.presentation', 'text/plain', 'application/vnd.oasis.opendocument.text', 'application/vnd.ms-excel.sheet.macroenabled.12', 'application/x-7z-compressed', 'application/vnd.oasis.opendocument.presentation', 'application/rdf+xml', 'application/rss+xml', 'application/vnd.rar', 'application/x-rar-compressed'}
JSON_LD = re.compile(r'<script[^>]*type\s*=\s*["\']application/ld\+json["\'][^>]*>(.*?)</script>', re.I | re.S)
MICRODATA = re.compile(r'itemtype\s*=\s*["\']https?://schema\.org/Dataset["\']', re.I)
RDFA = re.compile(r'typeof\s*=\s*["\'][^"\']*\b(?:schema:)?Dataset\b', re.I)
MICRODATA_URL = re.compile(r'itemprop\s*=\s*["\']contentUrl["\'][^>]*?(?:href|content)\s*=\s*["\']([^"\']+)["\']|(?:href|content)\s*=\s*["\']([^"\']+)["\'][^>]*?itemprop\s*=\s*["\']contentUrl["\']', re.I)


class LinkExtractor:
    prologue_pattern = re.compile(r"<\?xml\s.*?\?>")
    get_dom_path = GenericLocalCrawler.get_dom_path


def open_replica(db_path):
    return sqlite3.connect(f"file:{os.path.abspath(db_path)}?mode=ro&immutable=1", uri=True)


def parse_headers(headers):
    try:
        parsed = ast.literal_eval(headers)
        content_type = parsed.get(b"Content-Type") or parsed.get("Content-Type")
        if not content_type:
            return None, parsed
        value = content_type[0].decode("utf-8", "replace") if isinstance(content_type[0], bytes) else str(content_type[0])
        return value.split(";")[0], parsed
    except Exception:
        return None, {}


def dataset_urls(node, out):
    found = False
    if isinstance(node, list):
        for item in node:
            found |= dataset_urls(item, out)
    elif isinstance(node, dict):
        types = node.get("@type")
        types = types if isinstance(types, list) else [types]
        if any(isinstance(t, str) and t.split(":")[-1].split("/")[-1] == "Dataset" for t in types):
            found = True
            content = node.get("contentUrl")
            for value in (content if isinstance(content, list) else [content]):
                if isinstance(value, str):
                    out.append(value)
            distribution = node.get("distribution")
            for item in (distribution if isinstance(distribution, list) else [distribution]):
                if isinstance(item, dict):
                    for key in ("contentUrl", "url"):
                        if isinstance(item.get(key), str):
                            out.append(item[key])
        for value in node.values():
            if isinstance(value, (list, dict)):
                found |= dataset_urls(value, out)
    return found


def dataset_annotations(body, base):
    has_json_ld, is_dataset, urls = False, False, []
    for block in JSON_LD.findall(body):
        has_json_ld = True
        try:
            is_dataset |= dataset_urls(json.loads(block.strip()), urls)
        except Exception:
            if '"Dataset"' in block:
                is_dataset = True
    if MICRODATA.search(body) or RDFA.search(body):
        is_dataset = True
        urls += [a or b for a, b in MICRODATA_URL.findall(body)]
    resolved = []
    for url in urls:
        try:
            resolved.append(urldefrag(urljoin(base, url.strip())).url)
        except Exception:
            pass
    return {"json_ld": has_json_ld, "dataset": is_dataset, "announced_urls": resolved}


worker_connection = worker_table = worker_start = None


def init_worker(db_path, table, starting_url):
    global worker_connection, worker_table, worker_start
    worker_connection, worker_table, worker_start = open_replica(db_path), table, starting_url


def read_pages(urls):
    out = []
    for url in urls:
        body = worker_connection.execute(f'SELECT body FROM "{worker_table}" WHERE url = ?', (url,)).fetchone()[0]
        if isinstance(body, bytes):
            body = body.decode("utf-8", "replace")
        links, annotations = [], {"json_ld": False, "dataset": False, "announced_urls": []}
        if body and not body.isspace():
            try:
                elements, base = GenericLocalCrawler.extract_urls_from_html(LinkExtractor(), body)
            except Exception:
                elements, base = [], None
            for element in elements:
                try:
                    target = urldefrag(urljoin(base if base is not None else url, element["url"])).url
                    if not GenericLocalCrawler.is_url_on_same_or_sub_domain(None, worker_start, target):
                        continue
                except Exception:
                    continue
                links.append((target, element["dom_path"]))
            annotations = dataset_annotations(body, base if base is not None else url)
        out.append((url, links, annotations))
    return out


def load_replica_graph(db_path, table, starting_url, processes=4):
    kind, redirections = {}, {}
    connection = open_replica(db_path)
    for url, status, headers in connection.execute(f'SELECT url, http_response, headers FROM "{table}"'):
        mime_type, parsed = parse_headers(headers)
        if mime_type in TARGET_MIME_TYPES:
            kind[url] = "target"
        elif status == "200" and mime_type and "html" in mime_type:
            kind[url] = "html"
        elif str(status)[:2] == "30":
            location = parsed.get(b"Location") or parsed.get("Location")
            if location:
                value = location[0].decode("utf-8", "replace") if isinstance(location[0], bytes) else str(location[0])
                try:
                    redirections[url] = urldefrag(urljoin(url, value)).url
                except Exception:
                    pass
            kind[url] = "redirection"
        else:
            kind[url] = "other"
    connection.close()

    def resolve(url):
        hops = 0
        while kind.get(url) == "redirection" and url in redirections and hops < 10:
            url = redirections[url]
            hops += 1
        return url if kind.get(url) in ("html", "target", "other") else None

    pages = sorted(u for u, k in kind.items() if k == "html")
    chunks = [pages[i:i + 200] for i in range(0, len(pages), 200)]
    page_links, children, targets, annotations = {}, {}, {}, {}
    with Pool(processes, initializer=init_worker, initargs=(db_path, table, starting_url)) as pool:
        for out in pool.imap_unordered(read_pages, chunks):
            for url, links, page_annotations in out:
                kept, html_children, linked_targets = [], set(), set()
                for link, tag_path in links:
                    resolved = resolve(link)
                    if resolved is None or resolved == url or kind[resolved] not in ("html", "target"):
                        continue
                    kept.append((resolved, tag_path))
                    (html_children if kind[resolved] == "html" else linked_targets).add(resolved)
                announced = {resolve(u) for u in page_annotations["announced_urls"]}
                page_annotations["announced_targets"] = {u for u in announced if u is not None and kind.get(u) == "target"}
                page_links[url], children[url], targets[url], annotations[url] = kept, html_children, linked_targets, page_annotations

    root = resolve(starting_url)
    reachable = []
    if root is not None and kind.get(root) == "html":
        seen, queue = {root}, deque([root])
        while queue:
            page = queue.popleft()
            reachable.append(page)
            for child in sorted(children.get(page, ())):
                if child not in seen:
                    seen.add(child)
                    queue.append(child)
    return reachable, page_links, targets, annotations
