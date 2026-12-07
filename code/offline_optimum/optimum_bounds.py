import ast
import heapq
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

FRACTIONS = (0.25, 0.5, 0.9, 1.0)
TARGET_MIME_TYPES = {'application/octet-stream', 'application/pdf', 'text/csv', 'application/csv', 'text/x-csv', 'application/x-csv', 'text/x-comma-separated-values', 'text/comma-separated-values', 'application/vnd.ms-excel', 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet', 'application/vnd.oasis.opendocument.spreadsheet', 'application/pdf', 'application/x-pdf', 'application/zip', 'application/x-zip-compressed', 'application/zip-compressed', 'application/x-tar', 'application/x-gtar', 'application/x-gzip', 'application/xml', 'application/json', 'text/json', 'application/yaml', 'text/yaml', 'text/x-yaml', 'application/x-yaml', 'application/msword', 'application/vnd.openxmlformats-officedocument.wordprocessingml.document', 'application/vnd.openxmlformats-officedocument.wordprocessingml.template', 'application/vnd.openxmlformats-officedocument.presentationml.presentation', 'text/plain', 'application/vnd.oasis.opendocument.text', 'application/vnd.ms-excel.sheet.macroenabled.12', 'application/x-7z-compressed', 'application/vnd.oasis.opendocument.presentation', 'application/rdf+xml', 'application/rss+xml', 'application/vnd.ms-excel', 'application/vnd.rar', 'application/x-rar-compressed', 'application/x-gtar'}
MAX_CURVE_POINTS = 4000
USAGE = "Usage: python3 optimum_bounds.py <replica.db> <table> <starting_url> <output.json> [processes=4]"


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


worker_connection = worker_table = worker_start = None


def init_worker(db_path, table, starting_url):
    global worker_connection, worker_table, worker_start
    worker_connection, worker_table, worker_start = open_replica(db_path), table, starting_url


def page_links(urls):
    out = []
    for url in urls:
        body = worker_connection.execute(f'SELECT body FROM "{worker_table}" WHERE url = ?', (url,)).fetchone()[0]
        if isinstance(body, bytes):
            body = body.decode("utf-8", "replace")
        links = []
        if body and not body.isspace():
            try:
                elements, base = GenericLocalCrawler.extract_urls_from_html(LinkExtractor(), body)
            except Exception:
                elements, base = [], None
            for element in elements:
                try:
                    target = urldefrag(urljoin(base if base is not None else url, element["url"])).url
                    if GenericLocalCrawler.is_url_on_same_or_sub_domain(None, worker_start, target):
                        links.append(target)
                except Exception:
                    continue
        out.append((url, links))
    return out


def build_site_graph(db_path, table, starting_url, processes):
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
    children, targets = {}, {}
    with Pool(processes, initializer=init_worker, initargs=(db_path, table, starting_url)) as pool:
        for out in pool.imap_unordered(page_links, chunks):
            for url, links in out:
                html_children, linked_targets = set(), set()
                for link in links:
                    resolved = resolve(link)
                    if resolved is None or resolved == url:
                        continue
                    if kind[resolved] == "html":
                        html_children.add(resolved)
                    elif kind[resolved] == "target":
                        linked_targets.add(resolved)
                children[url], targets[url] = html_children, linked_targets
    return resolve(starting_url), children, targets


def downsample(points):
    if len(points) <= MAX_CURVE_POINTS:
        return points
    step = len(points) / MAX_CURVE_POINTS
    return [points[int(i * step)] for i in range(MAX_CURVE_POINTS)] + [points[-1]]


def optimum_bounds(root, children, targets):
    parent_of, order = {root: None}, [root]
    queue = deque([root])
    while queue:
        page = queue.popleft()
        for child in sorted(children.get(page, ())):
            if child not in parent_of:
                parent_of[child] = page
                order.append(child)
                queue.append(child)
    index = {page: i for i, page in enumerate(order)}
    target_ids, page_targets = {}, []
    for page in order:
        page_targets.append({target_ids.setdefault(t, len(target_ids)) for t in targets.get(page, ())})
    parent = [index[parent_of[p]] if parent_of[p] is not None else -1 for p in order]
    nb_targets, nb_pages = len(target_ids), len(order)

    cumulated, total = [], 0
    for count in sorted((len(s) for s in page_targets), reverse=True):
        total += count
        cumulated.append(total)

    taken = [False] * nb_pages
    taken[0] = True
    covered = set(page_targets[0])
    nb_taken = 1
    milestones = {f: None for f in FRACTIONS}
    upper_curve = [(1, len(covered))]

    def path_cost(i):
        cost = 0
        while i >= 0 and not taken[i]:
            cost += 1
            i = parent[i]
        return cost

    def record_milestones():
        for f in FRACTIONS:
            if milestones[f] is None and len(covered) >= f * nb_targets - 1e-9:
                milestones[f] = nb_taken

    record_milestones()
    heap = [(-len(page_targets[i]) / max(1, path_cost(i)), i) for i in range(1, nb_pages) if page_targets[i]]
    heapq.heapify(heap)
    while heap and len(covered) < nb_targets:
        _, i = heapq.heappop(heap)
        if taken[i]:
            continue
        gain = len(page_targets[i] - covered)
        if gain == 0:
            continue
        ratio = gain / path_cost(i)
        # Lazy greedy: a page whose ratio dropped below the best remaining one is re-evaluated later.
        if heap and ratio < -heap[0][0] - 1e-12:
            heapq.heappush(heap, (-ratio, i))
            continue
        j = i
        while j >= 0 and not taken[j]:
            taken[j] = True
            nb_taken += 1
            covered |= page_targets[j]
            j = parent[j]
        record_milestones()
        upper_curve.append((nb_taken, len(covered)))

    bounds = {}
    for f in FRACTIONS:
        lower_pages = next((n for n, c in enumerate(cumulated, 1) if c >= f * nb_targets - 1e-9), len(cumulated)) + 1
        upper_pages = milestones[f]
        nb_fraction_targets = int(round(f * nb_targets))
        bounds[f"{int(f * 100)}%"] = {"lower_bound_html_pages": lower_pages, "upper_bound_html_pages": upper_pages,
                                     "lower_bound_requests": lower_pages + nb_fraction_targets,
                                     "upper_bound_requests": upper_pages + nb_fraction_targets if upper_pages is not None else None}
    return {"reachable_html_pages": nb_pages, "reachable_targets": nb_targets, "bounds": bounds,
            "upper_curve_html_pages_targets": downsample(upper_curve),
            "lower_curve_html_pages_targets": downsample([(k + 2, c) for k, c in enumerate(cumulated)])}



if __name__ == "__main__":
    if len(sys.argv) not in (5, 6):
        sys.exit(USAGE)
    db_path, table, starting_url, output_path = sys.argv[1:5]
    processes = int(sys.argv[5]) if len(sys.argv) == 6 else 4
    root, children, targets = build_site_graph(db_path, table, starting_url, processes)
    result = {"site": table, "starting_url": starting_url, **optimum_bounds(root, children, targets)}
    with open(output_path, "w") as f:
        json.dump(result, f, indent=1)
