import json
import logging
import os
import re
import sqlite3
import sys
import time
from collections import Counter, deque
from datetime import datetime
from urllib.parse import urljoin, urldefrag, urlparse
from urllib.robotparser import RobotFileParser

import requests

from link_rules import NON_HTML_BODY, REDIRECTIONS, USER_AGENT, extract_urls_from_html, is_accepted

FILE_EXTENSION = re.compile(r"\.(csv|tsv|xls|xlsx|xlsm|ods|odt|odp|doc|docx|dotx|ppt|pptx|json|xml|rdf|rss|ya?ml|zip|gz|tgz|tar|7z|rar|pdf|txt)$")
MAX_SIZE = 200 * 1024 * 1024
USAGE = "Usage: python3 fetch_linked_files.py <replica_dir> <output_dir> [delay_s=1]"


def scrapy_headers(response):
    headers = {}
    for key, value in response.raw.headers.items():
        headers.setdefault(key.title().encode("latin-1"), []).append(value.encode("latin-1", "replace"))
    return str(headers)


def read_robots(starting_url):
    parsed = urlparse(starting_url)
    parser = RobotFileParser()
    try:
        response = requests.get(f"{parsed.scheme}://{parsed.netloc}/robots.txt", headers={"User-Agent": USER_AGENT}, timeout=30)
        if response.status_code == 404:
            parser.parse([])
        elif response.status_code == 200:
            parser.parse(response.text.splitlines())
        else:
            parser.parse(["User-agent: *", "Disallow: /"])
    except Exception:
        parser.parse(["User-agent: *", "Disallow: /"])
    return parser


def main():
    if len(sys.argv) not in (3, 4):
        sys.exit(USAGE)
    replica_dir, output_dir = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
    delay = float(sys.argv[3]) if len(sys.argv) == 4 else 1.0
    metadata_files = [f for f in os.listdir(replica_dir) if f.endswith(".json")]
    if len(metadata_files) != 1:
        sys.exit(replica_dir + " must contain the .json file written by rendered_replication.py")
    metadata = json.load(open(os.path.join(replica_dir, metadata_files[0])))
    site, starting_url = metadata["site"], metadata["start_url"]
    if os.path.exists(output_dir):
        sys.exit(output_dir + " already exists")
    os.mkdir(output_dir)
    logging.basicConfig(filename=os.path.join(output_dir, "fetch_linked_files.log"), level=logging.INFO, format="%(asctime)s %(message)s")

    db_path = os.path.join(output_dir, site + ".db")
    source = sqlite3.connect(f"file:{os.path.join(replica_dir, site + '.db')}?mode=ro", uri=True)
    db = sqlite3.connect(db_path)
    source.backup(db)
    source.close()

    known = {u for (u,) in db.execute(f"SELECT url FROM {site}")}
    to_fetch, seen = [], set()
    for url, headers, body in db.execute(f"SELECT url, headers, body FROM {site} WHERE http_response = '200'"):
        if "html" not in (headers or "").lower() or not body or body == NON_HTML_BODY:
            continue
        try:
            links, base_url = extract_urls_from_html(body)
        except Exception:
            continue
        for link in links:
            new_url = urldefrag(urljoin(url if base_url is None else base_url, link)).url
            if new_url in seen or new_url in known:
                continue
            seen.add(new_url)
            if is_accepted(starting_url, new_url) and FILE_EXTENSION.search(urlparse(new_url).path.lower()):
                to_fetch.append(new_url)
    robots = read_robots(starting_url)
    to_fetch = [u for u in to_fetch if robots.can_fetch(USER_AGENT, u)]
    logging.info(f"{len(to_fetch)} linked files to fetch")

    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    statuses, queue, nb_saved = Counter(), deque(to_fetch), 0
    while queue:
        url = queue.popleft()
        if url in known:
            continue
        known.add(url)
        time.sleep(delay)
        try:
            response = session.get(url, allow_redirects=False, stream=True, timeout=120)
            body, too_large = b"", False
            for chunk in response.iter_content(1 << 16):
                body += chunk
                if len(body) > MAX_SIZE:
                    too_large = True
                    break
            response.close()
        except Exception as e:
            statuses["exception"] += 1
            logging.info(f"EXCEPTION {url} : {e!r}")
            continue
        if too_large:
            statuses["too large"] += 1
            continue
        content_type = response.headers.get("Content-Type", "").lower()
        status = response.status_code
        # An HTML page fetched here would not be rendered: it is not saved.
        if status == 200 and "html" in content_type:
            statuses["html skipped"] += 1
            continue
        db.execute(f"INSERT OR IGNORE INTO {site} (url, http_response, headers, body, content_length) VALUES (?, ?, ?, ?, ?)",
                   (url, str(status), scrapy_headers(response),
                    body.decode(response.encoding or "utf-8", "replace") if "html" in content_type else NON_HTML_BODY, len(body)))
        db.commit()
        statuses[str(status)] += 1
        nb_saved += 1
        logging.info(f"{status} {content_type.split(';')[0]} {len(body)} {url}")
        if status in REDIRECTIONS:
            target = urldefrag(urljoin(url, response.headers.get("Location", ""))).url
            if target not in known and is_accepted(starting_url, target) and robots.can_fetch(USER_AGENT, target):
                queue.append(target)
        if statuses["403"] + statuses["429"] >= 20:
            logging.info("Stopped after 20 refusals (403/429)")
            break
    db.close()
    with open(os.path.join(output_dir, site + ".json"), "w") as f:
        json.dump({**metadata, "linked_files_saved": nb_saved, "statuses": statuses, "end": datetime.now().isoformat(timespec="seconds")}, f, indent=1)


if __name__ == "__main__":
    main()
