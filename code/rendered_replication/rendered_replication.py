import json
import logging
import os
import re
import sqlite3
import sys
from datetime import datetime
from urllib.parse import urljoin, urldefrag

import scrapy
from scrapy.crawler import CrawlerProcess
from scrapy_playwright.page import PageMethod

from link_rules import NON_HTML_BODY, REDIRECTIONS, USER_AGENT, extract_urls_from_html, is_accepted
USAGE = "Usage: python3 rendered_replication.py <starting_url> <site_name> <max_responses> <output_dir> [delay_s=1] [parallel_pages=1] [--resume]"


class RenderedReplicationSpider(scrapy.Spider):
    name = "rendered_replication"
    handle_httpstatus_list = REDIRECTIONS

    def __init__(self, starting_url, site_name, db_path, resume=False):
        super().__init__()
        self.resume = resume
        self.start_urls = [starting_url]
        self.table = site_name
        self.visited_urls = set()
        self.nb_crawled = 0
        self.connection = sqlite3.connect(db_path)
        for table in (site_name, site_name + "_raw"):
            self.connection.execute("CREATE TABLE IF NOT EXISTS " + table + " (url TEXT PRIMARY KEY, http_response TEXT, headers TEXT, body TEXT, content_length INTEGER);")
        self.connection.commit()
        if resume:
            self.visited_urls.update(u for (u,) in self.connection.execute("SELECT url FROM " + site_name))
            self.logger.info("Resume: " + str(len(self.visited_urls)) + " URLs already in the database")

    async def start(self):
        for request in self.start_requests():
            yield request

    def start_requests(self):
        if not self.resume:
            for url in self.start_urls:
                yield scrapy.Request(url, callback=self.parse, dont_filter=True)
            return
        seen, starts, nb_pages = set(), [], 0
        rows = self.connection.execute("SELECT url, http_response, headers, body FROM " + self.table)
        for url, status, headers, body in rows:
            if status == "200" and "html" in (headers or "").lower() and body and body != NON_HTML_BODY:
                nb_pages += 1
                try:
                    requests = list(self.follow_links(url, body))
                except Exception:
                    continue
                for request in requests:
                    if request.url not in seen:
                        seen.add(request.url)
                        starts.append(request.url)
            elif status in [str(code) for code in REDIRECTIONS]:
                match = re.search(r"b'Location': \[b'([^']*)'", headers or "")
                if match:
                    new_url = urldefrag(urljoin(url, match.group(1).lower())).url
                    if new_url not in self.visited_urls and new_url not in seen and is_accepted(self.start_urls[0], new_url):
                        seen.add(new_url)
                        starts.append(new_url)
        self.logger.info("Resume: frontier rebuilt with " + str(len(starts)) + " URLs from " + str(nb_pages) + " pages")
        for url in starts:
            yield scrapy.Request(url, callback=self.parse, meta={"original_url": url, "dont_redirect": True})

    def insert(self, table, url, status, headers, body, content_length):
        self.connection.execute("INSERT OR IGNORE INTO " + table + " (url, http_response, headers, body, content_length) VALUES (?, ?, ?, ?, ?);",
                                (url, status, headers, body, content_length))
        self.connection.commit()

    def follow_links(self, url, content):
        links, base_url = extract_urls_from_html(content)
        for link in links:
            new_url = urldefrag(urljoin(url if base_url is None else base_url, link)).url
            if new_url in self.visited_urls or not is_accepted(self.start_urls[0], new_url):
                continue
            yield scrapy.Request(new_url, callback=self.parse, meta={"original_url": new_url, "dont_redirect": True})

    def parse(self, response):
        url = response.meta.get("original_url", self.start_urls[0])
        self.nb_crawled += 1
        self.visited_urls.add(url)
        content_type = response.headers.get(b"Content-Type", b"").decode("utf-8").lower()
        self.logger.info("Crawled resource with original URL : " + url + " (response.url : " + str(response.url) + "). HTTP STATUS : "
                         + str(response.status) + ". Iteration " + str(self.nb_crawled) + ". Content length: " + str(len(response.body)))
        if "html" in content_type and response.status == 200:
            self.insert(self.table + "_raw", url, str(response.status), str(dict(response.headers)), response.text, len(response.body))
            yield scrapy.Request(url, callback=self.parse_rendered, dont_filter=True,
                                 meta={"original_url": url, "dont_redirect": True, "playwright": True,
                                       "playwright_page_methods": [PageMethod("wait_for_timeout", 3000)],
                                       "raw_response": (str(response.status), str(dict(response.headers)), len(response.body))})
            return
        body = response.text if "html" in content_type else NON_HTML_BODY
        self.insert(self.table, url, str(response.status), str(dict(response.headers)), body, len(response.body))
        if response.status in REDIRECTIONS:
            location = response.headers.get(b"Location", b"").decode("utf-8").lower()
            new_url = urldefrag(urljoin(url, location)).url
            if is_accepted(self.start_urls[0], new_url):
                yield scrapy.Request(new_url, callback=self.parse, meta={"original_url": new_url, "dont_redirect": True})

    def parse_rendered(self, response):
        url = response.meta["original_url"]
        status, headers, raw_length = response.meta["raw_response"]
        rendered = response.text
        # The rendered DOM has no headers of its own: those of the HTTP response are kept.
        self.insert(self.table, url, status, headers, rendered, raw_length)
        self.logger.info("Rendered " + url + " : " + str(len(rendered)) + " characters")
        yield from self.follow_links(url, rendered)

    def closed(self, reason):
        self.logger.info("Crawler finished, reason : " + str(reason))
        self.connection.close()


if __name__ == "__main__":
    resume = "--resume" in sys.argv
    args = [a for a in sys.argv[1:] if a != "--resume"]
    if len(args) not in (4, 5, 6):
        sys.exit(USAGE)
    starting_url, site_name, max_responses, output_dir = args[0], args[1], int(args[2]), os.path.abspath(args[3])
    delay = float(args[4]) if len(args) >= 5 else 1.0
    parallel_pages = int(args[5]) if len(args) == 6 else 1
    if not 1 <= parallel_pages <= 16:
        sys.exit("parallel_pages must be between 1 and 16")
    if not os.path.isdir(output_dir):
        sys.exit("output_dir must be an existing directory")
    if not re.fullmatch(r"[a-z0-9_]+", site_name):
        sys.exit("site_name may only contain lowercase letters, digits and underscores")
    db_path = os.path.join(output_dir, site_name + ".db")
    if resume and not os.path.exists(db_path):
        sys.exit(db_path + " not found: --resume continues an existing replica")
    if not resume and os.path.exists(db_path):
        sys.exit(db_path + " already exists")
    start = datetime.now()
    if not resume:
        with open(os.path.join(output_dir, site_name + ".json"), "w") as f:
            json.dump({"site": site_name, "start_url": starting_url, "max_responses": max_responses, "delay_s": delay,
                       "parallel_pages": parallel_pages, "start": start.isoformat(timespec="seconds")}, f, indent=1)
    logging.basicConfig(filename=os.path.join(output_dir, start.strftime("%d-%m-%Y_%H:%M:%S") + "_" + site_name + ".log"),
                        level=logging.INFO, format="%(asctime)s %(levelname)s:%(name)s:%(message)s")
    process = CrawlerProcess({
        "USER_AGENT": USER_AGENT,
        "LOG_LEVEL": "INFO",
        "ROBOTSTXT_OBEY": True,
        "DEPTH_LIMIT": 1000,
        "CONCURRENT_REQUESTS": 16,
        "CONCURRENT_REQUESTS_PER_DOMAIN": parallel_pages,
        "DOWNLOAD_DELAY": delay,
        "RANDOMIZE_DOWNLOAD_DELAY": False,
        "DOWNLOAD_MAXSIZE": 200 * 1024 * 1024,
        "DOWNLOAD_TIMEOUT": 120,
        "CLOSESPIDER_PAGECOUNT": max_responses,
        "REQUEST_FINGERPRINTER_IMPLEMENTATION": "2.7",
        "TWISTED_REACTOR": "twisted.internet.asyncioreactor.AsyncioSelectorReactor",
        "DOWNLOAD_HANDLERS": {"http": "scrapy_playwright.handler.ScrapyPlaywrightDownloadHandler",
                              "https": "scrapy_playwright.handler.ScrapyPlaywrightDownloadHandler"},
        "PLAYWRIGHT_BROWSER_TYPE": "chromium",
        "PLAYWRIGHT_CONTEXTS": {"default": {"user_agent": USER_AGENT}},
        "PLAYWRIGHT_ABORT_REQUEST": lambda request: request.resource_type in ("image", "media", "font"),
        "PLAYWRIGHT_DEFAULT_NAVIGATION_TIMEOUT": 60000,
        "PLAYWRIGHT_MAX_PAGES_PER_CONTEXT": parallel_pages,
    })
    process.crawl(RenderedReplicationSpider, starting_url=starting_url, site_name=site_name, db_path=db_path, resume=resume)
    process.start()
