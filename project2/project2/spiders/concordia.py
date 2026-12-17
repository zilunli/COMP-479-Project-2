from heapq import heappop, heappush
from itertools import count
from urllib.parse import urlsplit

import scrapy
from scrapy import signals
from scrapy.exceptions import CloseSpider, DontCloseSpider
from scrapy.http import HtmlResponse
from scrapy.linkextractors import LinkExtractor
from w3lib.url import canonicalize_url


class ConcordiaSpider(scrapy.Spider):
    name = "concordia"
    allowed_domains = ["concordia.ca"]
    start_urls = ["https://www.concordia.ca/jmsb.html"]

    @classmethod
    def from_crawler(cls, crawler, *args, **kwargs):
        spider = super().from_crawler(crawler, *args, **kwargs)
        spider.frontier = []
        spider.link_order = count()
        spider.seen = {canonicalize_url(url) for url in spider.start_urls}
        spider.visited = set()
        spider.index_failed = False
        spider.links = LinkExtractor()
        crawler.signals.connect(spider.next_page, signal=signals.spider_idle)
        crawler.signals.connect(spider.item_error, signal=signals.item_error)
        return spider

    async def start(self):
        for url in self.start_urls:
            yield scrapy.Request(url, callback=self.parse, errback=self.request_failed)

    def next_page(self):
        if self.index_failed:
            raise CloseSpider("index_error", error=True)
        if self.crawler.stats.get_value("robots/unavailable"):
            raise CloseSpider("robots_unavailable", error=True)
        if self.crawler.stats.get_value("content/download_attempts", 0) >= self.settings.getint("MAX_PAGES"):
            raise CloseSpider("download_limit")
        while self.frontier:
            _, _, url = heappop(self.frontier)
            if url not in self.visited:
                self.crawler.engine.crawl(scrapy.Request(
                    url, callback=self.parse, errback=self.request_failed,
                ))
                raise DontCloseSpider

    def item_error(self, failure):
        self.index_failed = True
        self.logger.error("Indexing failed; stopping before another page: %s", failure.value)

    def request_failed(self, failure):
        self.logger.info("Skipping %s: %s", failure.request.url, failure.value)

    def parse(self, response):
        self.visited.add(canonicalize_url(response.url))
        if not isinstance(response, HtmlResponse):
            return

        directives = set()
        agent = self.settings.get("ROBOTSTXT_USER_AGENT", "").lower()
        for meta in response.css("meta[name]"):
            if meta.attrib["name"].strip().lower() in {"robots", agent}:
                content = meta.attrib.get("content", "")
                directives.update(content.lower().replace(",", " ").split())

        noindex = bool(directives & {"noindex", "none"})
        nofollow = bool(directives & {"nofollow", "none"})

        if not noindex:
            content = response.css("main") or response.css("article") or response.css("body")
            text_parts = content.xpath(
                ".//text()[not(ancestor::nav or ancestor::footer or "
                "ancestor::script or ancestor::style or ancestor::noscript)]"
            ).getall()

            yield {
                "url": response.url,
                "title": response.css("title::text").get(default="").strip(),
                "text": " ".join(" ".join(text_parts).split()),
            }

        if nofollow:
            return

        for link in self.links.extract_links(response):
            parsed = urlsplit(link.url)
            host = parsed.hostname or ""
            in_scope = any(host == domain or host.endswith("." + domain)
                           for domain in self.allowed_domains)
            url = canonicalize_url(link.url)
            if in_scope and not link.nofollow and url not in self.seen:
                self.seen.add(url)
                priority = 0 if (
                    parsed.path.rstrip("/") in {"/jmsb", "/jmsb.html"}
                    or parsed.path.startswith("/jmsb/")
                ) else 1
                heappush(self.frontier, (priority, next(self.link_order), url))
