# Define here the models for your spider middleware
#
# See documentation in:
# https://docs.scrapy.org/en/latest/topics/spider-middleware.html

from scrapy import signals

# useful for handling different item types with a single interface
from itemadapter import ItemAdapter

from urllib.parse import urlsplit
from scrapy.exceptions import IgnoreRequest


class Project2SpiderMiddleware:
    # Not all methods need to be defined. If a method is not defined,
    # scrapy acts as if the spider middleware does not modify the
    # passed objects.

    @classmethod
    def from_crawler(cls, crawler):
        # This method is used by Scrapy to create your spiders.
        s = cls()
        crawler.signals.connect(s.spider_opened, signal=signals.spider_opened)
        return s

    def process_spider_input(self, response, spider):
        # Called for each response that goes through the spider
        # middleware and into the spider.

        # Should return None or raise an exception.
        return None

    def process_spider_output(self, response, result, spider):
        # Called with the results returned from the Spider, after
        # it has processed the response.

        # Must return an iterable of Request, or item objects.
        for i in result:
            yield i

    def process_spider_exception(self, response, exception, spider):
        # Called when a spider or process_spider_input() method
        # (from other spider middleware) raises an exception.

        # Should return either None or an iterable of Request or item objects.
        pass

    async def process_start(self, start):
        # Called with an async iterator over the spider start() method or the
        # matching method of an earlier spider middleware.
        async for item_or_request in start:
            yield item_or_request

    def spider_opened(self, spider):
        spider.logger.info("Spider opened: %s" % spider.name)

class Project2DownloaderMiddleware:
    # Not all methods need to be defined. If a method is not defined,
    # scrapy acts as if the spider middleware does not modify the
    # passed objects.

    def __init__(self, crawler):
        self.crawler = crawler
        self.limit = crawler.settings.getint("MAX_PAGES")
        if self.limit < 1:
            raise ValueError("MAX_PAGES must be at least 1")
        self.count = 0
        self.robots_failed = False

    @classmethod
    def from_crawler(cls, crawler):
        # This method is used by Scrapy to create your spiders.
        return cls(crawler)

    def process_request(self, request):
        # Called for each request that goes through the downloader
        # middleware.

        # Must either:
        # - return None: continue processing this request
        # - or return a Response object
        # - or return a Request object
        # - or raise IgnoreRequest: process_exception() methods of
        #   installed downloader middleware will be called
        host = urlsplit(request.url).hostname or ""
        if not any(host == d or host.endswith("." + d)
                   for d in self.crawler.spider.allowed_domains):
            raise IgnoreRequest("Outside the allowed domain")
        if request.meta.get("is_robotstxt_request"):
            return
        if self.robots_failed:
            raise IgnoreRequest("Robots policy is unavailable")
        if self.count >= self.limit:
            raise IgnoreRequest("Content download limit reached")
        self.count += 1
        self.crawler.stats.set_value("content/download_attempts", self.count)

    def process_response(self, request, response):
        # Called with the response returned from the downloader.

        # Must either;
        # - return a Response object
        # - return a Request object
        # - or raise IgnoreRequest
        if request.meta.get("is_robotstxt_request"):
            if response.status >= 400 and response.status not in {404, 410}:
                self.robots_failed = True
                self.crawler.stats.set_value("robots/unavailable", True)
        return response

    def process_exception(self, request, exception):
        # Called when a download handler or a process_request()
        # (from other downloader middleware) raises an exception.

        # Must either:
        # - return None: continue processing this exception
        # - return a Response object: stops process_exception() chain
        # - return a Request object: stops process_exception() chain
        if request.meta.get("is_robotstxt_request"):
            self.robots_failed = True
            self.crawler.stats.set_value("robots/unavailable", True)


