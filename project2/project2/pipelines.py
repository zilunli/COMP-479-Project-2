# Define your item pipelines here
#
# Don't forget to add your pipeline to the ITEM_PIPELINES setting
# See: https://docs.scrapy.org/en/latest/topics/item-pipeline.html

# useful for handling different item types with a single interface
from itemadapter import ItemAdapter

from collections import Counter
import json
from pathlib import Path
import re
import unicodedata

from nltk.stem import PorterStemmer


class TextProcessor:
    def __init__(self):
        self.stemmer = PorterStemmer()

    def tokenize(self, text):
        text = unicodedata.normalize("NFC", text.casefold()).replace("\u2019", "'")
        text = re.sub(r"(?<=\w)'s\b", "", text)
        tokens = re.findall(r"\b[^\W_]+(?:'[^\W_]+)*\b", text)
        return [token for token in tokens if token.isalpha()]


class Project2Pipeline:
    @classmethod
    def from_crawler(cls, crawler):
        pipeline = cls()
        pipeline.crawler = crawler
        pipeline.output = Path(crawler.settings["INDEX_FILE"])
        pipeline.processor = TextProcessor()
        pipeline.urls = set()
        pipeline.data = {
            "metadata": {
                "document_count": 0, "total_terms": 0,
            },
            "documents": {}, "index": {},
        }
        return pipeline

    def process_item(self, item):
        text = item.pop("text")
        if item["url"] in self.urls:
            return item

        counts = Counter(self.processor.tokenize(item["title"] + " " + text))
        doc_id = str(len(self.data["documents"]))
        length = sum(counts.values())
        self.data["documents"][doc_id] = {
            "url": item["url"], "title": item["title"], "length": length,
        }
        for term, frequency in counts.items():
            entry = self.data["index"].setdefault(term, {"df": 0, "postings": {}})
            entry["postings"][doc_id] = frequency
            entry["df"] += 1

        self.urls.add(item["url"])
        self.data["metadata"]["document_count"] += 1
        self.data["metadata"]["total_terms"] += length
        self.crawler.stats.inc_value("index/documents")
        item["doc_id"] = doc_id
        return item

    def close_spider(self):
        frequencies = {term: sum(entry["postings"].values())
                       for term, entry in self.data["index"].items()}
        stopwords = sorted(frequencies, key=lambda term: (-frequencies[term], term))[:30]
        for term in stopwords:
            entry = self.data["index"].pop(term)
            for doc_id, frequency in entry["postings"].items():
                self.data["documents"][doc_id]["length"] -= frequency

        stemmed_index = {}
        for term, entry in self.data["index"].items():
            stem = self.processor.stemmer.stem(term)
            merged = stemmed_index.setdefault(stem, {"postings": {}})
            for doc_id, frequency in entry["postings"].items():
                merged["postings"][doc_id] = merged["postings"].get(doc_id, 0) + frequency
        for entry in stemmed_index.values():
            entry["df"] = len(entry["postings"])
        self.data["index"] = stemmed_index

        self.data["stopwords"] = stopwords
        self.data["metadata"]["total_terms"] = sum(
            doc["length"] for doc in self.data["documents"].values()
        )
        self.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.output.with_suffix(self.output.suffix + ".tmp")
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(self.data, stream, ensure_ascii=False, indent=2)
        temporary.replace(self.output)
