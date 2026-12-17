import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from scipy.sparse import vstack
from scrapy.crawler import CrawlerProcess
from scrapy.settings import Settings
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.metrics.pairwise import cosine_distances
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import normalize

from project2.project2 import settings as project_settings
from project2.project2.spiders.concordia import ConcordiaSpider
from project2.project2.pipelines import TextProcessor


QUERIES = ["sustainability", "food", "climate", "procurement", "biodiversity", "waste",
           "research", "curriculum"]
CLASSES = ["food", "waste", "climate", "procurement", "biodiversity"]
K_VALUES = (1, 2, 3, 4, 5)
RANKING_K_VALUES = (2, 5, 10)
OUTPUT_DIR = Path(__file__).with_name("collections")
SEED_DIR = Path(__file__).with_name("seeds")
EXPERIMENT_K_VALUES = tuple(range(1, 11))


def retrieve_collections(index, queries, output_dir):
    processor = TextProcessor()
    stopwords = set(index.get("stopwords", index["metadata"].get("stopwords", [])))
    collections = {}
    memberships = defaultdict(list)

    for query in dict.fromkeys(queries):
        extra_queries = query.strip().casefold() in ("procurement", "research", "curriculum")
        terms = sorted({processor.stemmer.stem(token)
                        for token in processor.tokenize(query) if token not in stopwords})
        matches = set()
        for term in terms:
            matches.update(index["index"].get(term, {}).get("postings", {}))
        documents = []
        for doc_id in sorted(matches, key=int):
            document = index["documents"][doc_id]
            documents.append({"doc_id": doc_id, **document})
            if not extra_queries:
                memberships[doc_id].append(query)
        collections[query] = {"terms": terms,
                              "count": len(documents), "documents": documents}

    combined = [{"doc_id": doc_id, "title": index["documents"][doc_id]["title"],
                 "url": index["documents"][doc_id]["url"], "queries": memberships[doc_id]}
                for doc_id in sorted(memberships, key=int)]

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    files = dict(collections)
    files["My-collection"] = {"count": len(combined), "documents": combined}
    for name, data in files.items():
        filename = "-".join(processor.tokenize(name)) + ".json"
        if name == "My-collection":
            filename = name + ".json"
        else:
            data = {"count": data["count"], "terms": data["terms"],
                    "doc_ids": [doc["doc_id"] for doc in data["documents"]]}
        with (output_dir / filename).open("w", encoding="utf-8") as stream:
            json.dump(data, stream, ensure_ascii=False, indent=2)


def save_rankings(result, output_dir):
    if result["parameters"]["k"] not in RANKING_K_VALUES:
        return
    rankings = {}
    for label in CLASSES:
        documents = [doc for doc in result["documents"] if doc["predicted_class"] == label]
        entry = {}
        selected = {}
        for field, descending in [("tfidf_score", True), ("cosine_distance", False)]:
            ordered = sorted(documents, key=lambda doc: (
                -doc[field] if descending else doc[field], int(doc["doc_id"]),
            ))[:10]
            entry[field] = [doc["doc_id"] for doc in ordered]
            selected.update({doc["doc_id"]: {
                "tfidf_score": doc["tfidf_score"], "cosine_distance": doc["cosine_distance"],
            } for doc in ordered})
        entry["scores"] = selected
        rankings[label] = entry
    path = Path(output_dir) / "top-10-documents.json"
    saved = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    saved[str(result["parameters"]["k"])] = rankings
    with path.open("w", encoding="utf-8") as stream:
        json.dump(saved, stream, ensure_ascii=False, indent=2)
    return rankings


def classify_collection(index, collection, seed_dir, output_dir, neighbors=2, pseudo_labels=None):
    if not (1 <= neighbors <= 10 or (neighbors > 10 and neighbors % 5 == 0)):
        raise ValueError("k must be 1 to 10, or a larger multiple of 5")
    pseudo_labels = dict(pseudo_labels or {})
    if neighbors > 5 and Counter(pseudo_labels.values()) != {
        label: (neighbors - 1) // 5 for label in CLASSES
    }:
        raise ValueError("Larger k runs require an equal number of distinct pseudo-labels per class")

    documents = collection["documents"]
    result = {
        "parameters": {"k": neighbors, "metric": "cosine", "weights": "distance",
                       "training_samples": len(CLASSES) + len(pseudo_labels),
                       "pseudo_labeled_samples": len(pseudo_labels), "tfidf_fit": "My-collection",
                       "normalization": "l2"},
        "count": len(documents),
        "pseudo_labels": pseudo_labels,
        "class_counts": {label: 0 for label in CLASSES},
        "documents": [],
    }
    if documents:
        counts = {doc["doc_id"]: {} for doc in documents}
        for doc in documents:
            if index["documents"][doc["doc_id"]]["url"] != doc["url"]:
                raise ValueError("My-collection does not match the current index; rerun retrieval")
        for term, entry in index["index"].items():
            for doc_id, frequency in entry["postings"].items():
                if doc_id in counts:
                    counts[doc_id][term] = frequency

        processor = TextProcessor()
        stopwords = set(index.get("stopwords", index["metadata"].get("stopwords", [])))
        seed_counts = []
        for label in CLASSES:
            text = (Path(seed_dir) / f"{label}.txt").read_text(encoding="utf-8")
            seed_counts.append(Counter(processor.stemmer.stem(token)
                                       for token in processor.tokenize(text) if token not in stopwords))

        vectorizer = DictVectorizer()
        document_counts = vectorizer.fit_transform([counts[doc["doc_id"]] for doc in documents])
        if document_counts.shape[1] == 0 or (document_counts.getnnz(axis=1) == 0).any():
            raise ValueError("Some collection documents have no indexed terms for classification")
        tfidf = TfidfTransformer(norm=None)
        document_tfidf = tfidf.fit_transform(document_counts)
        seed_tfidf = tfidf.transform(vectorizer.transform(seed_counts))
        document_vectors = normalize(document_tfidf)
        seed_vectors = normalize(seed_tfidf)
        if (seed_vectors.getnnz(axis=1) == 0).any():
            raise ValueError("A seed has no vocabulary overlap with My-collection")

        row_by_id = {doc["doc_id"]: row for row, doc in enumerate(documents)}
        training_labels = CLASSES + list(pseudo_labels.values())
        result["parameters"]["training_samples_per_class"] = dict(Counter(training_labels))
        training_ids = [None] * len(CLASSES) + list(pseudo_labels)
        training_vectors = seed_vectors
        if pseudo_labels:
            training_vectors = vstack([
                seed_vectors, document_vectors[[row_by_id[doc_id] for doc_id in pseudo_labels]],
            ], format="csr")
        remaining = [row for row, doc in enumerate(documents) if doc["doc_id"] not in pseudo_labels]
        model = KNeighborsClassifier(n_neighbors=neighbors, metric="cosine",
                                    weights="distance", algorithm="brute")
        model.fit(training_vectors, training_labels)
        predictions = {}
        neighbors_by_row = {}
        if remaining:
            predicted = model.predict(document_vectors[remaining])
            distances, nearest = model.kneighbors(document_vectors[remaining])
            for row, prediction, row_distances, row_nearest in zip(remaining, predicted, distances, nearest):
                predictions[row] = prediction
                neighbors_by_row[row] = [{
                    "class": training_labels[int(neighbor)],
                    "doc_id": training_ids[int(neighbor)],
                    "source": "seed" if training_ids[int(neighbor)] is None else "pseudo_label",
                    "cosine_distance": float(distance),
                } for neighbor, distance in zip(row_nearest, row_distances)]
        tfidf_scores = (document_tfidf @ seed_tfidf.T).toarray()
        seed_distances = cosine_distances(document_vectors, seed_vectors)
        for row, document in enumerate(documents):
            promoted = document["doc_id"] in pseudo_labels
            prediction = pseudo_labels[document["doc_id"]] if promoted else predictions[row]
            result["class_counts"][prediction] += 1
            result["documents"].append({
                **document, "predicted_class": prediction,
                "label_source": "k5_pseudo_label" if promoted else "knn_prediction",
                "used_for_training": promoted,
                "tfidf_score": float(tfidf_scores[row, CLASSES.index(prediction)]),
                "cosine_distance": float(seed_distances[row, CLASSES.index(prediction)]),
                "neighbors": neighbors_by_row.get(row, []),
            })

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    closest_documents = {}
    for label in CLASSES:
        closest = sorted(
            (doc for doc in result["documents"] if doc["predicted_class"] == label),
            key=lambda doc: (doc["cosine_distance"], int(doc["doc_id"])),
        )[:2]
        closest_documents[label] = [
            {"doc_id": doc["doc_id"], "url": doc["url"],
             "tfidf_score": doc["tfidf_score"],
             "cosine_distance": doc["cosine_distance"]} for doc in closest
        ]
    saved = {
        "k": neighbors, "metric": "cosine", "weights": "distance",
        "training_samples": result["parameters"]["training_samples"],
        "class_counts": result["class_counts"], "pseudo_labels": pseudo_labels,
        "predictions": {doc["doc_id"]: doc["predicted_class"] for doc in result["documents"]},
        "closest_documents": closest_documents,
    }
    path = output_dir / f"knn-k{neighbors}.json"
    with path.open("w", encoding="utf-8") as stream:
        json.dump(saved, stream, ensure_ascii=False, indent=2)
    if neighbors == 5 and not pseudo_labels:
        pools = {label: [doc["doc_id"] for doc in result["documents"] if doc["predicted_class"] == label]
                 for label in CLASSES}
        with (output_dir / "pseudo-labeling.json").open("w", encoding="utf-8") as stream:
            json.dump({"source_k": 5, "pools": pools, "blocked_runs": {}}, stream, ensure_ascii=False, indent=2)
    save_rankings(result, output_dir)
    return result


def run_experiments(index, collection, seed_dir, output_dir, requested):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for filename in ["knn-results.json", "top-10-documents.json", "pseudo-labeling.json"]:
        (output_dir / filename).unlink(missing_ok=True)
    for path in output_dir.glob("knn-k*.json"):
        if path.stem.removeprefix("knn-k").isdigit():
            path.unlink()
    runs = set(requested)
    if max(runs) > 5:
        runs.update(range(5, max(10, max(runs)) + 1, 5))
    pools = {}
    results = []
    stages = []
    for k in sorted(runs):
        pseudo_labels = {}
        if k > 5:
            needed = (k - 1) // 5
            missing = {label: needed - len(pools[label]) for label in CLASSES if len(pools[label]) < needed}
            stage = {"k": k, "training_samples": 5 * (needed + 1),
                     "required_added_per_class": needed, "missing_per_class": missing}
            stages.append(stage)
            if missing:
                stage["status"] = "blocked_insufficient_candidates"
                print(f"Skipping k={k}: insufficient k=5 candidates: {missing}")
                continue
            pseudo_labels = {doc["doc_id"]: label for label in CLASSES for doc in pools[label][:needed]}
            stage.update({"status": "completed", "selected_documents": pseudo_labels})
        result = classify_collection(index, collection, seed_dir, output_dir, k, pseudo_labels)
        results.append(result)
        if k == 5:
            pools = {label: [doc for doc in result["documents"] if doc["predicted_class"] == label]
                     for label in CLASSES}
    if stages:
        with (Path(output_dir) / "pseudo-labeling.json").open("w", encoding="utf-8") as stream:
            json.dump({"source_k": 5,
                       "pools": {label: [doc["doc_id"] for doc in docs] for label, docs in pools.items()},
                       "blocked_runs": {str(stage["k"]): stage["missing_per_class"]
                                        for stage in stages if stage["missing_per_class"]}},
                      stream, ensure_ascii=False, indent=2)
    return results


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-pages", type=positive_int, default=project_settings.MAX_PAGES)
    args = parser.parse_args()
    settings = Settings()
    settings.setmodule(project_settings, priority="project")
    settings.set("SPIDER_MODULES", ["project2.project2.spiders"], priority="project")
    settings.set("MAX_PAGES", args.max_pages, priority="cmdline")
    process = CrawlerProcess(settings)
    process.crawl(ConcordiaSpider)
    process.start()

    index = json.loads(Path(settings["INDEX_FILE"]).read_text(encoding="utf-8"))
    retrieve_collections(index, QUERIES, OUTPUT_DIR)

    collection = json.loads((OUTPUT_DIR / "My-collection.json").read_text(encoding="utf-8"))
    for result in run_experiments(index, collection, SEED_DIR, OUTPUT_DIR, EXPERIMENT_K_VALUES):
        neighbors = result["parameters"]["k"]
        print(f"k={neighbors}")
        for label, count in result["class_counts"].items():
            print(f"{label}: {count}")

if __name__ == "__main__":
    main()
