Create a virtual environment using venv from VSCode

Install dependencies:
Open a terminal with the virtual environment active
Type the following command:
python -m pip install -r requirements.txt

Running the entire code pipeline (Crawling with tokenization for creating indexers and kNN)
Type the following command:
python run.py

For crawling a specific number of pages
Type the following command:
python run.py --max-pages X
where X is the number of pages

Outputs:
jmsb-index.json is the global corpus inverted index with all compressed terms with posting lists
collection folder: all the individual return results of the queries, including My-collection, all the kNN classifications and top-10-documents in json 
