# AIDM 2025 - LLMs for Data Engineering

## Submission

* **The reproducibility study** is implemented primarily in `steps/prepare_requests.py` and `steps/prepare_comparisons_bubble.py`, which generate the baseline prompts for Standard Matching, 6-Shot Matching (using a BM25 retriever), Record Selection, and Pairwise Comparisons. The evaluation logic for these baselines is located in `steps/evaluation_with_newapp.py`.


* **My own approach** is implemented in `steps/my_approach.py`. It utilizes a "Sequential Comparison Tournament" strategy, where records are compared iteratively against a winner, and the final tournament winner is matched against the anchor entity.

## Setup

Make sure you have [**Python 3.13**](https://www.python.org) installed.

Create a virtual environment (it must be named venv), activate it, and install the dependencies:
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Running the Experiments

To run the experiments, execute the reproduction script from the project root directory:

```bash
bash reproduce.sh
```


### Experiment Automation

The entire pipeline is orchestrated via reproduce.sh. This script automatically iterates over 7 datasets (e.g., Amazon-Google, DBLP-ACM, Walmart-Amazon). It tracks completed steps in a completed_steps.txt file to prevent redundant processing. If you need to force a rerun of a specific step, simply delete its corresponding line from completed_steps.txt.

## Procedure and Pipeline Steps

The code is organized along the data pipeline described below. Each step is a parameterized Python script located in the steps/ directory.

### 1. Download the Dataset

Implemented in steps/download.py. The output is placed in data/download/.
Note: I uploaded the provided zip file to my Google Drive and configured the script to download and extract it directly from there.

### 2. Preprocess the Dataset

Implemented in steps/preprocess.py. The script reads the downloaded CSV files and samples a specific number of instances (e.g., 400 rows) for evaluation. The output is placed in data/<exp-name>/instances/, generating sequentially numbered directories containing table.csv files for each instance.

### 3. Prepare API Requests

Transforming instances into LLM prompts is split across several files depending on the approach:

* `steps/prepare_requests.py`: Generates baseline requests (Standard Matching, 6-Shot Match, Selection, and basic Comparison).

* `steps/prepare_comparisons_bubble.py`: Prepares sequential pairwise comparison prompts.

* `steps/my_approach.py`: Generates the prompts for my custom Tournament approach.

All output is saved as valid OpenAI API JSON requests in `data/<exp-name>/requests`. I restrict the models accessed to gpt-5-mini-2025-08-07.

### 4. Execute API Requests

Implemented in `steps/execute_requests.py`. This script manages concurrent API calls (using threading) to manage token budgets.

* **Caching:** Responses are hashed and cached locally in data/openai_cache to save time and API costs on subsequent runs.

* **Note:** You must add your secret username in line 20 of the script before running.
The resulting responses are placed in data/<exp-name>/responses.

### 5. Quantitative Evaluation & Plotting

Implemented in `steps/evaluation_with_newapp.py` and `steps/plot.py`.

* **Evaluation:** The evaluation script parses the LLM JSON responses, compares them against the ground truth labels, and calculates F1 Scores and estimated API costs for all five approaches. Results are saved to `data/<exp-name>/results/results_modified_app.json`.

* **Plotting:** The plotting script aggregates the JSON results across all tested datasets, stores it in `plot.csv`, and uses `matplotlib` to generate comparison charts (compare-vs-tournament.png), plotting F1 scores and execution costs side-by-side to highlight the trade-offs of each approach.