import logging
import os
import pathlib
import shutil

import pandas as pd
from rank_bm25 import BM25Okapi
logger = logging.getLogger(__name__)

class BM25_Retriever:
    """Retriever. using BM25"""
    def __init__(self,df: pd.DataFrame):
        self.docs_true=[]
        self.docs_false=[]
        self.doc_map_true=[]
        self.doc_map_false=[]
        for idx, row in df.iterrows():
            tokens = (row.record_left + " " + row.record_right).split(" ")
            if row["label"]:
                self.docs_true.append(tokens)
                self.doc_map_true.append({
                    "record_left": row.record_left,
                    "record_right": row.record_right,
                    "label": row.label
                })
            else:
                self.docs_false.append(tokens)
                self.doc_map_false.append( {
                    "record_left": row.record_left,
                    "record_right": row.record_right,
                    "label": row.label
                })
        self.bm_true=BM25Okapi(self.docs_true)
        self.bm_false=BM25Okapi(self.docs_false)

    def query(self,query: str,cutoff:int =3):
        '''
        Args:
            query: what to use to query the documents
            cutoff: number of true and false documents to return.

        Returns:
            an even sized list of row values
            containing equal amounts of true and false labeled rows
        '''
        tokens=query.split()
        top_true=self.bm_true.get_top_n(tokens,self.docs_true,n=cutoff)
        top_false=self.bm_false.get_top_n(tokens,self.docs_false,n=cutoff)
        results=[]
        for doc_tokens in top_true:
            idx=self.docs_true.index(doc_tokens)
            results.append(self.doc_map_true[idx])
        for doc_tokens in top_false:
            idx=self.docs_false.index(doc_tokens)
            results.append(self.doc_map_false[idx])
        return results

def make_match_content(example):
    return f"""Do the two entity records refer to the same real-world entity? Answer "Yes" if they do and "No" if they do not.
    
    Record 1: {example['record_left']}
    Record 2: {example['record_right']}
    """
def prepare_example_messages(examples):
    example_messages=[]
    for example in examples:
        example_messages.append({
                        "role": "user",
                        "content": make_match_content(example),
                    })
        example_messages.append({
                        "role": "assistant",
                        "content": "Yes" if example["label"] else "No",
                    })
    return example_messages

def _prepare_directory(exp_name: str | None, dir_name: str, clear: bool) -> pathlib.Path:
    path = get_data_dir()
    if exp_name is None:
        path = path / dir_name
    else:
        path = path / "experiments" / exp_name / dir_name
    if path.is_dir() and clear:
        shutil.rmtree(path)
    os.makedirs(path, exist_ok=True)
    return path


def get_data_dir() -> pathlib.Path:
    """Data directory.

    This path is the same for all experiments.

    Returns:
        A pathlib.Path to the directory.
    """
    path = pathlib.Path(os.path.dirname(__file__)).joinpath("../data/").resolve()
    os.makedirs(path, exist_ok=True)
    return path


def get_download_dir(clear: bool = False) -> pathlib.Path:
    """Directory in which to place the **downloaded data**.

    This path is the same for all experiments.

    Args:
        clear: Whether to clear the directory.

    Returns:
        A pathlib.Path to the directory.
    """
    return _prepare_directory(None, "download", clear)


def get_instances_dir(exp_name: str, clear: bool = False) -> pathlib.Path:
    """Directory in which to place the **preprocessed instances**.

    Args:
        exp_name: The name of the current experiment.
        clear: Whether to clear the directory.

    Returns:
        A pathlib.Path to the directory.
    """
    return _prepare_directory(exp_name, "instances", clear)


def get_requests_dir(exp_name: str, clear: bool = False) -> pathlib.Path:
    """Directory in which to place the **requests**.

    Args:
        exp_name: The name of the current experiment.
        clear: Whether to clear the directory.

    Returns:
        A pathlib.Path to the directory.
    """
    return _prepare_directory(exp_name, "requests", clear)


def get_responses_dir(exp_name: str, clear: bool = False) -> pathlib.Path:
    """Directory in which to place the **responses**.

    Args:
        exp_name: The name of the current experiment.
        clear: Whether to clear the directory.

    Returns:
        A pathlib.Path to the directory.
    """
    return _prepare_directory(exp_name, "responses", clear)


def get_results_dir(exp_name: str, clear: bool = False) -> pathlib.Path:
    """Directory in which to place the **results**.

    Args:
        exp_name: The name of the current experiment.
        clear: Whether to clear the directory.

    Returns:
        A pathlib.Path to the directory.
    """
    return _prepare_directory(exp_name, "results", clear)
