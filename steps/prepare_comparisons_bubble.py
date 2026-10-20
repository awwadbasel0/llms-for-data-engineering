import argparse
import dataclasses
import datetime
import functools
import hashlib
import json
import logging
import pathlib
import threading
import time
from pathlib import Path
import pandas as pd
import tqdm
import os
from helpers import get_instances_dir,get_responses_dir, get_requests_dir,BM25_Retriever,prepare_example_messages
import requests
from tqdm.contrib.concurrent import thread_map
from execute_requests import Pair as exec_pair
from dotenv import load_dotenv
load_dotenv()

USER = os.getenv("API_USER", "YOUR_USER_KEY_HERE")
URL = os.getenv("API_URL", "https://api.example.com")
CACHE_PATH = pathlib.Path(os.path.dirname(__file__)).joinpath("../data/openai_cache").resolve()
@dataclasses.dataclass
class Record:
    ID:int
    record:str

@dataclasses.dataclass
class Pair:
    req_name:str
    request: dict
    response: dict | None = None
    choice:None=None

    @functools.cached_property
    def cache_path(self) -> pathlib.Path:
        pi=exec_pair(self.request)
        # return CACHE_PATH / f"{hashlib.sha256(bytes(json.dumps(self.request), 'utf-8')).hexdigest()}.json"
        return pi.cache_path
logger = logging.getLogger(__name__)
def execute_request(p):
    http_response = requests.post(
        url=URL + "/execute",
        json=p.request,
        headers={"Content-Type": "application/json"}
    )
    try:
        p.response = http_response.json()
    except:
        p.response = ""
    if http_response.status_code != 200:
        logger.warning(f"request failed: {http_response} {http_response.content}")
    else:
        with open(p.cache_path, "w", encoding="utf-8") as cache_file:
            json.dump({"request": p.request, "response": p.response}, cache_file, indent=4)
    try:
        content=p.response["choices"][0]["message"]["content"]
        p.choice = json.loads(content)["answer"]
    except:
        print(f"EMPTY RESPONSE{p.req_name}")

def compare_records(anchor,rec1,rec2,max_tokens,effort):
    compare_message = (
                f"Which of the following two records is more likely to refer to the same real-world entity as the given record? Answer with the corresponding record identifier A or B, don't include reasoning.\n"+ "Output in JSON format: \"{\\\"answer\\\": \\\"...\\\"}\""
                                                                                                                                                                                                                                       f"Given record:\n{anchor.record}\n"
                                                                                                                                                                                                                                       f"Record A:\n {rec1.record}\n"
                                                                                                                                                                                                                                       f"Record B:\n {rec2.record}\n")
    compare_request=({
        "messages": [
            {
                "role": "user",
                "content": compare_message
            }
        ],
        "model": "gpt-5-mini-2025-08-07",
        "max_completion_tokens": max_tokens,
        "reasoning_effort": effort,
        "user": USER,
        "seed": 248285
    })
    pair=Pair(f"{anchor.ID}_{rec1.ID}-compare-{rec2.ID}",compare_request)
    execute=True
    if pair.cache_path.is_file():
        with open(pair.cache_path, "r", encoding="utf-8") as cache_file:
            cached_pair = json.load(cache_file)
            if pair.request == cached_pair["request"]:
                pair.response = cached_pair["response"]
                try:
                    content = pair.response["choices"][0]["message"]["content"]
                    pair.choice = json.loads(content)["answer"]
                    print("[CACHED]")
                    execute=False
                except:
                    pass
    if execute:
        # print(f"[{datetime.datetime.now()}]")
        execute_request(pair)
        # print(f"[{pair.req_name} Executed][{datetime.datetime.now()}] ")
    try:
        if pair.choice is None:
            return None,None,None
        if "A" in pair.choice:
            return rec1,pair.req_name,pair.response
        elif "B" in pair.choice:
            return rec2,pair.req_name,pair.response
    except:
        print(f"EMPTY RESPONSE{pair.req_name}")
        print(pair.response)
        return None, None, None
    return None,pair.req_name,pair.response


def match_records(rec1,rec2,max_tokens,effort):
    match_message = ("Do these two records refer to the same real-world entity?"
                     " Answer Yes if they do, No if they do not, don't include reasoning.\n"+ "Output in JSON format: \"{\\\"answer\\\": \\\"...\\\"}\""
                                                                      f"Record(1): {rec1.record}\n"
                                                                      f"Record(2): {rec2.record}\n")
    return {
        "messages": [
            {
                "role": "user",
                "content": match_message
            }
        ],
        "model": "gpt-5-mini-2025-08-07",
        "max_completion_tokens": max_tokens,
        "reasoning_effort": effort
    }
if __name__ == '__main__':
    logging.basicConfig(format="[%(asctime)s][%(levelname)s] %(message)s", level=logging.INFO)

    parser = argparse.ArgumentParser(
        prog="prepare_requests",
        description="Prepare the API requests."
    )
    parser.add_argument(
        "exp_name",
        help="name of the experiment"
    )
    parser.add_argument(
        "-t", "--max_completion_tokens",
        required=True,
        type=int,
        help="maximum number of tokens to generate"
    )
    parser.add_argument(
        "-r", "--reasoning_effort",
        required=True,
        type=str,
        help="reasoning effort (minimal, low, medium, high)"
    )
    args = parser.parse_args()

    requests_dir=get_requests_dir(args.exp_name)
    response_dir=get_responses_dir(args.exp_name,clear=True)
    comp_pairs, reqs, req_names ={}, [], []
    inst_dir=get_instances_dir(args.exp_name)
    instances=list(sorted(inst_dir.glob("*/")))
    responses=[]
    matching_requests=[]
    # for inst in instances:
        #parse into objects
    def execute_it(instance):
        df=pd.read_csv(instance.joinpath("table.csv"))
        records=[]
        anchor_read=df.iloc[[0]].to_dict()
        # print(anchor_read)
        anchor=Record(anchor_read["id_left"][0],anchor_read["record_left"][0])
        for i in range(len(df.index)):
            read=df.iloc[[i]].to_dict()
            # print(read)
            records.append(Record(int(read["id_right"][i]),read["record_right"][i]))

        #compare records 1 by 1 to make less clutter
        top1=records[0]
        for (i,rec) in enumerate(records):
            if i==0:
                continue
            result,response_name,response=compare_records(anchor,top1,rec,args.max_completion_tokens,args.reasoning_effort)
            if result is not None:
                # print(f"trying{top1.ID}_{rec.ID}")
                responses.append((response_name,response))
                top1=result

        matching_requests.append((f"{anchor.ID}_cmpmatch_{top1.ID}",match_records(anchor,top1,args.max_completion_tokens,args.reasoning_effort)))

    tmap=thread_map(execute_it, instances,max_workers=10)
    #save responses
    for response_name,response in responses:
        res_path=response_dir.joinpath(response_name+".json")
        with open(res_path,"w",encoding='utf-8') as f:
            json.dump(response,f,indent=4)

    #save matching requests
    for request_name,request in matching_requests:
        req_path=requests_dir.joinpath(request_name+".json")
        with open(req_path,"w",encoding='utf-8') as f:
            json.dump(request,f,indent=4)

    http_response = requests.post(
        url=URL + "/budget",
        json={"user": USER},
        headers={"Content-Type": "application/json"}
    )
    if http_response.status_code != 200:
        logger.error(f"request failed: {http_response} {http_response.content}")
        http_response.raise_for_status()
    logger.info(f"remaining monthly token budget: {int(http_response.json()['budget'] * 100)}%")
