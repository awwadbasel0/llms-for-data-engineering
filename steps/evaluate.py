import json
from logging import exception
from pathlib import Path

from numpy.f2py.auxfuncs import throw_error

from helpers import *
import pandas as pd
import argparse
if __name__=="__main__":
    logging.basicConfig(format="[%(asctime)s][%(levelname)s] %(message)s", level=logging.INFO)

    parser = argparse.ArgumentParser(
        prog="evaluate",
        description="Evaluate the API responses."
    )
    parser.add_argument(
        "exp_name",
        help="name of the experiment"
    )
    args = parser.parse_args()


    responses_dir=get_responses_dir(args.exp_name,clear=False)
    results_dir=get_results_dir(args.exp_name,clear=True)
    inst_dir=get_instances_dir(args.exp_name)


    _model_cost_per_1m_tokens = {
            # https://openai.com/api/pricing/
            "gpt-3.5-turbo": {"prompt": 0.5, "completion": 1.5},
            "gpt-3.5-turbo-0125": {"prompt": 0.5, "completion": 1.5},
            "gpt-3.5-turbo-instruct": {"prompt": 1.5, "completion": 2.0},
            "gpt-4o-mini": {"prompt": 0.15, "completion": 0.60},
            "gpt-4o": {"prompt": 5, "completion": 15},
            "gpt-4o-2024-05-13": {"prompt": 5, "completion": 15},
            "gpt-4-turbo": {"prompt": 10, "completion": 30},
            "gpt-4-turbo-2024-04-09": {"prompt": 10, "completion": 30},
            "gpt-4": {"prompt": 30, "completion": 60},
            # https://platform.openai.com/docs/deprecations/
            "gpt-3.5-turbo-0301": {"prompt": 1.5, "completion": 2.0},
            "gpt-3.5-turbo-0613": {"prompt": 1.5, "completion": 2.0},
            "gpt-3.5-turbo-16k-0613": {"prompt": 3, "completion": 4.0},
            "gpt-3.5-turbo-1106": {"prompt": 1.0, "completion": 2.0},
            "gpt-5-mini":{"prompt": 0.25, "completion": 2.0},
        }
    truth_list=[]
    for inst in list(sorted(inst_dir.glob("*"))):
        df=pd.read_csv(inst.joinpath(f"table.csv"))
        res=df.query(f"label == {True}")
        try:
            truth=int(res["id_right"].values[0])
        except:
            truth=None
        truth_list.append((int(inst.name),truth))
    compare_results=[]
    match_results=[]
    sixshot_match_results=[]
    select_results=[]
    select_stats={"true_positives":0,"false_positives":0,"false_negatives":0,"true_negatives":0,"total_prompt_tokens":0,"total_completion_tokens":0}
    match_stats={"true_positives":0,"false_positives":0,"false_negatives":0,"true_negatives":0,"total_prompt_tokens":0,"total_completion_tokens":0}
    sixshot_match_stats={"true_positives":0,"false_positives":0,"false_negatives":0,"true_negatives":0,"total_prompt_tokens":0,"total_completion_tokens":0}
    compare_stats={"true_positives":0,"false_positives":0,"false_negatives":0,"true_negatives":0,"total_prompt_tokens":0,"total_completion_tokens":0}
    for response in list(sorted(responses_dir.glob("*.json"))):
        with open(response, "r", encoding="utf-8") as file:
            try:
                if response.name.__contains__("compare"):
                    print("A")
                res=json.load(file)
                content=res["choices"][0]["message"]["content"]
                content=None if content.strip() == "" or content is None else json.loads(content)["answer"]
                content= content if content in ['Yes','No','A','B'] else (int(content) if content is not None and content != 'null' and content != '' else None)
            except:
                continue
            # print(type(content),content)
            # json.loads(content)
            prompt_tokens=res["usage"]["prompt_tokens"]
            completion_tokens=res["usage"]["completion_tokens"]

            res_content={"content":content,"prompt_tokens":prompt_tokens,"completion_tokens":completion_tokens}
        split_name=response.name.replace(".json","").split("_")
        left_id=int(split_name[0])
        if response.name.__contains__("select"):
            select_results.append((left_id,content,prompt_tokens,completion_tokens))
        elif response.name.__contains__("sixshotmatch"):
            right_id = int(split_name[2])
            sixshot_match_results.append(
                (left_id, right_id, True if content == "Yes" else False, prompt_tokens, completion_tokens))
        elif response.name.__contains__("cmpmatch"):
            # split_compare=split_name[1].split("-")
            cmp_id=int(split_name[2])
            compare_results.append((left_id,cmp_id,True if content=="Yes" else False,prompt_tokens,completion_tokens))
        elif response.name.__contains__("match"):
            right_id=int(split_name[2])
            match_results.append((left_id,right_id,True if content=="Yes" else False,prompt_tokens,completion_tokens))
        elif response.name.__contains__("compare"):
            compare_stats["total_prompt_tokens"]+=prompt_tokens
            compare_stats["total_completion_tokens"]+=completion_tokens


    #select
    for res in select_results:
        left_id=res[0]
        truth=None
        select_stats["total_prompt_tokens"]+=res[2]
        select_stats["total_completion_tokens"]+=res[3]
        for t in truth_list:
            if t[0]==left_id:
                truth=t[1]
        if res[1] == truth:
            select_stats["true_positives"] += 1
        elif res[1] is not None and res[1] != truth:
            select_stats["false_positives"] += 1
        elif res[1] is None and truth is not None:
            select_stats["false_negatives"] += 1
        else:
            select_stats["true_negatives"] += 1

    for res in match_results:
        left_id=res[0]
        truth=None
        match_stats["total_prompt_tokens"]+=res[3]
        match_stats["total_completion_tokens"]+=res[4]
        for t in truth_list:
            if t[0]==left_id:
                truth=t[1]
        result=int(res[1])
        if result==truth and res[2]:
            match_stats["true_positives"]+=1
        elif result!=truth and res[2]:
            match_stats["false_positives"]+=1
        elif result==truth and not res[2]:
            match_stats["false_negatives"]+=1
        else:
            match_stats["true_negatives"]+=1

    for res in sixshot_match_results:
        left_id=res[0]
        truth=None
        sixshot_match_stats["total_prompt_tokens"]+=res[3]
        sixshot_match_stats["total_completion_tokens"]+=res[4]
        for t in truth_list:
            if t[0]==left_id:
                truth=t[1]
        # print(f"id:{left_id},lef:{res[1] if res[2] else None},right:{truth},{type(res[1])},{type(truth)}")
        result=int(res[1])
        if result==truth and res[2]:
            sixshot_match_stats["true_positives"]+=1
        elif result!=truth and res[2]:
            sixshot_match_stats["false_positives"]+=1
        elif result==truth and not res[2]:
            sixshot_match_stats["false_negatives"]+=1
        else:
            sixshot_match_stats["true_negatives"]+=1


    for res in compare_results:
        left_id=res[0]
        result=int(res[1])
        truth=None
        compare_stats["total_prompt_tokens"]+=res[3]
        compare_stats["total_completion_tokens"]+=res[4]
        for t in truth_list:
            if t[0]==left_id:
                truth=t[1]
                break
        # result=int(res[3]) if res[3] is not None else None
        if result==truth and res[2]:
            compare_stats["true_positives"]+=1
        elif result!=truth and res[2]:
            compare_stats["false_positives"]+=1
        elif result==truth and not res[2]:
            compare_stats["false_negatives"]+=1
        else:
            compare_stats["true_negatives"]+=1

        #:(
        # if truth in [res[1],res[2]]:
        #     if res[3] == truth:
        #        compare_stats["true_positives"] += 1
        #        compare_stats["true_negatives"] += 1
        #     else:
        #         compare_stats["false_negatives"] += 1
        #         compare_stats["false_positives"] += 1
        # else:
        #     compare_stats["false_positives"] += 1
        # if truth in [res[1],res[2]]:
        #     if result is None:
        #         compare_stats["false_negatives"] += 1
        #     else:
        #         if result == truth:
        #             compare_stats["true_positives"] += 1
        #         else:
        #             compare_stats["false_positives"] += 1
        # else:
        #     if result is None:
        #         compare_stats["true_negatives"] += 1
        #     else:
        #         compare_stats["false_positives"] += 1

    def calculate_f1(stats):
        return (2*stats["true_positives"])/((2*stats["true_positives"])+stats["false_positives"]+stats["false_negatives"])

    def calculate_cost(stats):
        return ((stats["total_prompt_tokens"]/1000000)*_model_cost_per_1m_tokens["gpt-5-mini"]["prompt"])+((stats["total_completion_tokens"]/1000000)*_model_cost_per_1m_tokens["gpt-5-mini"]["completion"])

    print(f"selection:\n F1:{calculate_f1(select_stats)}\n Cost:{calculate_cost(select_stats)}$")
    print(select_stats)
    print(f"matching:\n F1:{calculate_f1(match_stats)}\n Cost:{calculate_cost(match_stats)}$")
    print(match_stats)
    print(f"six_shot-matching:\n F1:{calculate_f1(sixshot_match_stats)}\n Cost:{calculate_cost(sixshot_match_stats)}$")
    print(sixshot_match_stats)
    print(f"comparing:\n F1:{calculate_f1(compare_stats)}\n Cost:{calculate_cost(compare_stats)}$")
    print(compare_stats)

    results={
            "selection":{
            "f1_score":calculate_f1(select_stats),
            "cost":calculate_cost(select_stats),
        },
        "matching": {
            "f1_score": calculate_f1(match_stats),
            "cost": calculate_cost(match_stats),
        },
        "six_shot-matching": {
            "f1_score": calculate_f1(sixshot_match_stats),
            "cost": calculate_cost(sixshot_match_stats),
        },
        "comparing": {
            "f1_score": calculate_f1(compare_stats),
            "cost": calculate_cost(compare_stats),
        }
    }

    with open(results_dir / "results.json", "w", encoding="utf-8") as file:
        json.dump(results, file,indent=4)

