import json
import logging
import argparse
from helpers import get_requests_dir,get_instances_dir
import pandas as pd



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
    # parser.add_argument(
    #     "-t", "--max_completion_tokens",
    #     required=True,
    #     type=int,
    #     help="maximum number of tokens to generate"
    # )
    # parser.add_argument(
    #     "-r", "--reasoning_effort",
    #     required=True,
    #     type=str,
    #     help="reasoning effort (minimal, low, medium, high)"
    # )
    args = parser.parse_args()

    requests_dir=get_requests_dir(args.exp_name)
    inst_dir=get_instances_dir(args.exp_name)
    messages=[]
    for inst in sorted(list(inst_dir.glob("*"))):
        df=pd.read_csv(inst/"table.csv")
        content=""
        anchor=df.iloc[[0]].to_dict()
        anchor_id=anchor["id_left"][0]
        anchor=anchor["record_left"][0]
        for _,r in df.iterrows():
            content+=f",Record[{r["id_right"]}]:\n {r["record_right"]}\n"

        content=f"You will run a sequential comparison tournament and at the end a matching between the winner and the anchor.\n\nRules:\n- Compare First Record vs 2nd Record from the list and select a winner.\n- Compare the winner with 3rd Record.\n- Continue until all records are compared.\n- Use the same criteria consistently. At the end check if the winner and the anchor refer to the same real-world entity? Answer Yes if they do, No if they do not\n\nReturn:\nThe final winner's Record ID;Matching Answer ex.:16;Yes\nAnchor:\n{anchor}\nRecords:\n"+content
        m = {
              "messages": [
                {
                  "role": "user",
                  "content": content
                }
              ],
              "model": "gpt-5-mini-2025-08-07",
              "max_completion_tokens": 4000,
              "reasoning_effort": "medium",
            }
        messages.append((anchor_id,m))

    for (id_l,m) in messages:
        req_dir=requests_dir.joinpath(f"{id_l}_tournament.json")
        with open(req_dir,"w",encoding='utf-8') as f:
            json.dump(m,f,ensure_ascii=False,indent=4)