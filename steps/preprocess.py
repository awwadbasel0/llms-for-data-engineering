import argparse
import json
import logging
import random

import pandas as pd
import tqdm
import os
from helpers import get_download_dir, get_instances_dir, BM25_Retriever

logger = logging.getLogger(__name__)

if __name__ == '__main__':
    logging.basicConfig(format="[%(asctime)s][%(levelname)s] %(message)s", level=logging.INFO)

    parser = argparse.ArgumentParser(
        prog="preprocess",
        description="Preprocess the data to generate instances, creates instances of 10 rows"
    )
    parser.add_argument("exp_name", help="name of the experiment")
    parser.add_argument("csv_name",help="name of csv file")
    parser.add_argument("-n", "--num_instances", type=int, help="number of instances to sample")
    args = parser.parse_args()

    download_dir = get_download_dir()
    instances_dir = get_instances_dir(str(args.exp_name).replace(".csv",""), clear=True)


    #to do : ask about ,if expirement should only include 1 dataset :yes
    # and if when num_instances<unique left_ids if i should keep picking random :
    #also the purpose of trim_rows :removed
    #what should be evaluated
    # load tables
    table_path = download_dir.joinpath("tables/"+str(args.csv_name).replace(".csv","")+".csv")
    df=pd.read_csv(table_path)
    id_list=df.get("id_left").drop_duplicates().tolist()
    id_length=len(id_list)
    if args.num_instances is not None:
        if args.num_instances>len(id_list):
            exit(f"instances number bigger than existing instances in {args.csv_name}.csv")
        retrieved_instances=0
        retrieved_left_ids=[]
        with tqdm.tqdm(total=args.num_instances) as pbar:
            while retrieved_instances<args.num_instances and retrieved_instances<id_length:
                id_index=random.randint(0, len(id_list)-1)
                retrieved_left_ids.append(id_list[id_index])
                retrieved_instances+=1
                id_list.remove(id_list[id_index])
                instance_rows=df.query(f"id_left=={retrieved_left_ids[-1]}")
                instance_dir=instances_dir / f"{retrieved_left_ids[-1]}"
                instance_dir.mkdir()
                instance_rows.to_csv(instance_dir / "table.csv",index=False)
                pbar.update(1)