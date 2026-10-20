import argparse
import io
import logging
import os
import zipfile
import requests
from helpers import get_download_dir
# from steps.helpers import get_download_dir

logger = logging.getLogger(__name__)

if __name__ == '__main__':
    logging.basicConfig(format="[%(asctime)s][%(levelname)s] %(message)s", level=logging.INFO)

    parser = argparse.ArgumentParser(
        prog="download",
        description="Download the original dataset from the internet."
    )
    args = parser.parse_args()

    url = r"https://drive.usercontent.google.com/download?id=1s7H9a6ODkKa2v05QVwgrmzssTPGVLU1E&export=download&authuser=0"

    download_dir = get_download_dir(clear=True)


    logger.info(f"download and extract {url}")
    response = requests.get(url)
    zip_data = io.BytesIO(response.content)
    logger.info(f"Extracting contents to {download_dir}")
    filename=""
    with zipfile.ZipFile(zip_data, "r") as file:
        file.extractall(path=download_dir)

    os.rename(download_dir / "ComEM-Datasets", download_dir / "tables")

    logger.info("Download and extraction complete.")
