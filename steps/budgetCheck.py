import requests
import logging

USER = "basel-awwad-5LKXBCmCBU9xRI9BkRowBL8mO3whSme1"  # TODO: replace with your secret key
URL = "http://runner-aidm.dm.informatik.tu-darmstadt.de:8080"

logger = logging.getLogger(__name__)

logging.basicConfig(format="[%(asctime)s][%(levelname)s] %(message)s", level=logging.INFO)

http_response = requests.post(
        url=URL + "/budget",
        json={"user": USER},
        headers={"Content-Type": "application/json"}
    )
if http_response.status_code != 200:
    logger.error(f"request failed: {http_response} {http_response.content}")
    http_response.raise_for_status()
logger.info(f"remaining monthly token budget: {int(http_response.json()['budget'] * 100)}%")