
import logging
import os
from datetime import datetime


def get_logger(name: str, log_dir: str):
    os.makedirs(log_dir, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False

    fmt = logging.Formatter('[%(asctime)s] %(levelname)s - %(message)s')

    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    fp = os.path.join(log_dir, f'{name}_{ts}.log')
    fh = logging.FileHandler(fp, encoding='utf-8')
    fh.setLevel(logging.INFO)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    logger.info(f'Logging to: {fp}')
    return logger
