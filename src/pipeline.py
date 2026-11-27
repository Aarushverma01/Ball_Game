"""
Pipeline orchestration module for Premier League Football Analytics.
Executes analytical processing steps in sequence:
Step 1: Feature Engineering (build_all_features)
Subsequent steps will register clustering, prediction models, and opponent analytics.
"""

import logging
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from src.features import build_all_features
from src.models import run_clustering, train_predictor

logger = logging.getLogger(__name__)

# Registry of sequential pipeline steps: (step_name, callable)
PIPELINE_STEPS: List[Tuple[str, Callable]] = [
    ("Feature Engineering", build_all_features),
    ("Playing Style Clustering", run_clustering),
    ("Match Outcome Predictor", train_predictor),
]


def register_step(step_name: str, step_func: Callable) -> None:
    """
    Registers a new processing step to the pipeline.
    Allows future modules (clustering, prediction) to easily hook in.
    """
    PIPELINE_STEPS.append((step_name, step_func))
    logger.info(f"Registered pipeline step: '{step_name}'")


def run_pipeline(db_path: str | Path | None = None) -> List[Dict[str, str]]:
    """
    Executes all registered pipeline steps in order.
    Returns a list of status summaries for each step.
    """
    logger.info("=" * 60)
    logger.info(f"Starting analytics pipeline ({len(PIPELINE_STEPS)} steps registered)...")
    logger.info("=" * 60)

    results = []
    total_start = time.time()

    for idx, (step_name, step_func) in enumerate(PIPELINE_STEPS, 1):
        step_start = time.time()
        logger.info(f"[{idx}/{len(PIPELINE_STEPS)}] Running step: '{step_name}'...")
        try:
            step_func(db_path)
            duration = round(time.time() - step_start, 2)
            msg = f"Step '{step_name}' completed successfully in {duration}s."
            logger.info(f"[OK] {msg}")
            results.append({"step": step_name, "status": "success", "message": msg, "duration": duration})
        except Exception as e:
            duration = round(time.time() - step_start, 2)
            msg = f"Step '{step_name}' failed after {duration}s: {e}"
            logger.error(f"[ERROR] {msg}")
            results.append({"step": step_name, "status": "failed", "message": msg, "duration": duration})
            raise

    total_duration = round(time.time() - total_start, 2)
    logger.info(f"All pipeline steps completed successfully in {total_duration}s.")
    logger.info("=" * 60)
    return results


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    run_pipeline()

