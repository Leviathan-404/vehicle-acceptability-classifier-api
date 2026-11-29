# Importing variables from predefined files
from src.config import FEATURES, CLASS_MAPPING

# Importing essential libraries
import logging
import joblib
import pandas as pd

logger = logging.getLogger(__name__)

logging.basicConfig(level=logging.INFO)

MODEL_PATH = "models/car_pipeline.pkl"
LABELS = {value: key for key, value in CLASS_MAPPING.items()}


def load_model():
    # Loading the pipeline
    logger.info("Loading the pipeline")
    car_pipeline = joblib.load(MODEL_PATH)
    logger.info("Pipeline Successfully Loaded")
    return car_pipeline


def prepare_input(car_data: dict):
    # Example: sample_car = {
    # "buying": "low",
    # "maint": "med",
    # "doors": "4",
    # "persons": "4",
    # "lug_boot": "big",
    # "safety": "high"}
    logger.info("Transforming the dictionary into a dataframe")
    data_df = pd.DataFrame([car_data], columns=FEATURES)
    logger.info("Dictionary Transformation Successful")
    return data_df


def predict(pipeline, data_df: pd.DataFrame):
    logger.info("Prediction Commencing")
    y_pred = pipeline.predict(data_df)
    logger.info("Prediction Completed")
    y_pred_proba = pipeline.predict_proba(data_df)
    logger.info("Probability of the Prediction Computed")
    pred_id = int(y_pred[0])
    label = LABELS[pred_id]
    return {
        "Prediction": y_pred,
        "label": label,
        "Probability": y_pred_proba[0].tolist(),
    }
