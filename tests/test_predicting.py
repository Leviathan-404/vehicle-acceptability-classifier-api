from src.predicting import load_model, prepare_input, predict
from src.config import FEATURES
from sklearn.pipeline import Pipeline
import pandas as pd
import pytest


@pytest.fixture
def car_sample():
    return {
        "buying": "low",
        "maint": "low",
        "doors": "4",
        "persons": "4",
        "lug_boot": "small",
        "safety": "low",
    }


@pytest.fixture
def pipeline():
    # Test to check if the pipeline containing the model is loaded
    pipeline = load_model()
    return pipeline


@pytest.fixture
def car_df(car_sample: dict):
    data_frame = prepare_input(car_sample)
    return data_frame


def test_predict(pipeline: Pipeline, car_df: pd.DataFrame):
    result = predict(pipeline, car_df)
    assert isinstance(result, dict)
    assert "Prediction" in result
    assert "Probability" in result
    assert len(result["Prediction"]) == len(car_df)
    assert len(result["Probability"]) == len(pipeline.classes_)
    assert pytest.approx(sum(result["Probability"]), rel=1e-5) == 1.0
