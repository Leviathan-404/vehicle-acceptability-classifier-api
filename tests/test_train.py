from src.training import (
    load_data,
    prepare_data,
    build_preprocessor,
    build_pipeline,
    evaluate,
)
from src.config import FEATURES
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
import pandas as pd
import pytest


@pytest.fixture
def file_path():
    return "data/car.data"


@pytest.fixture
def dataframe(file_path):
    data = load_data(file_path)
    return data


def test_load_data(file_path):
    df = load_data(file_path)
    assert isinstance(df, pd.DataFrame)


def test_prepare_data(dataframe):
    X_train, X_test, y_train, y_test = prepare_data(dataframe)
    assert len(X_train) + len(X_test) == len(dataframe)
    assert len(X_train) == len(y_train)
    assert len(X_test) == len(y_test)
    assert list(X_train.columns) == FEATURES
    assert list(X_test.columns) == FEATURES
    assert not y_train.isna().any()
    assert not y_test.isna().any()


def test_build_preprocessor(dataframe):
    transformer = build_preprocessor()
    assert isinstance(transformer, ColumnTransformer)
    sample = dataframe[FEATURES].head(5)
    transformed = transformer.fit_transform(sample)
    assert transformed.shape[0] == len(sample)


def test_build_pipeline(dataframe):
    c_trans = build_preprocessor()
    pipe = build_pipeline(c_trans)
    assert isinstance(pipe, Pipeline)
    X_train, X_test, y_train, _ = prepare_data(dataframe)
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    assert len(y_pred) == len(X_test)


def test_evaluate(dataframe, capsys):
    X_train, _, y_train, y_test = prepare_data(dataframe)
    transformer = build_preprocessor()
    pipe = build_pipeline(transformer)
    pipe.fit(X_train, y_train)
    result = evaluate(pipe, X_train, y_train)
    captured = capsys.readouterr()
    assert len(captured.out) > 0
