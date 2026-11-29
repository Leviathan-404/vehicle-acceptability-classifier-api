# Importing essential libraries
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
import logging
import joblib
from pathlib import Path
from sklearn.metrics import classification_report
from sklearn.model_selection import cross_val_score, cross_val_predict

FEATURES = ["buying", "maint", "doors", "persons", "lug_boot", "safety"]
CATEGORIES = [
    ["low", "med", "high", "vhigh"],
    ["low", "med", "high", "vhigh"],
    ["2", "3", "4", "5more"],
    ["2", "4", "more"],
    ["small", "med", "big"],
    ["low", "med", "high"],
]
CLASS_MAPPING = {"unacc": 0, "acc": 1, "good": 2, "vgood": 3}
names = sorted(CLASS_MAPPING, key=CLASS_MAPPING.get)

logger = logging.getLogger(__name__)


# Creating the loading function
def load_data(file_path: Path):
    """Loads the raw csv into a pandas dataframe"""
    df = pd.read_csv(file_path, header=None)
    logger.info("File loaded successfully")
    # Giving the dataframe the appropriate column names
    df.columns = ["buying", "maint", "doors", "persons", "lug_boot", "safety", "class"]
    return df


def prepare_data(df: pd.DataFrame):
    """This handles manual mapping of the target class and train/test splitting"""
    logger.info("Preparing and processing the data")
    # Splitting the dataset into feature and target columns
    X = df.drop(columns=["class"])
    y = df["class"]
    y = y.map(CLASS_MAPPING)

    # Splitting the dataset into training and testing sets beforehand to avoid data leakage during the encoding process
    logger.info("Splitting the data into training and testing sets")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    return X_train, X_test, y_train, y_test


def build_preprocessor():
    # Placing the ordinal encoder into the column transformer
    logger.info("Building the encoder inside the column transformer")
    ct = ColumnTransformer(
        [
            (
                "encoder",
                OrdinalEncoder(categories=CATEGORIES),
                FEATURES,
            )
        ],
        remainder="passthrough",
    )
    return ct


def build_pipeline(ct: ColumnTransformer):

    # Building the neural network model
    logger.info("Building the neural network model")
    neural_network = MLPClassifier(
        solver="adam",
        shuffle=True,
        max_iter=500,
        alpha=0.001,
        hidden_layer_sizes=(100, 50),
        learning_rate_init=0.01,
        early_stopping=True,
        random_state=42,
    )

    # Creating a pipeline to streamline the preprocessing and model training process
    logger.info(
        "Building the pipeline to encompass the preprocessing and model training process"
    )
    pipeline = Pipeline(
        steps=[
            ("column_transformer", ct),
            ("scaler", StandardScaler()),
            ("model", neural_network),
        ],
        verbose=True,
    )
    return pipeline


def evaluate(pipeline, X_train, y_train):
    # Splitting the training data into training and validation sets to evaluate the model's performance during training
    logger.info("Stratifying the datasets so each class is represented")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(
        pipeline, X_train, y_train, cv=cv, n_jobs=-1, scoring="balanced_accuracy"
    )
    print(f"Balanced Accuracy Per Fold: {np.round(cv_scores, 4)}")
    print(f"Mean Balanced Accuracy: {cv_scores.mean():.4f}")
    y_pred = cross_val_predict(pipeline, X_train, y_train, cv=cv, n_jobs=-1)
    target_name = names
    print(
        f"Cross Validation Set Classification Report:\n{classification_report(y_train, y_pred, target_names=target_name)}"
    )


def train_and_save(file_path: Path, model_dir: Path = Path("models")):
    read_data = load_data(file_path)
    X_train, X_test, y_train, y_test = prepare_data(read_data)
    transformer = build_preprocessor()
    pipe = build_pipeline(transformer)
    evaluate(pipe, X_train, y_train)
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    print(
        f"Test Set Classification: {classification_report(y_test, y_pred, target_names=names)}"
    )
    model_dir.mkdir(parents=True, exist_ok=True)
    pipeline_path = model_dir / "car_pipeline.pkl"
    joblib.dump(pipe, pipeline_path)
    logger.info("Saved the pipeline to %s", pipeline_path)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    train_and_save(Path("data/car.data"))
