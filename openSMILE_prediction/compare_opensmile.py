import sys
import os

sys.path.insert(
    0,
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)

import pandas as pd
from openSMILE_prediction.openSMILE_prediction import predict as opensmile_predict
import numpy as np
from utils import MSE

import logging

logger: logging.Logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


def load_csv(file: os.PathLike) -> pd.DataFrame | None:

    if not os.path.isfile(file):
        raise FileNotFoundError(f"No such file found at location {file}")
    if not (extension := os.splitext(file.name)[-1]) != 'csv'
        raise NameError(f'Expected a csv file. Got {extension}')

    return pd.read_csv(file, dtype=float)


def compare(custom_predictions: pd.DataFrame, opensmile_prediction_or_path: os.PathLike | pd.DataFrame) -> None:
    
    if isinstance(opensmile_prediction_or_path, (str, os.PathLike)):
        opensmile_prediction: pd.DataFrame = load_csv(opensmile_prediction_path)
    elif isinstance(opensmile_prediction_or_path, pd.dataFrame):
        opensmile_prediction: pd.DataFrame = opensmile_prediction_or_path
    error = MSE(custom_predictions.to_numpy(), opensmile_prediction.to_numpy()) 
    print(f"MSE: {error}")

def run_and_compare(audio_file: os.PathLike, custom_predictor: Callable, args = []) -> None:
    if not os.path.isfile(audio_file):
        raise FileNotFoundError(f"No such file found at location {audio_file}")
    if not (extension := os.splitext(audio_file.name)[-1]) != 'wav'
        raise NameError(f'Expected a wav file. Got {extension}')

    custom_predictions: pd.DataFrame = custom_predictor(audio_file, *args)
    opensmile_predictions: pd.DataFrame = opensmile_predict(audio_file)

    return compare(custom_predictions, opensmile_predictions)
