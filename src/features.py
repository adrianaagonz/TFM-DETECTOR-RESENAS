"""Funciones de texto compartidas por el entrenamiento (train_models.py) y la predicción (predict.py).
Están en un módulo aparte para que el modelo guardado con joblib se pueda volver a cargar."""
import re

import pandas as pd

# Nombres de los hoteles del corpus de Ott. En el modelo elegido se sustituyen por 'hotelname'
# para que aprenda "la reseña nombra al hotel" y no "la reseña nombra al Hilton".
HOTEL_WORDS = (r"\b(affinia|allegro|amalfi|ambassador|conrad|fairmont|hard ?rock|hilton|homewood|"
               r"hyatt|intercontinental|james|knickerbocker|millennium|monaco|omni|palmer|sheraton|sofitel|"
               r"swissotel|swiss[ôo]tel|talbott)\b")


def text_col(X: pd.DataFrame) -> pd.Series:
    return X["text"]


def masked_text_col(X: pd.DataFrame) -> pd.Series:
    return X["text"].str.replace(HOTEL_WORDS, " hotelname ", flags=re.I, regex=True)


def mask_business(text: str, business_name: str = "") -> str:
    """Para negocios que no están en el corpus: sustituye su nombre por 'hotelname' antes de puntuar."""
    if business_name.strip():
        text = re.sub(re.escape(business_name.strip()), " hotelname ", text, flags=re.I)
    return text
