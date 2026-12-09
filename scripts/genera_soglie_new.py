import numpy
import polars as pl
import json
import datetime
from pathlib import Path

GRID = np.arange(1, 101)         
SAT_FRAC = 0.9           

STANDARD = [("HeadPoseYawFrontal", 5.0, "turned_icao"),
            ("HeadPosePitchFrontal", 5.0, "pitch_icao"),
            ("HeadPoseRollFrontal", 8.0, "roll_icao")]

SUBJECT_PHRASES = {
    
}

# leggiamo i dataset che mi servono con i relativi Path momentanei
# subjects: feret ,cfd, TONO
# per ogni dataset devo leggerlo e pulirlo
def clean_df(df):
    df = df.with_columns(
        pl.when(pl.col(col) == -1)
          .then(None)
          .otherwise(pl.col(col))
          .alias(col)
        for col in df.columns
    )

    # Mantiene la riga se almeno uno scalar è valido
    return df.filter(
        pl.any_horizontal(
            pl.col(col).is_not_null()
            for col in df.columns
        )
    )


def read_csv_scalar(path, sep):
    df = pl.read_csv(
        path,
        separator=sep,
        infer_schema_length=None,
    )
    scalar_columns = [
        col for col in df.columns
        if col.endswith(".scalar")
    ]
    df = df.select(["Filename", *scalar_columns])
    df = df.with_columns(
        pl.col("Filename")
          .str.replace_all(r"\\", "/")
          .str.split("/")
          .list.last()
          .alias("Filename")
    )
    return clean_df(df)
    
ALL_FERET_PATH = Path('../data/feret/OFIQ')
ALL_CFD_PATH = Path('../data/cfd/OFIQ')
ALL_TONO_PATH = Path('../data/tono/OFIQ')

# Usata per feret e cfd anche se li posso unire a mano
def read_all_path(path,sep):
    df_list = []
    for p in path.glob("*csv"):
        feret_list.append(read_csv(p,sep))
    df = pl.concat(df_list, how="vertical_relaxed")
    return df

# per tono invece restituiamo i dataset che ci servono in base ad un filtro
def filter_from_path(path, sep, filter = None):
    df_dict = {}
    for p in path.glob(".csv"):
        if p.stem in filter:
            df_dict[p.stem] = read_csv(p,sep)
    return df_dict

