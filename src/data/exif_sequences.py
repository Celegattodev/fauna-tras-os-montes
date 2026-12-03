from datetime import datetime
from pathlib import Path
from PIL import Image, ExifTags
import pandas as pd


def extrair_data_exif(caminho_imagem: Path) -> datetime | None:
    """Extrai a data e hora original (DateTimeOriginal) dos metadados EXIF."""
    try:
        with Image.open(caminho_imagem) as img:
            exif_data = img._getexif()
            if not exif_data:
                return None
            for tag_id, valor in exif_data.items():
                tag = ExifTags.TAGS.get(tag_id, tag_id)
                if tag == "DateTimeOriginal":
                    return datetime.strptime(valor, "%Y:%m:%d %H:%M:%S")
    except Exception:
        return None
    return None


def agrupar_por_sequencias(df: pd.DataFrame, intervalo_seg: int = 30) -> pd.DataFrame:
    """Agrupa disparos consecutivos da mesma câmara numa única sequência (burst)."""
    df = df.sort_values(by=["station_id", "timestamp"]).reset_index(drop=True)
    diff = df.groupby("station_id")["timestamp"].diff().dt.total_seconds()
    nova_seq = (diff.isna()) | (diff > intervalo_seg)
    df["sequence_id"] = nova_seq.cumsum()
    return df
