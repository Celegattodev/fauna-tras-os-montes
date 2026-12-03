from pathlib import Path
from PIL import Image


def recortar_deteccao(
    caminho_img: Path,
    bbox_norm: list[float],
    caminho_saida: Path,
    padding: float = 0.05
) -> bool:
    """
    Recorta uma deteção a partir das coordenadas normalizadas do MegaDetector
    [x_min, y_min, largura, altura] e guarda a imagem recortada.
    """
    try:
        with Image.open(caminho_img) as img:
            img = img.convert("RGB")
            w_img, h_img = img.size
            x, y, w, h = bbox_norm

            # Aplica margem de contexto (padding)
            pad_w = w * padding
            pad_h = h * padding

            left = max(0, int((x - pad_w) * w_img))
            top = max(0, int((y - pad_h) * h_img))
            right = min(w_img, int((x + w + pad_w) * w_img))
            bottom = min(h_img, int((y + h + pad_h) * h_img))

            if right <= left or bottom <= top:
                return False

            recorte = img.crop((left, top, right, bottom))
            caminho_saida.parent.mkdir(parents=True, exist_ok=True)
            recorte.save(caminho_saida, quality=95)
            return True
    except Exception as e:
        print(f"Erro ao recortar {caminho_img}: {e}")
        return False
