"""Log local do JARVIS.

Por privacidade, o log guarda erros, tempos e tamanhos, mas nunca o texto das conversas.
"""

import logging
from logging.handlers import RotatingFileHandler

from core.config import Config

MAX_BYTES = 1_000_000
BACKUP_COUNT = 3


def setup_logging(config: Config) -> None:
    config.log_file.parent.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(
        config.log_file, maxBytes=MAX_BYTES, backupCount=BACKUP_COUNT, encoding="utf-8"
    )
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))

    root = logging.getLogger()
    for old in root.handlers[:]:
        root.removeHandler(old)
        old.close()
    root.addHandler(handler)
    root.setLevel(config.log_level)

    # As bibliotecas de rede registram cada requisição, e a do Whisper, a hora e a duração de
    # cada fala ouvida, mesmo das que não são para o JARVIS. Só os avisos delas interessam.
    for noisy in ("httpx", "httpcore", "faster_whisper"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
