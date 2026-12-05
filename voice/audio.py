"""Escolha dos dispositivos de áudio (microfone e saída) pelo nome configurado no .env."""

import logging

log = logging.getLogger(__name__)


def find_device(sounddevice, wanted: str | None, kind: str) -> int | None:
    """Índice do dispositivo cujo nome contém `wanted` (ou o próprio número). None usa o padrão.

    `kind` é "input" (microfone) ou "output" (saída).
    """
    if not wanted:
        return None
    if wanted.isdigit():
        return int(wanted)
    channels = f"max_{kind}_channels"
    for index, device in enumerate(sounddevice.query_devices()):
        if device[channels] > 0 and wanted.lower() in device["name"].lower():
            return index
    log.warning("Dispositivo de áudio '%s' não encontrado; usando o padrão", wanted)
    return None
