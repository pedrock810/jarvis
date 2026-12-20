"""Fala: divisão em frases, limpeza do texto e fila de fala, com motor e saída simulados."""

import logging
import re
import threading
import time

import numpy as np
import pytest

from voice.tts import SentenceSplitter, SoundDevicePlayer, Speaker, clean_for_speech


def split(*parts):
    splitter = SentenceSplitter()
    sentences = [s for part in parts for s in splitter.push(part)]
    return sentences, list(splitter.flush())


def test_sentences_come_out_as_soon_as_they_end():
    splitter = SentenceSplitter()

    assert list(splitter.push("Boa tarde, Sen")) == []
    assert list(splitter.push("hor. Tudo ")) == ["Boa tarde, Senhor."]
    assert list(splitter.push("bem?")) == []
    assert list(splitter.flush()) == ["Tudo bem?"]


def test_dots_inside_numbers_do_not_end_a_sentence():
    sentences, rest = split("Resulta em 385.", "270.083, Senhor. ", "E 3.5 também.")

    assert sentences == ["Resulta em 385.270.083, Senhor."]
    assert rest == ["E 3.5 também."]


def test_text_that_comes_all_at_once_is_split_like_streamed_text():
    text = (
        "Ele funciona com base no princípio da combustão, que é a reação química entre um combustível e o oxigênio, "
        "liberando calor, que empurra o pistão para baixo. Depois, tudo recomeça.\n\n1. **Admissão**: o ar entra."
    )
    streamed, rest = split(*re.findall(r"\S+\s*", text))

    assert split(text) == (streamed, rest)
    assert all(len(sentence) <= 110 for sentence in streamed)


def test_line_breaks_and_other_endings_split_sentences():
    sentences, rest = split("Claro, Senhor!\nPasso um: abrir\nPronto… Feito? ", "Sim")

    assert sentences == ["Claro, Senhor!", "Passo um: abrir", "Pronto…", "Feito?"]
    assert rest == ["Sim"]


def test_long_sentences_are_spoken_in_parts_after_a_comma():
    first = "O arco-íris aparece quando a luz do Sol atravessa as gotas de chuva, "
    rest = "que separam as cores, e cada cor sai num ângulo diferente"
    splitter = SentenceSplitter()

    spoken = list(splitter.push(first + rest))

    assert spoken == [(first + "que separam as cores,").strip()]
    assert list(splitter.flush()) == ["e cada cor sai num ângulo diferente"]


def test_short_sentences_are_not_cut_at_commas():
    sentences, rest = split("Sim, Senhor, claro. Pois não, Senhor")

    assert sentences == ["Sim, Senhor, claro."]
    assert rest == ["Pois não, Senhor"]


def test_flush_empties_the_buffer():
    splitter = SentenceSplitter()
    list(splitter.push("Sem ponto final"))

    assert list(splitter.flush()) == ["Sem ponto final"]
    assert list(splitter.flush()) == []


@pytest.mark.parametrize(
    ("text", "spoken"),
    [
        ("**Atenção**, Senhor: isto é *importante*.", "Atenção, Senhor: isto é importante."),
        ("## Resumo", "Resumo"),
        ("- Primeiro item", "Primeiro item"),
        ("* Outro item", "Outro item"),
        ("2. Segundo passo", "2, Segundo passo"),
        ("Pronto, Senhor! 🚀✨", "Pronto, Senhor!"),
        ("Use o comando `pip install`.", "Use o comando pip install."),
        ("Veja ```print('oi')``` aqui.", "Veja aqui."),
        ("Está em https://exemplo.com/pagina, Senhor.", "Está em o link, Senhor."),
        ("---", ""),
        ("🙂", ""),
        ("São 15:40, Senhor.", "São 15 e 40, Senhor."),
        ("Às 9h05 e às 18:00.", "Às 9 e 5 e às 18 horas."),
        ("Custa R$ 1.250,00.", "Custa 1.250 reais."),
        ("Custa R$1,99 e R$ 1.", "Custa 1 real e 99 centavos e 1 real."),
        ("Em 05/12/2026 há reunião.", "Em 5 de dezembro de 2026 há reunião."),
        ("Até 01/03.", "Até primeiro de março."),
        ("Use 1/2 xícara.", "Use 1/2 xícara."),
        ("Em 31/13/2026.", "Em 31/13/2026."),
        ("Resulta em 385.270.083.", "Resulta em 385.270.083."),
    ],
)
def test_text_is_cleaned_for_speech(text, spoken):
    assert clean_for_speech(text) == spoken


class FakeEngine:
    sample_rate = 16_000

    def __init__(self, fail_on=()):
        self.fail_on = set(fail_on)

    def synthesize(self, text):
        if text in self.fail_on:
            raise RuntimeError("falha de síntese")
        return np.full(10, len(text), dtype=np.float32)


class FakePlayer:
    """Registra o que tocou. Com `hold`, cada frase dura até ser interrompida, como um áudio longo."""

    def __init__(self, hold=False):
        self.played = []
        self.rates = []
        self.hold = hold
        self.started = threading.Event()

    def play(self, audio, sample_rate, keep_playing):
        self.played.append(int(audio[0]))
        self.rates.append(sample_rate)
        self.started.set()
        deadline = time.monotonic() + 5
        while self.hold and keep_playing() and time.monotonic() < deadline:
            time.sleep(0.001)


def test_speaker_plays_sentences_in_order():
    player = FakePlayer()
    speaker = Speaker(FakeEngine(), player)

    speaker.feed("Um. Dois")
    speaker.feed(" mais. Três")
    speaker.flush()

    assert speaker.wait(timeout=5)
    assert player.played == [len("Um."), len("Dois mais."), len("Três")]
    assert player.rates == [16_000] * 3
    assert not speaker.busy
    speaker.close()


def test_stop_silences_current_and_queued_sentences():
    player = FakePlayer(hold=True)
    speaker = Speaker(FakeEngine(), player)

    speaker.say("Primeira frase. Segunda frase. Terceira frase.")
    assert player.started.wait(timeout=5)
    speaker.stop()

    assert speaker.wait(timeout=5)
    assert player.played == [len("Primeira frase.")]

    player.hold = False
    speaker.say("Nova resposta.")
    assert speaker.wait(timeout=5)
    assert player.played[-1] == len("Nova resposta.")
    speaker.close()


def test_stop_also_drops_an_unfinished_sentence():
    player = FakePlayer()
    speaker = Speaker(FakeEngine(), player)

    speaker.feed("Frase sem fim")
    speaker.stop()
    speaker.flush()

    assert speaker.wait(timeout=5)
    assert player.played == []
    speaker.close()


def test_synthesis_failure_skips_only_that_sentence(caplog):
    player = FakePlayer()
    speaker = Speaker(FakeEngine(fail_on={"Quebra."}), player)

    speaker.say("Antes. Quebra. Depois.")

    assert speaker.wait(timeout=5)
    assert player.played == [len("Antes."), len("Depois.")]
    assert any(r.levelno == logging.ERROR and r.exc_info for r in caplog.records)
    speaker.close()


def test_playback_failure_does_not_stop_the_speaker(caplog):
    class BrokenOncePlayer(FakePlayer):
        def play(self, audio, sample_rate, keep_playing):
            if not self.played:
                self.played.append(None)
                raise OSError("dispositivo sumiu")
            super().play(audio, sample_rate, keep_playing)

    player = BrokenOncePlayer()
    speaker = Speaker(FakeEngine(), player)

    speaker.say("Uma. Duas.")

    assert speaker.wait(timeout=5)
    assert player.played == [None, len("Duas.")]
    assert "Falha ao tocar o áudio" in caplog.text
    speaker.close()


def test_stop_is_not_lost_when_a_sentence_is_just_starting():
    """O stop() chega depois de a frase ser liberada e antes de o primeiro bloco tocar."""

    class StoppedAtTheStart(FakePlayer):
        def play(self, audio, sample_rate, keep_playing):
            speaker.stop()
            self.played.append(keep_playing())

    player = StoppedAtTheStart()
    speaker = Speaker(FakeEngine(), player)

    speaker.say("Uma.")

    assert speaker.wait(timeout=5)
    assert player.played == [False]
    speaker.close()


def test_stop_tells_how_much_of_the_text_was_spoken():
    player = FakePlayer(hold=True)
    speaker = Speaker(FakeEngine(), player)
    text = "**Primeira** frase. Segunda frase. Terceira."

    speaker.say(text)
    assert player.started.wait(timeout=5)

    start, end = speaker.stop()
    assert text[start:end] == "**Primeira** frase. "
    assert speaker.stop() == (0, 0)  # já contado
    speaker.close()


def test_stop_tells_where_the_cut_sentence_began():
    class HoldsTheSecond(FakePlayer):
        def play(self, audio, sample_rate, keep_playing):
            self.hold = len(self.played) == 1
            if self.hold:
                second.set()
            super().play(audio, sample_rate, keep_playing)

    second = threading.Event()
    speaker = Speaker(FakeEngine(), HoldsTheSecond())
    text = "Primeira.\n\n2. **Segunda** frase. Terceira."

    speaker.say(text)
    assert second.wait(timeout=5)

    assert text[speaker.stop().start :] == "2. **Segunda** frase. Terceira."
    speaker.close()


def test_a_sentence_heard_to_the_end_is_not_repeated():
    speaker = Speaker(FakeEngine(), FakePlayer())

    speaker.feed("Primeira frase. Segunda fra")
    assert speaker.wait(timeout=5)

    assert speaker.stop() == (16, 16)
    speaker.close()


def test_sound_device_stops_within_a_block(monkeypatch):
    import sounddevice

    class FakeStream:
        written, aborted = 0, False

        def __init__(self, **options):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def write(self, data):
            FakeStream.written += len(data)

        def abort(self):
            FakeStream.aborted = True

    monkeypatch.setattr(sounddevice, "OutputStream", FakeStream)
    monkeypatch.setattr(sounddevice, "check_output_settings", lambda **options: None)
    player = SoundDevicePlayer()

    player.play(np.zeros(100_000), 24_000, lambda: FakeStream.written < 5000)

    assert FakeStream.aborted
    assert FakeStream.written < 5000 + player.BLOCK_FRAMES


def test_speech_text_never_goes_to_the_log(caplog):
    caplog.set_level(logging.DEBUG)
    speaker = Speaker(FakeEngine(fail_on={"Segredo do Senhor."}), FakePlayer())

    speaker.say("Segredo do Senhor.")

    assert speaker.wait(timeout=5)
    assert "Segredo" not in caplog.text
    speaker.close()
