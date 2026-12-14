"""Ferramentas de calendário, com "agora" fixado em domingo, 13/12/2026, às 20:41."""

from datetime import date, datetime

import pytest

from actions import dates
from core.dates import calendar_notes, easter, next_holiday, spoken_date
from core.messages import ToolCall
from core.tools import ToolError, ToolRegistry

NOW = datetime(2026, 12, 13, 20, 41, 30)


@pytest.fixture(autouse=True)
def fixed_now(monkeypatch):
    monkeypatch.setattr(dates, "_now", lambda: NOW)


@pytest.mark.parametrize(
    ("year", "sunday"),
    [(2024, date(2024, 3, 31)), (2026, date(2026, 4, 5)), (2027, date(2027, 3, 28)), (2038, date(2038, 4, 25))],
)
def test_easter(year, sunday):
    assert easter(year) == sunday


def test_weekday_and_days_until_a_date():
    text = dates.date_info("2026-12-25")

    assert "sexta-feira, 25 de dezembro de 2026" in text
    assert "Faltam 12 dias a partir de hoje" in text
    assert "hoje é domingo, 13 de dezembro de 2026" in text


def test_days_until_next_year_with_weeks():
    text = dates.date_info("2027-03-03")

    assert "quarta-feira, 3 de março de 2027" in text
    assert "Faltam 80 dias" in text
    assert "11 semanas e 3 dias" in text


def test_dates_in_the_past_and_today():
    assert "Já se passou 1 dia até hoje" in dates.date_info("2026-12-12")
    assert "Já se passaram 3 dias até hoje" in dates.date_info("2026-12-10")
    assert "Falta 1 dia a partir de hoje" in dates.date_info("2026-12-14")
    assert "É hoje." in dates.date_info("2026-12-13")


def test_days_between_two_dates_crossing_a_leap_day():
    text = dates.date_info("2028-03-01", reference="2028-02-27")

    assert "Faltam 3 dias a partir de domingo, 27 de fevereiro de 2028" in text


def test_shift_crosses_midnight():
    text = dates.shift_time(hours=3.5)

    assert "Daqui a 3 horas e 30 minutos: segunda-feira, 14 de dezembro de 2026, 00:11." in text
    assert "já é outro dia" in text


def test_shift_days_and_the_past():
    assert "quarta-feira, 23 de dezembro de 2026, 20:41" in dates.shift_time(days=10)
    assert "Há 14 dias: domingo, 29 de novembro de 2026" in dates.shift_time(days=-14)


def test_holidays_include_movable_dates_and_the_next_one():
    text = dates.brazil_holidays(2027)

    assert "segunda-feira, 8 de fevereiro de 2027: Carnaval, segunda-feira" in text
    assert "terça-feira, 9 de fevereiro de 2027: Carnaval, terça-feira" in text
    assert "sexta-feira, 26 de março de 2027: Sexta-feira Santa" in text
    assert "quinta-feira, 27 de maio de 2027: Corpus Christi" in text
    # Pedindo o ano seguinte em dezembro, o próximo continua sendo o Natal deste ano.
    assert "Próximo a partir de hoje: Natal, sexta-feira, 25 de dezembro de 2026, em 12 dias." in text


def test_holidays_of_the_current_year():
    text = dates.brazil_holidays(2026)

    assert "quinta-feira, 4 de junho de 2026: Corpus Christi" in text
    assert "sexta-feira, 20 de novembro de 2026: Dia Nacional de Zumbi" in text
    assert "Próximo a partir de hoje: Natal, sexta-feira, 25 de dezembro de 2026, em 12 dias." in text
    assert "Consciência Negra" not in dates.brazil_holidays(2023)  # nacional só desde 2024


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda: dates.date_info("25/12/2026"), "use o formato AAAA-MM-DD"),
        (lambda: dates.date_info("2026-02-30"), "use o formato AAAA-MM-DD"),
        (lambda: dates.date_info("3026-01-01"), "use um ano entre 1900 e 2200"),
        (lambda: dates.shift_time(days="muitos"), "informe dias, horas e minutos como números"),
        (lambda: dates.shift_time(days=1e9), "grande demais"),
        (lambda: dates.shift_time(hours=float("inf")), "grande demais"),
        (lambda: dates.brazil_holidays("ano que vem"), "quatro dígitos"),
    ],
)
def test_invalid_input_gets_a_clear_message(call, message):
    with pytest.raises(ToolError, match=message):
        call()


def test_tools_work_through_the_registry():
    registry = ToolRegistry(dates.TOOLS)

    assert [schema["function"]["name"] for schema in registry.schemas()] == [
        "date_info",
        "shift_time",
        "brazil_holidays",
    ]
    assert "sexta-feira" in registry.run(ToolCall("date_info", {"date": "2026-12-25"}))
    assert registry.run(ToolCall("date_info", {})).startswith("Erro: argumentos inválidos")


def test_spoken_date_uses_ordinal_for_the_first():
    assert spoken_date(date(2027, 1, 1)) == "sexta-feira, 1º de janeiro de 2027"


def test_past_date_this_year_also_gives_the_next_occurrence():
    text = dates.date_info("2026-03-03")

    assert "Já se passaram 285 dias" in text
    assert "a próxima vez que essa data acontece" in text
    assert "quarta-feira, 3 de março de 2027, daqui a 80 dias, ou seja, 11 semanas e 3 dias." in text


def test_dates_in_past_years_do_not_get_a_next_occurrence():
    assert "próxima vez" not in dates.date_info("2022-09-07")


def test_each_upcoming_holiday_says_how_far_it_is():
    text = dates.brazil_holidays(2027)

    assert "terça-feira, 9 de fevereiro de 2027: Carnaval, terça-feira (ponto facultativo) (daqui a 58 dias, ou seja, 8 semanas e 2 dias)" in text
    assert "(daqui a" not in dates.brazil_holidays(2026).split("dezembro de 2026: Natal")[0].split("novembro de 2026: Dia")[0]


def test_calendar_notes_point_to_the_next_ones():
    assert calendar_notes(date(2026, 12, 14)) == (
        "Próximo Carnaval: de segunda-feira, 8 de fevereiro de 2027 a terça-feira, 9 de fevereiro de 2027. "
        "Próxima Páscoa: domingo, 28 de março de 2027."
    )
    assert "16 de fevereiro de 2027" not in calendar_notes(date(2026, 2, 1))
    assert "Próxima Páscoa: domingo, 5 de abril de 2026." in calendar_notes(date(2026, 2, 1))


def test_next_holiday_crosses_the_year_and_skips_easter():
    assert next_holiday(date(2026, 12, 25)) == (date(2027, 1, 1), "Confraternização Universal")
    assert next_holiday(date(2027, 3, 27))[0] == date(2027, 4, 21)


def test_easter_is_listed_but_never_the_next_holiday(monkeypatch):
    monkeypatch.setattr(dates, "_now", lambda: datetime(2027, 3, 27, 10, 0))

    text = dates.brazil_holidays(2027)

    assert "domingo, 28 de março de 2027: Páscoa (domingo, não é feriado)" in text
    assert "Próximo a partir de hoje: Tiradentes, quarta-feira, 21 de abril de 2027" in text
