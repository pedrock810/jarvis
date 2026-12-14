"""Nomes de dias e meses em português e a data por extenso, usados pelo assistente,
pelas ferramentas de calendário e pela voz."""

from datetime import date, timedelta

WEEKDAYS = (
    "segunda-feira",
    "terça-feira",
    "quarta-feira",
    "quinta-feira",
    "sexta-feira",
    "sábado",
    "domingo",
)

MONTHS = (
    "janeiro",
    "fevereiro",
    "março",
    "abril",
    "maio",
    "junho",
    "julho",
    "agosto",
    "setembro",
    "outubro",
    "novembro",
    "dezembro",
)


def spoken_date(moment: date) -> str:
    """A data por extenso, como se fala: "domingo, 13 de dezembro de 2026"."""
    day = "1º" if moment.day == 1 else str(moment.day)
    return f"{WEEKDAYS[moment.weekday()]}, {day} de {MONTHS[moment.month - 1]} de {moment.year}"


def easter(year: int) -> date:
    """Domingo de Páscoa no calendário gregoriano (algoritmo de Meeus/Jones/Butcher)."""
    a, b, c = year % 19, year // 100, year % 100
    d, e = b // 4, b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7  # noqa: E741 (nome do algoritmo)
    m = (a + 11 * h + 22 * l) // 451
    month, day = divmod(h + l - 7 * m + 114, 31)
    return date(year, month, day + 1)


EASTER = "Páscoa (domingo, não é feriado)"


def holidays(year: int) -> list[tuple[date, str]]:
    """Feriados nacionais do ano, com Carnaval e Corpus Christi (pontos facultativos) e a Páscoa."""
    sunday = easter(year)
    days = [
        (date(year, 1, 1), "Confraternização Universal"),
        (sunday - timedelta(days=48), "Carnaval, segunda-feira (ponto facultativo)"),
        (sunday - timedelta(days=47), "Carnaval, terça-feira (ponto facultativo)"),
        (sunday - timedelta(days=2), "Sexta-feira Santa (Paixão de Cristo)"),
        (sunday, EASTER),
        (date(year, 4, 21), "Tiradentes"),
        (date(year, 5, 1), "Dia do Trabalho"),
        (sunday + timedelta(days=60), "Corpus Christi (ponto facultativo)"),
        (date(year, 9, 7), "Independência do Brasil"),
        (date(year, 10, 12), "Nossa Senhora Aparecida"),
        (date(year, 11, 2), "Finados"),
        (date(year, 11, 15), "Proclamação da República"),
        (date(year, 12, 25), "Natal"),
    ]
    if year >= 2024:  # feriado nacional desde a Lei 14.759/2023
        days.append((date(year, 11, 20), "Dia Nacional de Zumbi e da Consciência Negra"))
    return sorted(days)


def next_holiday(today: date) -> tuple[date, str]:
    """O próximo feriado depois de hoje, olhando este ano e o seguinte; a Páscoa não conta."""
    upcoming = [(day, name) for day, name in holidays(today.year) + holidays(today.year + 1) if day > today and name != EASTER]
    return upcoming[0]


def calendar_notes(today: date) -> str:
    """Próximos Carnaval e Páscoa, para o prompt: datas que mudam todo ano e o modelo costuma chutar.

    O próximo feriado fica de fora: com ele aqui, o modelo passava a contar de cabeça as semanas
    até o Carnaval em vez de usar a ferramenta."""

    def next_one(offset: int) -> date:
        day = easter(today.year) + timedelta(days=offset)
        return day if day >= today else easter(today.year + 1) + timedelta(days=offset)

    carnival = next_one(-47)  # terça-feira de Carnaval
    return (
        f"Próximo Carnaval: de {spoken_date(carnival - timedelta(days=1))} a {spoken_date(carnival)}. "
        f"Próxima Páscoa: {spoken_date(next_one(0))}."
    )
