"""Ferramentas de calendário: contas exatas com datas e horas, feitas no computador.

O modelo erra contas de calendário de cabeça (dia da semana de uma data, dias até uma
data, horas depois da meia-noite). Estas ferramentas fazem a conta e devolvem o resultado
em português, pronto para ser dito.
"""

from datetime import date, datetime, timedelta

from core.dates import easter, spoken_date
from core.tools import Tool, ToolError

MIN_YEAR, MAX_YEAR = 1900, 2200
MAX_SHIFT_DAYS = 100 * 366


def _now() -> datetime:
    return datetime.now()


def date_info(date: str, reference: str | None = None) -> str:  # noqa: A002 (nome visto pelo modelo)
    target = _parse_date(date, "date")
    today = _now().date()
    base = _parse_date(reference, "reference") if reference else today
    base_name = "hoje" if base == today else spoken_date(base)

    days = (target - base).days
    text = f"{target.isoformat()} é {spoken_date(target)}."
    if days == 0:
        return f"{text} É {'hoje' if base == today else 'a mesma data da referência'}."
    unit = _plural(abs(days), "dia", "dias")
    if days > 0:
        text += f" {_plural(days, 'Falta', 'Faltam')} {days} {unit} a partir de {base_name}"
    else:
        text += f" Já {_plural(-days, 'se passou', 'se passaram')} {-days} {unit} até {base_name}"
    if abs(days) > 14:
        text += f", ou seja, {_weeks(abs(days))}"
    if base == today:
        text += f" (hoje é {spoken_date(today)})"
    text += "."
    if days < 0 and base == today and target.year == today.year:
        # Quem pergunta por um aniversário ou feriado que já passou quer a próxima vez.
        upcoming = _same_day_next_year(target)
        if upcoming:
            text += (
                f" Se a pergunta for sobre a próxima vez que essa data acontece, como num aniversário: "
                f"{spoken_date(upcoming)}, daqui a {_days_and_weeks((upcoming - today).days)}."
            )
    return text


def shift_time(days: float = 0, hours: float = 0, minutes: float = 0) -> str:
    try:
        total_days = float(days) + float(hours) / 24 + float(minutes) / (24 * 60)
    except (TypeError, ValueError):
        raise ToolError("informe dias, horas e minutos como números, por exemplo hours=3.5.") from None
    if not abs(total_days) <= MAX_SHIFT_DAYS:  # também recusa infinito e NaN
        raise ToolError("o intervalo é grande demais; use até 100 anos.")
    delta = timedelta(days=float(days), hours=float(hours), minutes=float(minutes))

    now = _now().replace(second=0, microsecond=0)
    result = now + timedelta(minutes=round(delta.total_seconds() / 60))
    text = (
        f"Agora: {spoken_date(now)}, {now:%H:%M}. "
        f"{'Daqui a' if delta >= timedelta(0) else 'Há'} {_describe(abs(delta))}: "
        f"{spoken_date(result)}, {result:%H:%M}."
    )
    if result.date() != now.date() and abs(delta) < timedelta(days=1):
        text += " Atenção: já é outro dia." if delta > timedelta(0) else " Atenção: ainda era o dia anterior."
    return text


def brazil_holidays(year: int) -> str:
    try:
        year = int(year)
    except (TypeError, ValueError):
        raise ToolError("informe o ano com quatro dígitos, por exemplo 2027.") from None
    _check_year(year)

    today = _now().date()
    lines = [f"Feriados nacionais de {year} (hoje é {spoken_date(today)}):"]
    lines += [f"- {spoken_date(day)}: {name}{_holiday_distance(day, today)}" for day, name in _holiday_list(year)]
    # O próximo é contado a partir de hoje, seja qual for o ano pedido: em dezembro, o modelo
    # costuma pedir o ano seguinte e pularia o Natal.
    upcoming = [
        (day, name)
        for day, name in _holiday_list(today.year) + _holiday_list(today.year + 1)
        if day > today and name != EASTER
    ]
    if upcoming:
        day, name = upcoming[0]
        days = (day - today).days
        lines.append(f"Próximo a partir de hoje: {name}, {spoken_date(day)}, em {days} {_plural(days, 'dia', 'dias')}.")
    lines.append("Feriados estaduais e municipais não estão nesta lista.")
    return "\n".join(lines)


EASTER = "Páscoa (domingo, não é feriado)"


def _holiday_list(year: int) -> list[tuple[date, str]]:
    sunday = easter(year)
    holidays = [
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
        holidays.append((date(year, 11, 20), "Dia Nacional de Zumbi e da Consciência Negra"))
    return sorted(holidays)


def _holiday_distance(day: date, today: date) -> str:
    if day == today:
        return " (é hoje)"
    if day > today:
        return f" (daqui a {_days_and_weeks((day - today).days)})"
    return ""


def _same_day_next_year(day: date) -> date | None:
    try:
        return day.replace(year=day.year + 1)
    except ValueError:  # 29 de fevereiro
        return None


def _weeks(days: int) -> str:
    weeks, rest = divmod(days, 7)
    text = f"{weeks} {_plural(weeks, 'semana', 'semanas')}"
    return text + (f" e {rest} {_plural(rest, 'dia', 'dias')}" if rest else "")


def _days_and_weeks(days: int) -> str:
    text = f"{days} {_plural(days, 'dia', 'dias')}"
    return f"{text}, ou seja, {_weeks(days)}" if days > 14 else text


def _parse_date(text: str, name: str) -> date:
    try:
        parsed = date.fromisoformat(str(text).strip())
    except ValueError:
        raise ToolError(f"data inválida em '{name}': use o formato AAAA-MM-DD, por exemplo 2027-03-03.") from None
    _check_year(parsed.year)
    return parsed


def _check_year(year: int) -> None:
    if not MIN_YEAR <= year <= MAX_YEAR:
        raise ToolError(f"use um ano entre {MIN_YEAR} e {MAX_YEAR}.")


def _describe(delta: timedelta) -> str:
    total = round(delta.total_seconds() / 60)
    days, rest = divmod(total, 24 * 60)
    hours, minutes = divmod(rest, 60)
    parts = [
        f"{value} {_plural(value, one, many)}"
        for value, one, many in ((days, "dia", "dias"), (hours, "hora", "horas"), (minutes, "minuto", "minutos"))
        if value
    ]
    if not parts:
        return "0 minutos"
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " e " + parts[-1]


def _plural(value: int, one: str, many: str) -> str:
    return one if value == 1 else many


TOOLS = (
    Tool(
        name="date_info",
        description=(
            "Dia da semana de uma data e quantos dias faltam ou já passaram (de hoje ou de outra "
            "data). Datas sem ano, como aniversários: use a próxima ocorrência. Feriados, Carnaval "
            "e Páscoa: use brazil_holidays."
        ),
        handler=date_info,
        parameters={
            "type": "object",
            "properties": {
                "date": {"type": "string", "description": "AAAA-MM-DD"},
                "reference": {"type": "string", "description": "AAAA-MM-DD; opcional, o padrão é hoje"},
            },
            "required": ["date"],
        },
    ),
    Tool(
        name="shift_time",
        description="Data e hora de agora mais dias, horas e minutos (negativos para o passado).",
        handler=shift_time,
        parameters={
            "type": "object",
            "properties": {
                "days": {"type": "number"},
                "hours": {"type": "number", "description": "pode ter fração, como 3.5"},
                "minutes": {"type": "number"},
            },
            "required": [],
        },
    ),
    Tool(
        name="brazil_holidays",
        description=(
            "Feriados nacionais de um ano, com Carnaval e Páscoa, quanto falta para cada um e qual "
            "é o próximo. Use em qualquer pergunta sobre feriados; nunca adivinhe essas datas."
        ),
        handler=brazil_holidays,
        parameters={
            "type": "object",
            "properties": {"year": {"type": "integer"}},
            "required": ["year"],
        },
    ),
)
