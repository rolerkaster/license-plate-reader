import re

CYRILLIC = "АВЕКМНОРСТУХ"
LATIN = "ABEKMHOPCTYX"
TO_CYRILLIC = str.maketrans(LATIN, CYRILLIC)
PLATE = re.compile(rf"[{CYRILLIC}][0-9]{{3}}[{CYRILLIC}]{{2}}[0-9]{{2,3}}")


def normalize(text: str) -> str:
    return "".join(text.upper().split()).translate(TO_CYRILLIC)


def supported_plate(text: str) -> str | None:
    plate = normalize(text)
    return plate if PLATE.fullmatch(plate) else None


def display_plate(plate: str) -> str:
    return f"{plate[:6]} {plate[6:]}"
