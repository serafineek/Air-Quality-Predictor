"""Województwa Polski i miasta wojewódzkie używane do mapy jakości powietrza."""

from __future__ import annotations

# nazwa województwa (jak w pliku granic) -> (miasto, szerokość, długość)
# Wartość dla województwa to odczyt dla jednego punktu: jego miasta wojewódzkiego.
REGIONS: list[dict] = [
    {"name": "dolnośląskie", "city": "Wrocław", "latitude": 51.1079, "longitude": 17.0385},
    {"name": "kujawsko-pomorskie", "city": "Bydgoszcz", "latitude": 53.1235, "longitude": 18.0084},
    {"name": "lubelskie", "city": "Lublin", "latitude": 51.2465, "longitude": 22.5684},
    {"name": "lubuskie", "city": "Zielona Góra", "latitude": 51.9356, "longitude": 15.5062},
    {"name": "łódzkie", "city": "Łódź", "latitude": 51.7592, "longitude": 19.4560},
    {"name": "małopolskie", "city": "Kraków", "latitude": 50.0647, "longitude": 19.9450},
    {"name": "mazowieckie", "city": "Warszawa", "latitude": 52.2297, "longitude": 21.0122},
    {"name": "opolskie", "city": "Opole", "latitude": 50.6751, "longitude": 17.9213},
    {"name": "podkarpackie", "city": "Rzeszów", "latitude": 50.0412, "longitude": 21.9991},
    {"name": "podlaskie", "city": "Białystok", "latitude": 53.1325, "longitude": 23.1688},
    {"name": "pomorskie", "city": "Gdańsk", "latitude": 54.3520, "longitude": 18.6466},
    {"name": "śląskie", "city": "Katowice", "latitude": 50.2649, "longitude": 19.0238},
    {"name": "świętokrzyskie", "city": "Kielce", "latitude": 50.8661, "longitude": 20.6286},
    {"name": "warmińsko-mazurskie", "city": "Olsztyn", "latitude": 53.7784, "longitude": 20.4801},
    {"name": "wielkopolskie", "city": "Poznań", "latitude": 52.4064, "longitude": 16.9252},
    {"name": "zachodniopomorskie", "city": "Szczecin", "latitude": 53.4285, "longitude": 14.5528},
]
