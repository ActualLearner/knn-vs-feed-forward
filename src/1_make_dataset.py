"""Clean the full hotel dataset and save a small part of it.

The two small files are already in data/, so you only need this to rebuild them:
download hotels.csv (link in the README) into data/ first.
"""
import numpy as np

from data import load, save_table

# These columns are filled in or corrected after booking, so they hint at the outcome.
LEAKAGE_COLUMNS = [
    "reservation_status", "reservation_status_date", "assigned_room_type",
    "booking_changes", "required_car_parking_spaces", "country",
]
SAMPLE_SIZE = 6000
TEST_SHARE = 0.20


def remove_duplicates(rows):
    unique = {tuple(row.values()): row for row in rows}
    return list(unique.values())


def is_valid(row):
    guests = int(row["adults"]) + int(row["children"]) + int(row["babies"])
    price = float(row["adr"])
    return guests > 0 and 0 <= price < 5000


rows = load("data/hotels.csv")
print("full dataset:", len(rows))

for row in rows:
    for column in LEAKAGE_COLUMNS:
        del row[column]
    if row["children"] == "NA":
        row["children"] = "0"

rows = remove_duplicates(rows)
print("without duplicates:", len(rows))
rows = [row for row in rows if is_valid(row)]
print("valid:", len(rows))

np.random.default_rng(123).shuffle(rows)
rows = rows[:SAMPLE_SIZE]

# Give both files the same share of cancelled bookings.
test, rest = [], []
for outcome in ["0", "1"]:
    group = [row for row in rows if row["is_canceled"] == outcome]
    cut = round(TEST_SHARE * len(group))
    test += group[:cut]
    rest += group[cut:]

save_table("data/train_and_validation.csv", rest)
save_table("data/test.csv", test)
print("training and validation:", len(rest))
print("test:", len(test))
