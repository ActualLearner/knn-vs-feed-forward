"""Turn bookings into numbers the models can use."""
import csv

import numpy as np

NUMERIC_COLUMNS = [
    "lead_time", "stays_in_weekend_nights", "stays_in_week_nights",
    "adults", "children", "babies", "is_repeated_guest",
    "previous_cancellations", "previous_bookings_not_canceled",
    "days_in_waiting_list", "adr", "total_of_special_requests",
]
CATEGORICAL_COLUMNS = [
    "hotel", "arrival_date_month", "meal", "market_segment",
    "distribution_channel", "reserved_room_type", "deposit_type",
    "agent", "company", "customer_type",
]
RARE_THRESHOLD = 0.01  # a value seen in less than 1% of training bookings is rare


def load(path):
    with open(path, encoding="utf-8") as file:
        return list(csv.DictReader(file))


def save_table(path, rows):
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def stratified_split(bookings, seed):
    """Put 75% in training and 25% in validation, with equal shares of cancellations."""
    rng = np.random.default_rng(seed)
    train, validation = [], []
    for outcome in ["0", "1"]:
        group = [b for b in bookings if b["is_canceled"] == outcome]
        rng.shuffle(group)
        cut = round(0.75 * len(group))
        train += group[:cut]
        validation += group[cut:]
    return train, validation


def get_labels(bookings):
    """1 = cancelled, 0 = kept."""
    return np.array([int(b["is_canceled"]) for b in bookings])


def preprocess(train, new, scale=True, group_rare=True):
    """Return one table of numbers for train and one for new.

    Averages and category lists come from train only, so nothing leaks from new.
    """
    train_table, new_table = get_numeric_columns(train), get_numeric_columns(new)
    if scale:
        train_table, new_table = z_score(train_table, new_table)

    train_parts, new_parts = [train_table], [new_table]
    for column in CATEGORICAL_COLUMNS:
        values = get_common_values(train, column, group_rare)
        train_parts.append(one_hot(train, column, values))
        new_parts.append(one_hot(new, column, values))
    return np.hstack(train_parts), np.hstack(new_parts)


def get_numeric_columns(bookings):
    return np.array([[float(b[column]) for column in NUMERIC_COLUMNS] for b in bookings])


def z_score(train_table, new_table):
    mean = train_table.mean(axis=0)
    std = train_table.std(axis=0)
    std[std == 0] = 1  # a column that never changes would divide by zero
    return (train_table - mean) / std, (new_table - mean) / std


def get_common_values(train, column, group_rare):
    seen = [b[column] for b in train]
    smallest_count = RARE_THRESHOLD * len(train) if group_rare else 1
    return [value for value in sorted(set(seen)) if seen.count(value) >= smallest_count]


def one_hot(bookings, column, values):
    """One 0/1 column per value, plus a last column for every other value."""
    table = np.zeros((len(bookings), len(values) + 1))
    for row, booking in enumerate(bookings):
        value = booking[column]
        position = values.index(value) if value in values else len(values)
        table[row, position] = 1
    return table


def compute_class_weights(Y, balance_classes):
    """One weight per booking, based on its class.

    Balanced: all the cancelled bookings together count as much as all the kept ones.
    """
    if not balance_classes:
        return np.ones(len(Y))
    cancelled_share = Y.mean()
    return np.where(Y == 1, 0.5 / cancelled_share, 0.5 / (1 - cancelled_share))
