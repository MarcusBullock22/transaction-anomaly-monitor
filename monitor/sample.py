import numpy as np
import pandas as pd


def sample():
    rng = np.random.RandomState(42)

    record_count = 500

    df = pd.DataFrame(
        {
            "transaction_id": range(1, record_count + 1),
            "quantity": rng.randint(1, 10, record_count),
            "unit_price": rng.uniform(5, 150, record_count).round(2),
            "discount_percent": rng.uniform(0, 30, record_count).round(2),
            "days_to_ship": rng.randint(1, 10, record_count),
        }
    )

    normal_data = df.copy()

    # -----------------------------------
    # Add known anomalous records
    # -----------------------------------

    anomalies = pd.DataFrame(
        {
            "transaction_id": range(501, 511),
            "quantity": [100, 150, 75, 200, 125, 90, 175, 110, 250, 300],
            "unit_price": [1200, 950, 1500, 2000, 850, 1750, 1100, 2500, 1800, 3000],
            "discount_percent": [80, 90, 75, 95, 85, 70, 92, 88, 97, 99],
            "days_to_ship": [45, 60, 35, 90, 50, 40, 75, 55, 100, 120],
        }
    )

    # Label our known test anomalies
    df["known_anomaly"] = 0
    anomalies["known_anomaly"] = 1

    # Combine normal and anomalous records
    df = pd.concat([df, anomalies], ignore_index=True)

    return normal_data, df
