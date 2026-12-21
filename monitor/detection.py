from sklearn.ensemble import IsolationForest

FEATURES = ["quantity", "unit_price", "discount_percent", "days_to_ship"]


def train(normal_data):
    model = IsolationForest(contamination=0.02, random_state=42)

    model.fit(normal_data[FEATURES])
    return model


def score(model, records):
    df = records.copy()
    df["prediction"] = model.predict(df[FEATURES])

    # Isolation Forest returns:
    #  1 = normal
    # -1 = anomaly

    df["ai_anomaly"] = (df["prediction"] == -1).astype(int)

    df["anomaly_score"] = (-model.decision_function(df[FEATURES])).round(4)

    return df


def evaluate(df):
    true_positives = ((df["known_anomaly"] == 1) & (df["ai_anomaly"] == 1)).sum()

    false_positives = ((df["known_anomaly"] == 0) & (df["ai_anomaly"] == 1)).sum()

    false_negatives = ((df["known_anomaly"] == 1) & (df["ai_anomaly"] == 0)).sum()

    precision = (
        true_positives / (true_positives + false_positives)
        if (true_positives + false_positives) > 0
        else 0
    )

    recall = (
        true_positives / (true_positives + false_negatives)
        if (true_positives + false_negatives) > 0
        else 0
    )

    return true_positives, false_positives, precision, recall
