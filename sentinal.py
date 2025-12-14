import re
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.feature_extraction.text import HashingVectorizer

# Convert text to numbers
vectorizer = HashingVectorizer(n_features=100, alternate_sign=False)

LOG_PATTERN = re.compile(r"\[(\w+)\]\s+(.*)")

def parse_log(line):
    match = LOG_PATTERN.match(line)
    if match:
        return match.group(1), match.group(2)
    return "INFO", line

def extract_features(level, message):
    level_map = {
        "INFO": 1,
        "WARN": 2,
        "ERROR": 3,
        "CRITICAL": 4
    }

    text_vec = vectorizer.transform([message]).toarray()[0]
    return np.append(text_vec, [level_map.get(level, 0), len(message)])

def main():
    with open("sample_logs.txt", "r") as f:
        logs = f.readlines()

    X = []
    messages = []

    for log in logs:
        level, msg = parse_log(log.strip())
        features = extract_features(level, msg)
        X.append(features)
        messages.append(msg)

    X = np.array(X)   # ✅ VERY IMPORTANT (2D array)

    model = IsolationForest(contamination=0.3, random_state=42)
    model.fit(X)

    predictions = model.predict(X)

    print("\n--- Sentinel Output ---\n")
    for i, p in enumerate(predictions):
        if p == -1:
            print("🔴 ANOMALY:", messages[i])
        else:
            print("🟢 NORMAL:", messages[i])

if __name__ == "__main__":
    main()

