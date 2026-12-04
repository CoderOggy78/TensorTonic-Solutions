import math

def gaussian_naive_bayes(X_train: list, y_train: list, X_test: list) -> list:
    classes = sorted(set(y_train))
    n = len(y_train)
    features = len(X_train[0])

    stats = {}

    for c in classes:
        rows = [X_train[i] for i in range(n) if y_train[i] == c]

        means = []
        variances = []

        for j in range(features):
            values = [row[j] for row in rows]

            mean = sum(values) / len(values)
            variance = sum((v - mean) ** 2 for v in values) / len(values)

            means.append(mean)
            variances.append(variance + 1e-9)

        stats[c] = (math.log(len(rows) / n), means, variances)

    predictions = []

    for sample in X_test:
        best_class = classes[0]
        best_score = float('-inf')

        for c in classes:
            prior, means, variances = stats[c]
            score = prior

            for j in range(features):
                variance = variances[j]
                diff = sample[j] - means[j]

                score += -0.5 * math.log(2 * math.pi * variance)
                score -= (diff ** 2) / (2 * variance)

            if score > best_score:
                best_score = score
                best_class = c

        predictions.append(best_class)

    return predictions