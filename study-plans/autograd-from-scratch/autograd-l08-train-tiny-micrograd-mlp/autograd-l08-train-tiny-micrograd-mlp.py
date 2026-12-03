import torch

def train_tiny_micrograd_mlp(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    weights: list[torch.Tensor],
    biases: list[torch.Tensor],
    learning_rate: float,
    steps: int
) -> tuple:

    weights = [w.clone() for w in weights]
    biases = [b.clone() for b in biases]

    loss_history = []

    for _ in range(steps):
        layers = [inputs]

        for w, b in zip(weights, biases):
            layers.append(torch.tanh(layers[-1] @ w.T + b))

        predictions = layers[-1].squeeze(-1)
        loss = ((predictions - targets.reshape(-1)) ** 2).sum()

        loss_history.append(loss.detach().clone())

        if inputs.shape[0] == 0:
            continue

        delta = 2 * (predictions - targets.reshape(-1)).unsqueeze(1)

        weight_grads = [None] * len(weights)
        bias_grads = [None] * len(biases)

        for i in range(len(weights) - 1, -1, -1):
            delta = delta * (1 - layers[i + 1] ** 2)

            weight_grads[i] = delta.T @ layers[i]
            bias_grads[i] = delta.sum(dim=0)

            if i > 0:
                delta = delta @ weights[i]

        for i in range(len(weights)):
            weights[i] -= learning_rate * weight_grads[i]
            biases[i] -= learning_rate * bias_grads[i]

    layers = [inputs]

    for w, b in zip(weights, biases):
        layers.append(torch.tanh(layers[-1] @ w.T + b))

    predictions = layers[-1].squeeze(-1)
    final_loss = ((predictions - targets.reshape(-1)) ** 2).sum()

    return predictions, final_loss, weights, biases, loss_history