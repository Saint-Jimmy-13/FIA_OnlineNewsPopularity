"""Feedforward Neural Network Regressor and Classifier implemented from scratch."""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from .linear_models import stable_sigmoid


class ActivationFunctions:
    """Common activation functions and their derivatives."""

    @staticmethod
    def relu(x: np.ndarray) -> np.ndarray:
        return np.maximum(0.0, x)

    @staticmethod
    def relu_derivative(x: np.ndarray) -> np.ndarray:
        return (x > 0.0).astype(np.float64)

    @staticmethod
    def identity(x: np.ndarray) -> np.ndarray:
        return x

    @staticmethod
    def identity_derivative(x: np.ndarray) -> np.ndarray:
        return np.ones_like(x, dtype=np.float64)

    @staticmethod
    def sigmoid(x: np.ndarray) -> np.ndarray:
        return stable_sigmoid(x)

    @staticmethod
    def sigmoid_derivative(x: np.ndarray) -> np.ndarray:
        s = stable_sigmoid(x)
        return s * (1.0 - s)

    @staticmethod
    def tanh(x: np.ndarray) -> np.ndarray:
        return np.tanh(x)

    @staticmethod
    def tanh_derivative(x: np.ndarray) -> np.ndarray:
        t = np.tanh(x)
        return 1.0 - t * t


class _BaseNeuralNetwork:
    """Shared MLP architecture, weight initialization, forward/backward pass, and training loop."""

    def __init__(
        self,
        input_size: int,
        hidden_sizes: Sequence[int],
        output_size: int = 1,
        activation: str = "relu",
        alpha: float = 0.0,
        random_state: Optional[int] = None,
    ) -> None:
        self.input_size = input_size
        self.hidden_sizes = list(hidden_sizes)
        self.output_size = output_size
        self.activation = activation.lower()
        self.alpha = float(alpha)
        self.random_state = random_state

        if self.activation not in {"relu", "identity", "sigmoid", "tanh"}:
            raise ValueError(
                f"Invalid activation '{activation}'. Choose from 'relu', 'identity', 'sigmoid', 'tanh'."
            )
        if self.alpha < 0.0:
            raise ValueError("alpha must be non-negative.")

        self.weights_: list[np.ndarray] = []
        self.biases_: list[np.ndarray] = []
        self.loss_history_: list[float] = []
        self._initialize_weights()

    def _initialize_weights(self) -> None:
        rng = np.random.default_rng(self.random_state)
        layer_sizes = [self.input_size] + self.hidden_sizes + [self.output_size]
        self.weights_ = []
        self.biases_ = []
        for i in range(1, len(layer_sizes)):
            prev_size = layer_sizes[i - 1]
            curr_size = layer_sizes[i]
            # He initialization for ReLU hidden layers; Xavier-style otherwise
            is_hidden_relu = (self.activation == "relu") and (i < len(layer_sizes) - 1)
            scale = np.sqrt(2.0 / prev_size) if is_hidden_relu else np.sqrt(1.0 / prev_size)
            weight = rng.standard_normal((prev_size, curr_size)) * scale
            bias = np.zeros((1, curr_size), dtype=np.float64)
            self.weights_.append(weight)
            self.biases_.append(bias)

    def _hidden_activation(self, x: np.ndarray) -> np.ndarray:
        if self.activation == "relu":
            return ActivationFunctions.relu(x)
        if self.activation == "identity":
            return ActivationFunctions.identity(x)
        if self.activation == "sigmoid":
            return ActivationFunctions.sigmoid(x)
        return ActivationFunctions.tanh(x)

    def _hidden_activation_derivative(self, x: np.ndarray) -> np.ndarray:
        if self.activation == "relu":
            return ActivationFunctions.relu_derivative(x)
        if self.activation == "identity":
            return ActivationFunctions.identity_derivative(x)
        if self.activation == "sigmoid":
            return ActivationFunctions.sigmoid_derivative(x)
        return ActivationFunctions.tanh_derivative(x)

    def _output_activation(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def _compute_loss(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        raise NotImplementedError

    def _output_delta(self, y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def _forward_pass(self, X: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray]]:
        activations = [X]
        pre_activations = [X]
        n_layers = len(self.weights_)
        for i in range(n_layers):
            z = activations[-1] @ self.weights_[i] + self.biases_[i]
            if i < n_layers - 1:
                a = self._hidden_activation(z)
            else:
                a = self._output_activation(z)
            pre_activations.append(z)
            activations.append(a)
        return activations, pre_activations

    def _backward_pass(
        self,
        y: np.ndarray,
        activations: list[np.ndarray],
        pre_activations: list[np.ndarray],
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Exact backpropagation returning (weight_gradients, bias_gradients)."""
        n_layers = len(self.weights_)
        deltas: list[np.ndarray] = [self._output_delta(y, activations[-1])]

        for i in range(n_layers - 1, 0, -1):
            delta_prev = (deltas[0] @ self.weights_[i].T) * self._hidden_activation_derivative(
                pre_activations[i]
            )
            deltas.insert(0, delta_prev)

        weight_grads: list[np.ndarray] = []
        bias_grads: list[np.ndarray] = []
        for i in range(n_layers):
            dw = activations[i].T @ deltas[i] + self.alpha * self.weights_[i]
            db = np.sum(deltas[i], axis=0, keepdims=True)
            weight_grads.append(dw)
            bias_grads.append(db)

        return weight_grads, bias_grads

    def _l2_penalty(self) -> float:
        if self.alpha == 0.0:
            return 0.0
        return 0.5 * self.alpha * float(sum(np.sum(w ** 2) for w in self.weights_))

    def _validate_input(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim != 2 or X_arr.shape[1] != self.input_size:
            raise ValueError(
                f"Expected 2D input with {self.input_size} features, got shape {X_arr.shape}."
            )
        return X_arr

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        learning_rate: float = 0.01,
        epochs: int = 500,
        batch_size: Optional[int] = None,
        optimizer: str = "adam",
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        clip_grad: Optional[float] = None,
    ) -> "_BaseNeuralNetwork":
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive.")
        if epochs < 1:
            raise ValueError("epochs must be at least 1.")
        opt = optimizer.lower()
        if opt not in {"sgd", "adam"}:
            raise ValueError("optimizer must be 'sgd' or 'adam'.")

        X_arr = self._validate_input(X)
        y_col = np.asarray(y, dtype=np.float64).reshape(-1, self.output_size)
        n_samples = X_arr.shape[0]
        rng = np.random.default_rng(self.random_state)

        m_w = [np.zeros_like(w) for w in self.weights_]
        v_w = [np.zeros_like(w) for w in self.weights_]
        m_b = [np.zeros_like(b) for b in self.biases_]
        v_b = [np.zeros_like(b) for b in self.biases_]
        step = 0

        self.loss_history_ = []
        for _ in range(epochs):
            if batch_size is None or batch_size >= n_samples:
                activations, pre_activations = self._forward_pass(X_arr)
                w_grads, b_grads = self._backward_pass(y_col, activations, pre_activations)
                step += 1
                self._apply_update(
                    w_grads, b_grads, learning_rate, opt,
                    m_w, v_w, m_b, v_b, step, beta1, beta2, eps, clip_grad,
                )
            else:
                perm = rng.permutation(n_samples)
                for start in range(0, n_samples, batch_size):
                    idx = perm[start : start + batch_size]
                    activations, pre_activations = self._forward_pass(X_arr[idx])
                    w_grads, b_grads = self._backward_pass(
                        y_col[idx], activations, pre_activations
                    )
                    step += 1
                    self._apply_update(
                        w_grads, b_grads, learning_rate, opt,
                        m_w, v_w, m_b, v_b, step, beta1, beta2, eps, clip_grad,
                    )
            # Consistently record post-epoch training loss for both full-batch and mini-batch
            full_activations, _ = self._forward_pass(X_arr)
            self.loss_history_.append(self._compute_loss(y_col, full_activations[-1]))

        return self

    def _apply_update(
        self,
        w_grads: list[np.ndarray],
        b_grads: list[np.ndarray],
        learning_rate: float,
        optimizer: str,
        m_w: list[np.ndarray],
        v_w: list[np.ndarray],
        m_b: list[np.ndarray],
        v_b: list[np.ndarray],
        step: int,
        beta1: float,
        beta2: float,
        eps: float,
        clip_grad: Optional[float],
    ) -> None:
        for i in range(len(self.weights_)):
            dw = w_grads[i]
            db = b_grads[i]
            if clip_grad is not None:
                dw = np.clip(dw, -clip_grad, clip_grad)
                db = np.clip(db, -clip_grad, clip_grad)

            if optimizer == "sgd":
                self.weights_[i] -= learning_rate * dw
                self.biases_[i] -= learning_rate * db
            else:
                m_w[i] = beta1 * m_w[i] + (1.0 - beta1) * dw
                v_w[i] = beta2 * v_w[i] + (1.0 - beta2) * (dw * dw)
                m_w_hat = m_w[i] / (1.0 - beta1 ** step)
                v_w_hat = v_w[i] / (1.0 - beta2 ** step)
                self.weights_[i] -= learning_rate * m_w_hat / (np.sqrt(v_w_hat) + eps)

                m_b[i] = beta1 * m_b[i] + (1.0 - beta1) * db
                v_b[i] = beta2 * v_b[i] + (1.0 - beta2) * (db * db)
                m_b_hat = m_b[i] / (1.0 - beta1 ** step)
                v_b_hat = v_b[i] / (1.0 - beta2 ** step)
                self.biases_[i] -= learning_rate * m_b_hat / (np.sqrt(v_b_hat) + eps)


class MyNeuralNetworkRegressor(_BaseNeuralNetwork):
    """Feedforward MLP Regressor with linear output layer and MSE loss.

    Loss: (1 / (2 * n)) * sum((y_pred - y_true)^2) + 0.5 * alpha * ||W||_F^2
    """

    def __init__(
        self,
        input_size: int,
        hidden_sizes: Sequence[int] = (32, 16),
        output_size: int = 1,
        activation: str = "relu",
        alpha: float = 0.0,
        random_state: Optional[int] = None,
    ) -> None:
        super().__init__(
            input_size=input_size,
            hidden_sizes=hidden_sizes,
            output_size=output_size,
            activation=activation,
            alpha=alpha,
            random_state=random_state,
        )

    def _output_activation(self, x: np.ndarray) -> np.ndarray:
        return ActivationFunctions.identity(x)

    def _compute_loss(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        return 0.5 * float(np.mean((y_pred - y_true) ** 2)) + self._l2_penalty()

    def _output_delta(self, y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
        # Derivative of (1 / 2N) * sum((a_L - y)^2) w.r.t. z_L (linear output)
        return (y_pred - y_true) / y_true.shape[0]

    def predict(self, X: np.ndarray) -> np.ndarray:
        X_arr = self._validate_input(X)
        activations, _ = self._forward_pass(X_arr)
        out = activations[-1]
        return out.ravel() if self.output_size == 1 else out


class MyNeuralNetworkClassifier(_BaseNeuralNetwork):
    """Feedforward MLP Binary Classifier with sigmoid output layer and BCE loss.

    Loss: -(1/n) * sum(y log(p) + (1 - y) log(1 - p)) + 0.5 * alpha * ||W||_F^2
    """

    def __init__(
        self,
        input_size: int,
        hidden_sizes: Sequence[int] = (32, 16),
        output_size: int = 1,
        activation: str = "sigmoid",
        alpha: float = 0.0,
        random_state: Optional[int] = None,
    ) -> None:
        super().__init__(
            input_size=input_size,
            hidden_sizes=hidden_sizes,
            output_size=output_size,
            activation=activation,
            alpha=alpha,
            random_state=random_state,
        )

    def _output_activation(self, x: np.ndarray) -> np.ndarray:
        return ActivationFunctions.sigmoid(x)

    def _compute_loss(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        p = np.clip(y_pred, 1e-15, 1.0 - 1e-15)
        bce = -float(np.mean(y_true * np.log(p) + (1.0 - y_true) * np.log(1.0 - p)))
        return bce + self._l2_penalty()

    def _output_delta(self, y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
        # Exact derivative of BCE(y, sigmoid(z_L)) w.r.t. z_L is (p - y) / N
        return (y_pred - y_true) / y_true.shape[0]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X_arr = self._validate_input(X)
        activations, _ = self._forward_pass(X_arr)
        out = activations[-1]
        return out.ravel() if self.output_size == 1 else out

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(np.int64)
