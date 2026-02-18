import numpy as np

class SimplifiedLogisticRegression:
    def __init__(self, n_max_iterations=100, lr=0.1):
        self.n_max_iterations = int(n_max_iterations)
        self.lr = lr
        self.loss = []            # must be a list (unit test checks this)
        self._theta = np.zeros(3) # [bias, w1, w2]

    def _sigmoid(self, z):
        """ #sigmoid helper or
        Sigmoid activation function.
        Turns any real number into a value between 0 and 1.
        
        Example:
        z = -10  -> ~0
        z = 0    -> 0.5
        z = 10   -> ~1
        """
        return 1 / (1 + np.exp(-z))

    def _soft_predict(self, X):
        """
        Soft prediction means: return probabilities (floats between 0 and 1)
        instead of crisp classes 0/1.

        For each sample:
        z = b + w1*x1 + w2*x2
        probability = sigmoid(z)
        """
        b = self._theta[0]
        w = self._theta[1:]
        z = X @ w + b
        return self._sigmoid(z)

    def predict(self, X):
        """
        Crisp prediction means: return class labels (0 or 1).

        We decide:
        if probability >= 0.5 -> class 1
        else -> class 0
        """
        probs = self._soft_predict(X)
        return (probs > 0.5).astype(int)

    def _loss(self, X, y):
        """
        Loss function measures how wrong the model is.

        Here we use square loss (MSE):
        mean((probability - y)^2)
        """
        probs = self._soft_predict(X)
        return np.mean((probs - y) ** 2)

    def score(self, X, y):
        """
        Accuracy score:
        how many predictions are correct?
        
        returns a number in [0,1]
        1.0 means 100% correct
        """
        preds = self.predict(X)
        return float(np.mean(preds == y))

    def _fit(self, X, y):
        # internal training function
        """
        Train the model using Gradient Descent.
        The model learns _theta values so that predictions match y.
        """
        n_samples = len(X)

        for _ in range(self.n_max_iterations):
            probs = self._soft_predict(X)

            dz = (probs - y) * probs * (1 - probs)

            db = (2 / n_samples) * np.sum(dz)
            dw = (2 / n_samples) * (X.T @ dz)

            self._theta[0] -= self.lr * db
            self._theta[1:] -= self.lr * dw

            self.loss.append(self._loss(X, y))

    def fit(self, X, y):
        assert X.shape[1] == 2, "X must have 2 features (2D input)"
        assert len(X) == len(y), "X and y must have same length"
        assert set(y).issubset({0, 1}), "y must contain only 0 and 1"

        self._fit(X, y)
        return self
