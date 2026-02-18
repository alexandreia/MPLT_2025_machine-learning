import numpy as np

class LinearRegression: 
    def __init__(self, n_order, n_max_iter=100):
        '''
       Polynomial regression with iterative random-search optimization.
        Parameters:
        n_order : int
            Degree of the polynomial (1 = line, 2 = quadratic, 3 = cubic etc.)
        n_max_iter : int
            Number of optimization iterations in fit()
        noise_scale : float
            Standard deviation of the random noise added in each _fit step
        '''

        # _theta stores the model’s parameters. It has 2 number: Intercept (θ_0) and Slope (θ_1): ^y ​= θ_0 ​+ θ_1 * ​x
        #Starting with zeros means: Before training, the model predicts 0 for every x
        # y = slope * X + intercept

        self.n_order = int(n_order) #polynomial order (1st, second, etc)
        self.n_max_iter = int(n_max_iter)
        self.noise_scale = 0.1
    
        # random init as required
        self._theta = np.random.normal(size=self.n_order + 1)
        
        # list of losses per iteration (filled in fit)
        self.loss_ = []


    def predict(self, X):
        assert isinstance(X, np.ndarray), "X should be a numpy array"
        assert X.ndim == 2, "X should be a 2D array"
        assert X.shape[1] == 1, "X should have shape (n, 1)"

        x = X.ravel()
        y_hat = np.zeros(len(x), dtype=float)
        
        # loop over data points
        for i in range(self.n_order + 1):
            y_hat += self._theta[i] * (x ** i)

        return y_hat

    def score(self, X, y): 
        """
        Sum of squared residuals (lower is better).
        1. predict ^y, 
        2. substract from true y, 
        3. square the diff, 
        4. sum them up
        """

        y_hat = self.predict(X)
        residual = np.sum((y - y_hat)**2)
        return residual
    

    def _fit(self, X, y):
        """
        Perform ONE random-search improvement step.
        """
        old_theta = self._theta.copy()
        old_loss = self.score(X, y)

        # add random noise to parameters
        self._theta += np.random.normal(scale=self.noise_scale, size=self._theta.shape)
        new_loss = self.score(X, y)

        # accept only if improved
        if new_loss < old_loss:
            return new_loss
        else:
            self._theta = old_theta
            return old_loss
       
    def fit(self, X, y):
        """
        Run multiple improvement steps.
        """

        self.loss_ = []

        for i in range(self.n_max_iter):
            loss = self._fit(X, y)
            self.loss_.append(loss)

        return self

        
if __name__ == '__main__':
   
    # Example data
    X = np.vstack(np.linspace(0, 10, num=10))
    y = X.ravel()*2 + 3 + np.random.normal(0, 1, size=len(X))

    # Plot the data
    import matplotlib.pyplot as plt
    plt.figure(figsize=(8, 4))
    plt.subplot(1, 2, 1)
    plt.plot(X.ravel(), y, 'o', label="Data")
    model = LinearRegression(n_order=2)
    plt.plot(X.ravel(), model.predict(X), '-', label="Untrained model")
    plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(X.ravel(), y, 'o', label="Data")
    model.fit(X, y)
    plt.plot(X.ravel(), model.predict(X), '-', label="Trained model")
    plt.legend()
    plt.show()