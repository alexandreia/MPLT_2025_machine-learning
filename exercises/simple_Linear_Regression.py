import numpy as np

class SimpleLinearRegression: 
    def __init__(self):
        """Linear regression using a first order polynomial model for 2D data."""
        # _theta stores the model’s parameters. It has 2 number: Intercept (θ_0) and Slope (θ_1): ^y ​= θ_0 ​+ θ_1 * ​x
        #Starting with zeros means: Before training, the model predicts 0 for every x
        # y = slope * X + intercept
        self._theta = np.zeros(2, dtype=float) # theta stores the model's parameters; this is the parameter vector; the wieghts

    def predict(self, X):
        """Predicts outputs y from some input X. For a first order polynomial, 
        this is the line  ^y_i = _theta_0 + _theta_1 * x_i . Note that 
        the shape of the input X is (n, 1), and the shape of your prediction 
        should be (n, ).
        
        Takes input data X --> Produces predictions y_hat
        """ 

        # Extracting the x values
        x = X[:,0] #converts (n, 1) -> (n,); takes all rows and column 0
        
        #Computing predictions
        y_hat = self._theta[0] + self._theta[1] * x
        return y_hat


    def fit(self, X, y):
        """This method finds the slope and intercept for your data."""
        # Leave this as is. You will reimplement this in the next exercise.
        assert isinstance(X, np.ndarray), "X should be a numpy array"
        assert X.ndim == 2, "X should be a 2D array"
        assert isinstance(y, np.ndarray), "X should be a numpy array"
        assert y.ndim == 1, "y should be a 1D array"
        assert X.shape[0] == y.shape[0], "The number of datapoints in X and y must match"
        slope, intercept = np.polyfit(X.ravel(), y, 1) #Finds the best straight line through the data; 1 means first-order polynomial (a line); expects 1D arrays s rael() convers (n,1) to (n,)
        
        # Storing learned parameters
        self._theta[0] = intercept
        self._theta[1] = slope
        return self #This allows: model.fit(X, y).predict(X); common scikit-learn style


    def score(self, X, y): 
        """Returns the sum of squares residual for the given inputs and outputs. Smaller score = better fit.
        Steps:
        1. predict ^y, 
        2. substract from true y, 
        3. square the diff, 
        4. sum them up
        """
        assert isinstance(X, np.ndarray), "X should be a numpy array"
        assert X.ndim == 2, "X should be a 2D array"
        assert isinstance(y, np.ndarray), "X should be a numpy array"
        assert y.ndim == 1, "y should be a 1D array"
        assert X.shape[0] == y.shape[0], "The number of datapoints in X and y must match"

        y_hat = self.predict(X)
        residual = np.sum((y - y_hat)**2)
        return residual
    
       

if __name__ == '__main__':
   
    # Example data
    X = np.vstack(np.linspace(0, 10, num=10))
    y = X.ravel()*2 + 3 + np.random.normal(0, 1, size=len(X))

    # Plot the data
    import matplotlib.pyplot as plt
    plt.figure(figsize=(8, 4))
    plt.subplot(1, 2, 1)
    plt.plot(X.ravel(), y, 'o', label="Data")
    model = SimpleLinearRegression()
    plt.plot(X.ravel(), model.predict(X), '-', label="Untrained model")
    plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(X.ravel(), y, 'o', label="Data")
    model.fit(X, y)
    plt.plot(X.ravel(), model.predict(X), '-', label="Trained model")
    plt.legend()
    plt.show()
