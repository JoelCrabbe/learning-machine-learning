import numpy as np
class LinearRegression:
    def __init__(self, n_features, learning_rate=0.01, n_iterations=1000):
        self.n_features = n_features
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations

        # initialise theta as a random vector
        self.theta = np.random.randn(self.n_features+1,1)
        
    def mse(self, y_true, y_pred):
        """
        y_true.shape and y_pred.shape should be (m,1) where m is the number of instances/rows, each row is a label.

        """
        m = len(y_true)
        return np.sum((y_true - y_pred) ** 2) / m
    
    def predict(self, X: np.ndarray):
        """
        X.shape should be (m,n) where m is the number of instances/rows and n is the number of features

        """
        m = X.shape[0]
        X_1 = np.c_[np.ones((m,1)), X]
        return X_1 @ self.theta
    
    def batch_gradient_descent(self, X, y):
        """
        X.shape should be (m,n) where m is the number of instances/rows and n is the number of features.
        
        y.shape should be (m,1) where m is the number of instances/rows. y contains the true values for each instance.
        
        """
        # initialise theta as a random vector
        self.theta = np.random.randn(self.n_features+1,1)

        m = X.shape[0]
        X_1 = np.c_[np.ones((m,1)), X]

        # to do one update of the gradient vector, the algorithm uses the entire dataset, this can make it slow on large datasets
        for _ in range(self.n_iterations):
            grad = 2/m * (X_1.T @ (X_1 @ self.theta - y))
            self.theta -= self.learning_rate * grad
    
    def stochastic_gradient_descent(self, X, y):
        """
        X.shape should be (m,n) where m is the number of instances/rows and n is the number of features.
        
        y.shape should be (m,1) where m is the number of instances/rows. y contains the true values for each instance.
        
        """

        # initialise theta as a random vector
        self.theta = np.random.randn(self.n_features+1,1)

        n_epochs = 100
        m = X.shape[0] 

        for _ in range(n_epochs):
            for _ in range(m):
                random_index = np.random.randint(m)
                X_1 = np.c_[np.ones((m,1)), X]
                xi = X_1[random_index:random_index+1]
                yi = y[random_index:random_index+1]
                grad = 2 * (xi.T @ (xi @ self.theta - yi))
                self.theta -= self.learning_rate * grad

    def normal_equation(self, X, y):
        """
        X.shape should be (m,n) where m is the number of instances/rows and n is the number of features.

        y.shape should be (m,1) where m is the number of instances/rows. y contains the true values for each instance.

        """
        # initialise theta as a random vector
        self.theta = np.random.randn(self.n_features+1,1)

        m = X.shape[0]
        X_1 = np.c_[np.ones((m,1)), X]

        # I am using pinv() so that if an inverse does not exist then it takes the "next best possible inverse"
        self.theta = (np.linalg.pinv(X_1.T @ X_1)) @ (X_1.T @ y)
    
    def __str__(self):
        return f"LinearRegression(n_features={self.n_features})"

    def __repr__(self):
        return f"theta = {self.theta}, shape = {self.theta.shape}"