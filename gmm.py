import numpy as np

class GMM:
    def __init__(self, n_components=3, max_iter=100, tol=1e-4, random_state=None):
        self.n_components = n_components
        self.max_iter = max_iter
        self.tol = tol
        if random_state is not None:
            np.random.seed(random_state)

    def _multivariate_gaussian(self, X, mu, Sigma):
        d = X.shape[1]
        Sigma = Sigma + np.eye(d) * 1e-6
        det = np.linalg.det(Sigma)
        inv = np.linalg.inv(Sigma)
        norm_const = 1.0 / (np.power((2 * np.pi), float(d) / 2) * np.sqrt(det))
        
        x_mu = X - mu
        result = np.exp(-0.5 * np.sum(np.dot(x_mu, inv) * x_mu, axis=1))
        return norm_const * result

    def fit(self, X):
        n_samples, n_features = X.shape

        idx = np.random.choice(n_samples, self.n_components, replace=False)
        self.mu = X[idx]
        self.Sigma = [np.eye(n_features) for _ in range(self.n_components)]
        self.pi = np.ones(self.n_components) / self.n_components
        self.gamma = np.zeros((n_samples, self.n_components))

        log_likelihood = 0

        for step in range(self.max_iter):
            for k in range(self.n_components):
                self.gamma[:, k] = self.pi[k] * self._multivariate_gaussian(X, self.mu[k], self.Sigma[k])
            
            sum_prob = np.sum(self.gamma, axis=1)
            new_log_likelihood = np.sum(np.log(sum_prob))

            self.gamma = self.gamma / sum_prob[:, np.newaxis]

            N_k = np.sum(self.gamma, axis=0)

            for k in range(self.n_components):
                self.mu[k] = np.sum(self.gamma[:, k, np.newaxis] * X, axis=0) / N_k[k]
                
                x_mu = X - self.mu[k]
                self.Sigma[k] = np.dot((self.gamma[:, k, np.newaxis] * x_mu).T, x_mu) / N_k[k]
                self.pi[k] = N_k[k] / n_samples

            if np.abs(new_log_likelihood - log_likelihood) < self.tol:
                break
            log_likelihood = new_log_likelihood

        return self

    def predict(self, X):
        gamma = np.zeros((X.shape[0], self.n_components))
        for k in range(self.n_components):
            gamma[:, k] = self.pi[k] * self._multivariate_gaussian(X, self.mu[k], self.Sigma[k])
        return np.argmax(gamma, axis=1)