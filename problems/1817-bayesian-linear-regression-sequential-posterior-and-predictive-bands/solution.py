import numpy as np

def posterior(X, y, m0, S0, sigma2):
    posterior_covariance = np.linalg.inv(
        np.linalg.inv(S0) + np.dot(X.T, X) / sigma2
    )
    posterior_mean = posterior_covariance @ (
    np.linalg.inv(S0) @ m0 + (X.T @ y) / sigma2
    )
    return posterior_mean, posterior_covariance

def sequential_posterior(X, y, m0, S0, sigma2):
    # return (mN, SN, means)
    m, S = m0, S0
    means = []
    for i in range(len(X)):
        m, S = posterior(X[i : i+1], y[i : i+1], m, S, sigma2)
        means.append(m)

    return m, S, np.array(means)


def predictive(X_test, mN, SN, sigma2):
    # return (mean, var)
    mean = X_test @ mN
    var = sigma2 + np.diag(np.dot(np.dot(X_test, SN), X_test.T))

    return mean, var 
