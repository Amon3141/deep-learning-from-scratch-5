import numpy as np

"""
Normal Functions
"""

def normal(x, mu=0, sigma=1):
    y = 1 / (np.sqrt(2*np.pi) * sigma) * np.exp(-(x - mu)**2 / (2 * sigma**2))
    return y

def multivariate_normal(x, mu, cov):
    det = np.linalg.det(cov)
    inv = np.linalg.inv(cov)
    D = len(x)
    z = 1 / np.sqrt((2 * np.pi) ** D * det)
    y = z * np.exp((x - mu).T @ inv @ (x - mu) / -2)
    return y

"""
Maximum Likelihood Estimation (最尤推定)
"""
    
# mu = mean, sigma = standard deviation
def normal_mle(xs):
    xs = np.asarray(xs)
    mu = np.mean(xs)
    var = np.var(xs, ddof=0)
    sigma = np.sqrt(var)
    return mu, sigma

# mu = mean, cov = covariance matrix
def multivariate_normal_mle(xs):
    xs = np.asarray(xs)
    mu = np.mean(xs, axis=0)
    cov = np.cov(xs, rowvar=False, bias=True)
    return mu, cov