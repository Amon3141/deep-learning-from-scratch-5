import numpy as np
from normals import multivariate_normal

"""
GMM (Gaussian Mixture Model)
"""

def gmm(x, phis, mus, covs):
    K = len(phis) # number of normals
    y = 0
    for k in range(K):
        phi, mu, cov = phis[k], mus[k], covs[k]
        y += phi * multivariate_normal(x, mu, cov)
    return y

def likelihood(xs, phis, mus, covs):
    """
    likelihood = 1/N * \sum_{n=1}^N log(p(x_n | theta))
    """
    eps = 1e-8
    L = 0
    N = len(xs)
    for x in xs:
        y = gmm(x, phis, mus, covs)
        L += np.log(y + eps)
    return L / N

"""
Maximum Likelihood Estimation by EM algorithm
"""

def mle(xs, K=2, MAX_ITERS=100, THRESHOLD=1e-4):
    xs = np.asarray(xs)
    N = xs.shape[0]
    D = xs.shape[1]
    
    # Initial parameters
    phis = np.full(K, 1/K)
    idx = np.random.choice(N, size=K, replace=False)
    mus = np.array(xs)[idx]
    covs = np.stack([np.eye(D)] * K)
    
    # EM algorithm loop
    current_likelihood = likelihood(xs, phis, mus, covs)
    eps = 1e-8
    
    for iter in range(MAX_ITERS):
        # E-step
        qs = np.zeros((N, K))
        for n in range(N):
            x = xs[n]
            for k in range(K):
                phi, mu, cov = phis[k], mus[k], covs[k]
                qs[n, k] = phi * multivariate_normal(x, mu, cov)
            qs[n] /= (gmm(x, phis, mus, covs) + eps)
        
        # M-step
        qs_sum = qs.sum(axis=0)
        for k in range(K):
            # 1. phis
            phis[k] = qs_sum[k] / N
            
            # 2. mus
            c = 0
            for n in range(N):
                c += qs[n, k] * xs[n]
            mus[k] = c / (qs_sum[k] + eps)
            
            # 3. covs
            c = 0
            for n in range(N):
                z = xs[n] - mus[k]
                z = z[:, np.newaxis] # (D,) -> (D, 1)
                c += qs[n, k] * (z @ z.T)
            covs[k] = c / (qs_sum[k] + eps)
        
        # convergence check
        print(f'{current_likelihood:.3f}')
        
        next_likelihood = likelihood(xs, phis, mus, covs)
        diff = np.abs(next_likelihood - current_likelihood)
        current_likelihood = next_likelihood
        if (diff < THRESHOLD):
            break