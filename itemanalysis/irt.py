"""2PL IRT fit by marginal maximum likelihood (Bock-Aitkin EM) in numpy.

P(x=1 | theta) = 1 / (1 + exp(-a (theta - b)))     (logistic metric, D = 1)

The M-step is a vectorised Fisher-scoring update over all items at once.
Weak normal priors (a ~ N(1, 1.5^2), b ~ N(0, 3^2)) keep estimates finite for
extreme items, so strictly this is marginal MAP; with hundreds of students the
priors change estimates very little. ``a`` is allowed to go negative so that a
miskeyed item shows up as a negative slope instead of being clipped away.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def prob_2pl(theta, a, b) -> np.ndarray:
    theta = np.asarray(theta, float)
    z = np.multiply.outer(theta, np.asarray(a, float)) - np.asarray(a, float) * np.asarray(b, float)
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35, 35)))


def item_information(theta, a, b) -> np.ndarray:
    p = prob_2pl(theta, a, b)
    return (np.asarray(a, float) ** 2) * p * (1 - p)


def test_information(theta, a, b) -> np.ndarray:
    return item_information(theta, a, b).sum(axis=-1)


def _quadrature(n_points: int = 41, lim: float = 4.0):
    nodes = np.linspace(-lim, lim, n_points)
    w = np.exp(-0.5 * nodes ** 2)
    return nodes, w / w.sum()


@dataclass
class IRTResult:
    a: np.ndarray
    b: np.ndarray
    theta: np.ndarray          # EAP ability
    theta_se: np.ndarray       # posterior SD
    loglik: float
    n_iter: int
    converged: bool
    nodes: np.ndarray
    weights: np.ndarray


def fit_2pl(
    x: np.ndarray,
    max_iter: int = 300,
    tol: float = 1e-4,
    n_quad: int = 41,
    prior_a=(1.0, 1.5),
    prior_b=(0.0, 3.0),
) -> IRTResult:
    """Fit a 2PL model to a 0/1 matrix (students x items). NaN = missing."""
    x = np.asarray(x, float)
    if x.ndim != 2:
        raise ValueError("x must be 2-D (students x items)")
    obs = ~np.isnan(x)
    x0 = np.where(obs, x, 0.0)
    n, k = x.shape
    nodes, w = _quadrature(n_quad)

    # starting values from CTT
    p = np.clip(x0.sum(0) / np.maximum(obs.sum(0), 1), 0.02, 0.98)
    a = np.full(k, 1.0)
    b = -np.log(p / (1 - p)) / 1.7
    prev_ll = -np.inf
    converged = False
    it = 0
    for it in range(1, max_iter + 1):
        # E-step
        P = np.clip(prob_2pl(nodes, a, b), 1e-9, 1 - 1e-9)      # Q x k
        logP, log1P = np.log(P), np.log(1 - P)
        ll = x0 @ logP.T + (obs * (1 - x0)) @ log1P.T            # n x Q
        ll += np.log(w)[None, :]
        m = ll.max(axis=1, keepdims=True)
        post = np.exp(ll - m)
        marg = post.sum(axis=1, keepdims=True)
        loglik = float(np.sum(np.log(marg) + m))
        post /= marg
        r = post.T @ x0                                          # Q x k expected correct
        nq = post.T @ obs.astype(float)                          # Q x k expected attempts

        # M-step: a few Fisher-scoring steps, all items at once
        for _ in range(5):
            P = prob_2pl(nodes, a, b)
            resid = r - nq * P
            W = nq * P * (1 - P)
            d = nodes[:, None] - b[None, :]
            ga = (resid * d).sum(0) - (a - prior_a[0]) / prior_a[1] ** 2
            gb = (-a * resid.sum(0)) - (b - prior_b[0]) / prior_b[1] ** 2
            Iaa = (W * d ** 2).sum(0) + 1 / prior_a[1] ** 2
            Ibb = (a ** 2) * W.sum(0) + 1 / prior_b[1] ** 2
            Iab = (-a * (W * d).sum(0))
            det = Iaa * Ibb - Iab ** 2
            det = np.where(np.abs(det) < 1e-10, 1e-10, det)
            da = (Ibb * ga - Iab * gb) / det
            db = (-Iab * ga + Iaa * gb) / det
            a = np.clip(a + np.clip(da, -1, 1), -4.0, 4.0)
            b = np.clip(b + np.clip(db, -1, 1), -6.0, 6.0)
        if abs(loglik - prev_ll) < tol:
            converged = True
            break
        prev_ll = loglik

    # final EAP abilities
    P = np.clip(prob_2pl(nodes, a, b), 1e-9, 1 - 1e-9)
    ll = x0 @ np.log(P).T + (obs * (1 - x0)) @ np.log(1 - P).T + np.log(w)[None, :]
    post = np.exp(ll - ll.max(axis=1, keepdims=True))
    post /= post.sum(axis=1, keepdims=True)
    theta = post @ nodes
    se = np.sqrt(np.maximum(post @ nodes ** 2 - theta ** 2, 0))
    return IRTResult(a, b, theta, se, loglik, it, converged, nodes, w)
