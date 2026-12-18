"""Small-angle accuracy of the Lie family, with and without CUDA fast math.

A quotient such as sin(t)/t or (t - sin t)/t^3 divides a rounding error by a
power of the angle. In single precision (1 - cos t)/t^2 loses everything below
t ~ 3e-4, and under `-use_fast_math` the sine carries an absolute error near
1e-7, so sin(t)/t is wrong by 1e-7/t. The library therefore switches to power
series below `series_angle<T>()`. These tests sweep the angle from 1e-9 to 3 rad
through that switch, in a regular and a fast-math build of the same driver,
against float64 references: closed forms with long series written here, and
Pinocchio for the SE(3) maps and their Jacobians.

Inputs reach the device as float32, so every reference is evaluated on the
float32-rounded inputs.
"""
import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import test_robotics as tr

try:
    import pinocchio as pin
    _FF = pin.Model()
    _FF.addJoint(0, pin.JointModelFreeFlyer(), pin.SE3.Identity(), "ff")
except Exception:                                    # pragma: no cover
    pin = None

MATH = ["regular", "fast"]
MODELS = ["block", "thread"]
# absolute tolerance on O(1) quantities, per build and precision
TOL = {("regular", "f32"): 2e-6, ("fast", "f32"): 5e-6,
       ("regular", "f64"): 1e-11, ("fast", "f64"): 1e-11}
ANGLES = np.concatenate([np.logspace(-9, math.log10(0.5), 43),
                         [0.49, 0.5, 0.51, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0]])
N = len(ANGLES)


class _Bins(dict):
    """Route test_robotics._run to the regular or the fast-math driver."""
    def __init__(self, bins, math_mode):
        super().__init__()
        self["robotics"] = bins["robotics" if math_mode == "regular"
                                else "robotics_fastmath"]


def _run(bins, math_mode, op, model, dtype, inputs):
    return tr._run(_Bins(bins, math_mode), op, model, dtype, inputs, p=N)


def _phis(seed):
    rng = np.random.default_rng(seed)
    ax = rng.standard_normal((N, 3))
    ax /= np.linalg.norm(ax, axis=1, keepdims=True)
    return tr._f32((ax*ANGLES[:, None]).astype(np.float32))


def _rhos(seed):
    return tr._f32(np.random.default_rng(seed).uniform(-1, 1, (N, 3)).astype(np.float32))


def _series(x, first_factorial, sign0=1.0, terms=12):
    """sum_j sign0 (-1)^j x^j / (first_factorial + 2j)!"""
    return sum(sign0*(-1)**j*x**j/math.factorial(first_factorial + 2*j)
               for j in range(terms))


def _coefs(t):
    """a = sin t/t, b = (1 - cos t)/t^2, c = (t - sin t)/t^3 in float64."""
    if t < 0.3:
        x = t*t
        return _series(x, 1), _series(x, 2), _series(x, 3)
    return math.sin(t)/t, (1 - math.cos(t))/t**2, (t - math.sin(t))/t**3


_BERNOULLI = [1/6, 1/30, 1/42, 1/30, 5/66, 691/2730, 7/6, 3617/510]


def _inv_coef(t):
    """e = 1/t^2 - cot(t/2)/(2t) = sum_k |B_2k| t^(2k-2)/(2k)!"""
    if t < 0.3:
        return sum(b*t**(2*k)/math.factorial(2*k + 2) for k, b in enumerate(_BERNOULLI))
    return 1/t**2 - math.cos(t/2)/(2*t*math.sin(t/2))


def _mat(phi, ca, cb):
    S = tr._skew_np(phi)
    return np.eye(3) + ca*S + cb*(S @ S)


def _check(got, want, math_mode, dtype, what, scale=1.0):
    err = np.abs(np.asarray(got, float) - np.asarray(want, float)).max(axis=-1)
    worst = int(np.argmax(err))
    assert err[worst] <= TOL[(math_mode, dtype)]*scale, (
        f"{what} [{math_mode}, {dtype}]: error {err[worst]:.3e} at angle "
        f"{ANGLES[worst]:.3e} rad")


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("dtype", tr.DTYPES)
@pytest.mark.parametrize("math_mode", MATH)
def test_quat_exp_sweep(bins, math_mode, dtype, model):
    phi = _phis(1)
    out = _run(bins, math_mode, "quat_exp", model, dtype, [phi])
    t = np.linalg.norm(phi, axis=1)
    sinc = np.array([_coefs(h)[0] for h in 0.5*t])
    # vector part relative to the angle: an absolute test cannot see sin(t)/t at 1e-9
    _check(out[:, :3]/t[:, None], 0.5*sinc[:, None]*phi/t[:, None],
           math_mode, dtype, "quat_exp vector part / angle")
    _check(out[:, 3:], np.cos(0.5*t)[:, None], math_mode, dtype, "quat_exp w")


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("dtype", tr.DTYPES)
@pytest.mark.parametrize("math_mode", MATH)
def test_so3_maps_sweep(bins, math_mode, dtype, model):
    phi = _phis(2)
    want = {"so3_exp": [], "so3_rjac": [], "so3_ljac": [], "so3_rjac_inv": [],
            "so3_ljac_inv": []}
    for v in phi:
        t = float(np.linalg.norm(v))
        a, b, c = _coefs(t)
        e = _inv_coef(t)
        want["so3_exp"].append(_mat(v, a, b))
        want["so3_rjac"].append(_mat(v, -b, c))
        want["so3_ljac"].append(_mat(v, b, c))
        want["so3_rjac_inv"].append(_mat(v, 0.5, e))
        want["so3_ljac_inv"].append(_mat(v, -0.5, e))
    for op, mats in want.items():
        out = _run(bins, math_mode, op, model, dtype, [phi])
        ref = np.stack([m.T.ravel() for m in mats])          # column-major
        _check(out, ref, math_mode, dtype, op)


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("dtype", tr.DTYPES)
@pytest.mark.parametrize("math_mode", MATH)
def test_se3_retract_sweep(bins, math_mode, dtype, model):
    phi, rho = _phis(3), _rhos(4)
    rng = np.random.default_rng(5)
    q = rng.standard_normal((N, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    pose = np.hstack([rng.uniform(-1, 1, (N, 3)), q])
    pose = tr._f32(pose.astype(np.float32))
    out = _run(bins, math_mode, "se3_retract", model, dtype, [pose, rho, phi])
    want = []
    for i in range(N):
        qi = pose[i, 3:]/np.linalg.norm(pose[i, 3:])
        Rq = Rotation.from_quat(qi)
        t = float(np.linalg.norm(phi[i]))
        a, b, c = _coefs(t)
        h = 0.5*t
        dq = np.concatenate([0.5*_coefs(h)[0]*phi[i], [math.cos(h)]])
        qn = (Rq*Rotation.from_quat(dq/np.linalg.norm(dq))).as_quat()
        want.append(np.concatenate([pose[i, :3] + Rq.apply(_mat(phi[i], b, c) @ rho[i]), qn]))
    want = np.array(want)
    got = out.astype(float).copy()
    got[:, 3:] = tr._sign_align(got[:, 3:], want[:, 3:])
    # the float32-rounded input quaternion is unit only to 1e-7; allow for it
    _check(got, want, math_mode, dtype, "se3_retract", scale=4.0 if dtype == "f32" else 3e4)


def _q_coefs(t):
    """Barfoot's Q coefficients: c1 = (t - sin t)/t^3, c2 = (1 - t^2/2 - cos t)/t^4,
    c3 = -(c2 - 3 (t - sin t - t^3/6)/t^5)/2."""
    if t < 0.3:
        x = t*t
        c1, c2, d = _series(x, 3), _series(x, 4, -1.0), _series(x, 5, -1.0)
    else:
        c1 = (t - math.sin(t))/t**3
        c2 = (1 - 0.5*t*t - math.cos(t))/t**4
        d = (t - math.sin(t) - t**3/6)/t**5
    return c1, c2, -0.5*(c2 - 3*d)


def _jac_v_np(rho, phi):
    """SE(3) right Jacobian [[Jr, Q], [0, Jr]], Q = Q_left(-rho, -phi) (Barfoot)."""
    t = float(np.linalg.norm(phi))
    _, b, c = _coefs(t)
    c1, c2, c3 = _q_coefs(t)
    P, R = tr._skew_np(-phi), tr._skew_np(-rho)
    Q = (0.5*R + c1*(P @ R + R @ P + P @ R @ P)
         - c2*(P @ P @ R + R @ P @ P - 3*P @ R @ P)
         + c3*(P @ R @ P @ P + P @ P @ R @ P))
    J = np.zeros((6, 6))
    J[:3, :3] = J[3:, 3:] = _mat(phi, -b, c)
    J[:3, 3:] = Q
    return J


@pytest.mark.skipif(pin is None, reason="needs pinocchio")
@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("dtype", tr.DTYPES)
@pytest.mark.parametrize("math_mode", MATH)
def test_se3_jacobians_sweep(bins, math_mode, dtype, model):
    """dIntegrate ARG0 and ARG1 through the series switch, and the transpose
    acting on a covector (the product a solver's backward pass forms).

    The ARG1 reference is the closed form above with long series. Pinocchio
    4.1.0 is not usable for it between about 1e-4 and 1e-2 rad: its float64
    dIntegrate ARG1 is off by up to 3e-5 just above its own series switch. It
    fixes the sign convention here at the angles where it is accurate.
    """
    phi, rho = _phis(6), _rhos(7)
    lam = np.random.default_rng(8).uniform(-1, 1, (N, 6))
    q0 = pin.neutral(_FF)
    refs = {
        "se3_jac_q": np.stack([pin.dIntegrate(_FF, q0, np.concatenate([rho[i], phi[i]]),
                                              pin.ArgumentPosition.ARG0) for i in range(N)]),
        "se3_jac_v": np.stack([_jac_v_np(rho[i], phi[i]) for i in range(N)]),
    }
    for i in np.flatnonzero((ANGLES < 5e-5) | (ANGLES > 0.05)):
        want = pin.dIntegrate(_FF, q0, np.concatenate([rho[i], phi[i]]),
                              pin.ArgumentPosition.ARG1)
        np.testing.assert_allclose(refs["se3_jac_v"][i], want, rtol=0, atol=1e-10,
                                   err_msg="reference disagrees with Pinocchio")
    for op, ref in refs.items():
        out = _run(bins, math_mode, op, model, dtype, [rho, phi])
        got = np.stack([o.reshape(6, 6, order="F") for o in out.astype(float)])
        _check(got.reshape(N, 36), ref.reshape(N, 36), math_mode, dtype, op)
        _check(np.einsum("nji,nj->ni", got, lam), np.einsum("nji,nj->ni", ref, lam),
               math_mode, dtype, f"{op} transpose on a covector", scale=3.0)


@pytest.mark.skipif(pin is None, reason="needs pinocchio")
@pytest.mark.parametrize("dtype", tr.DTYPES)
@pytest.mark.parametrize("math_mode", MATH)
def test_se3_difference_sweep(bins, math_mode, dtype):
    """difference(q0, integrate(q0, v)) on the float32-rounded poses."""
    phi, rho = _phis(9), _rhos(10)
    rng = np.random.default_rng(11)
    q0s, q1s = [], []
    for i in range(N):
        q0 = pin.randomConfiguration(_FF, -np.ones(7), np.ones(7))
        q0[:3] = rng.uniform(-1, 1, 3)
        q0s.append(q0)
        q1s.append(pin.integrate(_FF, q0, np.concatenate([rho[i], phi[i]])))
    q0s, q1s = tr._f32(np.array(q0s, np.float32)), tr._f32(np.array(q1s, np.float32))
    out = _run(bins, math_mode, "se3_difference", "block", dtype, [q0s, q1s])
    ref = []
    for a, b in zip(q0s, q1s):
        a, b = a.copy(), b.copy()
        a[3:] /= np.linalg.norm(a[3:]); b[3:] /= np.linalg.norm(b[3:])
        ref.append(pin.difference(_FF, a, b))
    _check(out, np.array(ref), math_mode, dtype, "se3_difference",
           scale=4.0 if dtype == "f32" else 3e4)
