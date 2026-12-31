"""Rigorous derivative enclosure for the frozen real coefficient map on a whole box.

Only basis *selection* uses approximate derivatives. All pass decisions use Arb,
including inverse, sign, guard and branch checks. Inputs are exact dyadic numbers.
"""
import math
import numpy as np
from flint import arb, arb_mat, ctx

ctx.prec = 192
GRID = range(12, 45, 4)


class Unresolved(Exception):
    pass


def require(condition, reason):
    if not condition:
        raise Unresolved(reason)


def column(values):
    return arb_mat([[x] for x in values])


def normalize(G, w):
    norm2 = (w.transpose()*G*w)[0, 0]
    require(norm2 > 0, "normalization")
    scale = norm2.sqrt()
    x = w / scale
    identity = arb_mat(np.eye(G.nrows()).tolist())
    return x, (identity - x*x.transpose()*G) / scale


def evaluate(G, pilot, w):
    """Return enclosures of D(w) and its derivative for a box of w values."""
    K = G.nrows()
    x, nx = normalize(G, w)
    h = (G*x).entries()
    clip, floor, threshold = arb(24)/25, arb(1)/10, arb(197)/200
    a, da = [], []
    for b in h:
        if abs(b) < clip:
            a.append(b)
            da.append(1)
        else:
            require(abs(b) > clip, "clip")
            a.append(clip if b > 0 else -clip)
            da.append(0)

    var = [1-2*b*c+c*c for b, c in zip(h, a)]
    # Half of d(var_i)/dh_i.
    half = [-c+(c-b)*s for b, c, s in zip(h, a, da)]
    require(all(v > arb(1)/10**16 for v in var), "residual variance")
    v = []
    dv = arb_mat(K, K)
    for i in range(K):
        guard = 0
        mass = arb(1)  # Diagonal residual correlation is identically one.
        dm = [arb(0) for _ in range(K)]
        for j in range(K):
            if abs(G[i, j]) > threshold:
                guard += 1
            else:
                require(abs(G[i, j]) < threshold, "guard")
            if i == j:
                continue
            cov = G[i, j] - h[i]*a[j] - a[i]*h[j] + a[i]*a[j]
            den = (var[i]*var[j]).sqrt()
            corr = cov/den
            mass += corr**6
            common = 6*corr**5/den
            dm[i] += common*(-a[j]+da[i]*(a[j]-h[j])-cov*half[i]/var[i])
            dm[j] = common*(-a[i]+da[j]*(a[i]-h[i])-cov*half[j]/var[j])
        if mass < guard:
            mass = arb(guard)
            dm = [arb(0)]*K
        elif guard > 1:
            require(mass > guard, "mass max")
        # For guard=1 the max is redundant since all sixth powers are nonnegative.
        require(mass > 0, "mass denominator")
        if 1-a[i]**2 > floor:
            d, dd = 1-3*a[i]**2/4, -3*a[i]*da[i]/2
        else:
            require(1-a[i]**2 < floor, "precision floor")
            d, dd = (1+3*floor)/4, arb(0)
        require(d > 0, "precision denominator")
        vi = a[i]/(mass*d)
        v.append(vi)
        for j in range(K):
            dv[i, j] = -vi*dm[j]/mass
        dv[i, i] += (da[i]/d-a[i]*dd/d**2)/mass

    v = column(v)
    anchor = (pilot.transpose()*G*v)[0, 0]
    require(abs(anchor) > 0, "orientation")
    sign = 1 if anchor > 0 else -1
    y, ny = normalize(G, v)
    out, no = normalize(G, x + y*sign)
    return out, no*(nx + ny*dv*G*nx*sign)


def choose_basis(case):
    G, z, c = arb_mat(case["G"]), column(case["pilot"]), column(case["center"])
    _, J = evaluate(G, z, c)
    eig, vectors = np.linalg.eig(np.array(J.mid().tolist(), dtype=float))
    cols = []
    for value, vec in zip(eig, vectors.T):
        if value.imag == 0:
            cols.append(vec.real)
        elif value.imag > 0:
            cols.extend((vec.real, vec.imag))
    P = np.column_stack(cols)
    if np.linalg.matrix_rank(P) < len(eig):
        P = np.eye(len(eig))
    return P.tolist()


def norm_inf(A):
    return max(sum(abs(A[i, j]) for j in range(A.ncols())).upper() for i in range(A.nrows()))


def upper(x):
    # Present a conservative binary64 upper bound, keeping comparisons in Arb.
    f = math.nextafter(float(x.upper()), math.inf)
    require(math.isfinite(f) and x <= arb(f), "report rounding")
    return f


def verify_case(case):
    G = arb_mat(case["G"])
    K = G.nrows()
    require(G == G.transpose() and all(G[i, i] == 1 for i in range(K)), "Gram structure")
    # Sylvester's criterion certifies a genuine norm for the rounded input.
    require(all(arb_mat([row[:i] for row in case["G"][:i]]).det() > 0
                for i in range(1, K+1)), "Gram positive definiteness")
    pilot, c, P = column(case["pilot"]), column(case["center"]), arb_mat(case["basis"])
    # arb_mat.inv raises on an unverified inverse.
    inv = P.inv()
    center_image, _ = evaluate(G, pilot, c)
    defect = norm_inf(inv*(center_image-c))
    distance = inv*(pilot-c)
    for j in GRID:
        r = arb(2)**(-j)
        row = dict(panel=case["name"], regime=case["regime"], j=j, radius=2.**(-j),
                   defect_upper=upper(defect), pilot_in=norm_inf(distance) <= r,
                   pilot_out=any(abs(b) > r for b in distance.entries()),
                   q_upper=None, certified=False, reason="")
        try:
            box = c + P*column([arb(0, 2.**(-j)) for _ in range(K)])
            _, jac = evaluate(G, pilot, box)
            q = norm_inf(inv*jac*P)
            row["q_upper"] = upper(q)
            require(q < 1, "derivative")
            require(defect < (1-q)*r, "defect")
            row["certified"] = True
        except Unresolved as e:
            row["reason"] = str(e)
        yield row
