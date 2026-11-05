"""Small NumPy pose operations; quaternion convention is wxyz everywhere."""
import numpy as np


def normalized(q):
    q = np.asarray(q, dtype=float)
    return q/max(np.linalg.norm(q), 1e-12)


def multiply(a, b):
    return np.r_[a[0]*b[0]-np.dot(a[1:], b[1:]),
                 a[0]*b[1:]+b[0]*a[1:]+np.cross(a[1:], b[1:])]


def conjugate(q):
    return q*np.array([1., -1., -1., -1.])


def matrix(q):
    w, x, y, z = normalized(q)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def from_euler(roll, pitch, yaw):
    cr, cp, cy = np.cos(np.array([roll, pitch, yaw])/2)
    sr, sp, sy = np.sin(np.array([roll, pitch, yaw])/2)
    return np.array([cr*cp*cy+sr*sp*sy, sr*cp*cy-cr*sp*sy,
                     cr*sp*cy+sr*cp*sy, cr*cp*sy-sr*sp*cy])


def euler(q):
    r = matrix(q)
    return np.array([np.arctan2(r[2, 1], r[2, 2]),
                     np.arcsin(np.clip(-r[2, 0], -1., 1.)),
                     np.arctan2(r[1, 0], r[0, 0])])


def rotation_error(target, actual):
    delta = normalized(multiply(target, conjugate(actual)))
    if delta[0] < 0:
        delta = -delta
    length = np.linalg.norm(delta[1:])
    return delta[1:]*(2*np.arctan2(length, delta[0])/max(length, 1e-12))


def rotation6(q):
    r = matrix(q)
    return np.r_[r[:, 0], r[:, 1]]


def interpolate(a, b, weight):
    """Shortest-path quaternion interpolation, including almost equal poses."""
    a, b = normalized(a), normalized(b)
    dot = np.dot(a, b)
    if dot < 0:
        dot, b = -dot, -b
    if dot > .9995:
        return normalized(a*(1-weight)+b*weight)
    angle = np.arccos(np.clip(dot, -1., 1.))
    return (np.sin((1-weight)*angle)*a+np.sin(weight*angle)*b)/np.sin(angle)


def smooth(x):
    x = np.clip(x, 0., 1.)
    return x*x*(3-2*x)


def wrap(angle):
    return (angle+np.pi)%(2*np.pi)-np.pi

