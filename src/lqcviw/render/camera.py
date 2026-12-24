"""Câmera orbital com quatérnio (sem singularidade de Euler), ortográfica ou em perspectiva."""
from dataclasses import dataclass, field

import numpy as np


def _qmul(a, b):
    w, x, y, z = a
    p, q, r, s = b
    return np.array([w * p - x * q - y * r - z * s, w * q + x * p + y * s - z * r, w * r - x * s + y * p + z * q, w * s + x * r - y * q + z * p])


@dataclass
class Camera:
    center: np.ndarray = field(default_factory=lambda: np.zeros(3))
    quat: np.ndarray = field(default_factory=lambda: np.array([1.0, 0, 0, 0]))
    scale: float = 6.0          # meia altura visível no plano do alvo, Å
    ortho: bool = False
    fov: float = 24.0
    radius: float = 6.0         # raio da cena, para os planos de corte
    shift: np.ndarray = field(default_factory=lambda: np.zeros(2))  # deslocamento em frações da meia altura

    def copy(self):
        return Camera(self.center.copy(), self.quat.copy(), self.scale, self.ortho, self.fov, self.radius, self.shift.copy())

    @property
    def matrix(self):
        w, x, y, z = self.quat
        return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                         [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                         [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])

    def set_matrix(self, r):
        """Define a orientação a partir de uma rotação própria."""
        w = np.sqrt(max(0, 1 + r[0, 0] + r[1, 1] + r[2, 2])) / 2
        if w > 1e-3:
            q = np.array([w, (r[2, 1] - r[1, 2]) / (4 * w), (r[0, 2] - r[2, 0]) / (4 * w), (r[1, 0] - r[0, 1]) / (4 * w)])
        else:
            k = int(np.argmax(np.diag(r)))
            i, j = (k + 1) % 3, (k + 2) % 3
            s = 2 * np.sqrt(max(1e-12, 1 + r[k, k] - r[i, i] - r[j, j]))
            q = np.zeros(4)
            q[1 + k], q[1 + i], q[1 + j], q[0] = s / 4, (r[i, k] + r[k, i]) / s, (r[j, k] + r[k, j]) / s, (r[j, i] - r[i, j]) / s
        self.quat = q / np.linalg.norm(q)

    @property
    def distance(self):
        return self.scale / np.tan(np.radians(self.fov / 2))

    def rotate(self, axis, angle):
        """Rotação em torno de um eixo da tela (radianos)."""
        a = np.asarray(axis, float)
        n = np.linalg.norm(a)
        if n < 1e-12:
            return
        q = np.concatenate([[np.cos(angle / 2)], np.sin(angle / 2) * a / n])
        self.quat = _qmul(q, self.quat)
        self.quat /= np.linalg.norm(self.quat)

    def view(self):
        m = np.eye(4)
        m[:3, :3] = self.matrix
        m[:3, 3] = -self.matrix @ self.center + np.array([self.shift[0] * self.scale, self.shift[1] * self.scale, -self.distance])
        return m

    def projection(self, aspect):
        d, r = self.distance, self.radius + 4.0
        near, far = max(0.02 * d, d - r), d + r
        m = np.zeros((4, 4))
        if self.ortho:
            near = d - r
            m[0, 0], m[1, 1] = 1 / (self.scale * aspect), 1 / self.scale
            m[2, 2], m[2, 3], m[3, 3] = -2 / (far - near), -(far + near) / (far - near), 1
        else:
            f = 1 / np.tan(np.radians(self.fov / 2))
            m[0, 0], m[1, 1] = f / aspect, f
            m[2, 2], m[2, 3], m[3, 2] = -(far + near) / (far - near), -2 * far * near / (far - near), -1
        return m

    def project(self, points, w, h):
        """Coordenadas de tela (x, y para baixo) e profundidade em Å a partir da câmera."""
        p = np.atleast_2d(points)
        v = p @ self.matrix.T + self.view()[:3, 3]
        k = self.scale if self.ortho else -v[:, 2] * np.tan(np.radians(self.fov / 2))
        k = np.where(np.abs(k) < 1e-9, 1e-9, k)
        s = h / 2 / k
        return np.column_stack([w / 2 + v[:, 0] * s, h / 2 - v[:, 1] * s, -v[:, 2]])

    def ray(self, x, y, w, h):
        """Origem e direção no espaço da molécula para um ponto da tela."""
        u, v = (x - w / 2) / (h / 2), (h / 2 - y) / (h / 2)
        r, t = self.matrix, self.view()[:3, 3]
        if self.ortho:
            o, d = np.array([u * self.scale, v * self.scale, 0]), np.array([0, 0, -1.0])
        else:
            k = np.tan(np.radians(self.fov / 2))
            o, d = np.zeros(3), np.array([u * k, v * k, -1.0])
            d /= np.linalg.norm(d)
        return r.T @ (o - t), r.T @ d

    def screen_to_plane(self, x, y, w, h, through):
        """Ponto no plano paralelo à tela que passa por ``through``."""
        o, d = self.ray(x, y, w, h)
        n = self.matrix[2]
        return o + d * ((np.asarray(through) - o) @ n) / (d @ n)

    def fit(self, coords, radii=1.0, aspect=1.4, reorient=False):
        """Enquadra a cena; opcionalmente orienta o plano de maior extensão para a tela."""
        x = np.atleast_2d(coords)
        self.shift = np.zeros(2)
        if not x.size:              # estrutura vazia: nada a enquadrar
            return
        self.center = (x.min(0) + x.max(0)) / 2
        if reorient and len(x) > 1:
            q = x - x.mean(0)
            _, _, vt = np.linalg.svd(q.T @ q)
            if np.linalg.det(vt) < 0:
                vt[2] *= -1
            self.set_matrix(vt)
            tilt = np.radians(14)
            self.rotate([1, 0, 0], tilt)
            self.rotate([0, 1, 0], -tilt * 0.8)
        y = (x - self.center) @ self.matrix.T
        r = np.broadcast_to(radii, len(x))
        lo, hi = (y - r[:, None]).min(0), (y + r[:, None]).max(0)
        self.center = self.center + self.matrix.T @ np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, 0])
        self.radius = float(np.linalg.norm(x - self.center, axis=1).max() + np.max(r) + 1)
        half = max((hi[1] - lo[1]) / 2, (hi[0] - lo[0]) / 2 / aspect, 1.9)        # moléculas pequenas não enchem a tela
        depth = 0 if self.ortho else (hi[2] - lo[2]) / 2 * np.tan(np.radians(self.fov / 2))
        self.scale = float(half * 1.12 + depth)
