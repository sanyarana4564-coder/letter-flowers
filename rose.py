"""One giant rose. The camera is born in its heart, and returns there."""
import math

import numpy as np
import torch

import bloom
from bloom import CELL_H, CELL_W, DEV, GOLDEN, T, curve, grown, leaf, look, smooth, tube, write_rows

# ---- change these ----
DEEP = (0.13, 0.00, 0.012)
RED = (0.80, 0.008, 0.035)
EDGE = (1.00, 0.13, 0.13)
GOLD = (1.00, 0.62, 0.20)
HOT = (1.00, 0.50, 0.24)
PETALS = 42
SIZE = 1.25

bloom.AIR.update(seed=58, dim=(0.26, 0.03, 0.04), pale=(0.66, 0.26, 0.16), wide=0.85, tall=0.90)
bloom.TONES.update(string=(255, 190, 140), number=(255, 214, 130), keyword=(255, 62, 62),
                   name=(255, 224, 206), operator=(196, 128, 112), line=(70, 18, 16))


class Rose:
    """Petals wrapped around one another, from a tight heart to a wide skirt."""

    def __init__(self, rng, fine=0.62):
        self.cw, self.ch = CELL_W * fine, CELL_H * fine
        cols = {k: [] for k in "x y c yn az q L W p start rim".split()}
        for n in range(PETALS):
            q = n / (PETALS - 1)
            L, half = 0.80 + 0.42 * q, 0.30 + 0.50 * q ** 0.8
            x, y, c = write_rows(half, L, self.cw, self.ch, 5 * n)
            phase = rng.uniform(0, 6.28)
            yn = y / (L * (1 - 0.035 * np.abs(np.sin(2.2 * x / half + phase))))
            tip = np.clip((yn - 0.66) / 0.34, 0, 1)
            edge = half * np.clip(yn, 0, 1) ** 0.42 * np.sqrt(1 - tip ** 2.4)
            keep = (np.abs(x) < edge) & (yn < 1)
            row = dict(x=x, y=y, c=c, yn=yn, az=n * GOLDEN + rng.normal(0, 0.10), q=q, L=L, W=half, p=phase,
                       start=0.7 + 4.9 * q ** 0.9, rim=np.abs(x) / np.maximum(edge, 1e-6))
            for k, v in row.items():
                cols[k].append(np.broadcast_to(v, x.shape)[keep])
        for k, v in cols.items():
            setattr(self, k, T(np.concatenate(v)))
        yn, rim = self.yn[:, None].clamp(0, 1), self.rim[:, None]
        col = torch.lerp(T(DEEP), T(RED), (1.5 * yn ** 1.3).clamp(0, 1))
        lip = (((yn - 0.80) / 0.20).clamp(0, 1) + 0.6 * ((rim - 0.8) / 0.2).clamp(0, 1) * yn).clamp(0, 1)
        vein = torch.sin(self.x / self.W * 26 + self.p)[:, None] ** 2
        self.col = torch.lerp(col, T(EDGE), 0.75 * lip) * (0.80 + 0.20 * vein)
        self.born = self.start + 1.5 * self.yn

    def bend(self, x, y, o):
        """Every petal follows two arcs: a cup, then a lip that rolls outwards."""
        q, rad = self.q, math.pi / 180
        a0 = rad * torch.lerp(80 - 34 * q, 84 - 72 * q ** 0.8, o)
        a1 = rad * torch.lerp(97 + 2 * q, 95 - 24 * q ** 1.3, o)
        a2 = rad * torch.lerp(106 + 4 * q, 100 - 128 * q ** 1.4, o)
        s1, s2 = 0.66 * self.L, 0.34 * self.L
        k1, k2 = (a1 - a0) / s1 + 1e-3, (a2 - a1) / s2 - 1e-3
        u, v = y.clamp(max=s1), (y - s1).clamp_min(0)
        b = a0 + k1 * u
        r = 0.235 - 0.13 * q + (b.sin() - a0.sin()) / k1
        h = 0.03 * (1 - q) + (a0.cos() - b.cos()) / k1
        a = b + k2 * v
        r = r + (a.sin() - b.sin()) / k2
        h = h + (b.cos() - a.cos()) / k2
        rho = torch.lerp(0.25 + 0.20 * q, 0.27 + 0.55 * q, o)
        side, lift = rho * torch.sin(x / rho), rho * (1 - torch.cos(x / rho))
        f = (y / self.L) ** 3 * (0.3 + 0.7 * q)
        lift = lift + f * (0.030 * torch.sin(5 * x / self.W + self.p) + 0.012 * torch.sin(13 * x / self.W + 2 * self.p))
        r, h = r - a.sin() * lift, h + a.cos() * lift
        ca, sa = self.az.cos(), self.az.sin()
        return torch.stack([r * ca + side * sa, h, r * sa - side * ca], -1) * SIZE

    def cells(self, t):
        o = ((t - self.start - 0.9) / 3.6).clamp(0, 1)
        o = o * o * (3 - 2 * o) + 0.015 * torch.sin(1.1 * t + 5 * self.q)
        P = self.bend(self.x, self.y, o)
        U = self.bend(self.x + self.cw / 2, self.y, o) - P
        V = self.bend(self.x, self.y + self.ch / 2, o) - P
        r = torch.hypot(P[:, 0], P[:, 2])[:, None]
        glow = smooth(9.8, 12.6, t) * torch.exp(-(r / 0.42) ** 2)               # a light wakes up inside
        col = torch.lerp(self.col, T(GOLD), 0.45 * glow) * (1 + 0.5 * glow)
        return P, U, V, col, self.c.long(), self.born


PAGE = ["사랑해     我爱你", "kocham cię ti amo", "愛してる je t'aime", "seni seviyorum",
        "я тебя люблю", "i love you akshat", "σ'αγαπώ", "te amo", "♥"]


def letter():
    """The page in the heart of the rose, typeset in the shape of a heart."""
    w, h, rows = 0.0268, 0.0485, []
    for j, text in enumerate(reversed(PAGE)):                       # written from the bottom up
        c = bloom.spell(text)
        x = (np.arange(len(c)) - (len(c) - 1) / 2) * w
        rows.append(np.stack([x, 0 * x + (4 - j) * h, c, -0.75 + 0.22 * j + 0.95 * (x + 0.26)], 1)[c > 0])
    x, z, c, born = T(np.concatenate(rows)).T
    o = 0 * x
    P = torch.stack([x, 0.83 - 0.5 * x * x, z], -1)
    return P, torch.stack([o + w / 2, -x * w / 2, o], -1), T([0.0, 0.0, -h / 2]).expand_as(P), \
        T(GOLD).expand_as(P) * 0.95, c * (1 + bloom.SIDES), born


def dust(t, eye, d, count=420):
    """Glowing letters that float upwards around the rose."""
    rng = np.random.default_rng(bloom.SEED + 5)
    a, r = rng.uniform(0, 6.28, count), 1.5 + 4.5 * rng.uniform(0, 1, count) ** 0.7
    speed, ph = rng.uniform(0.10, 0.32, count), rng.uniform(0, 6.28, count)
    y = (rng.uniform(0, 7, count) + speed * t) % 7 - 3.0
    a = a + 0.05 * t
    spot = np.stack([r * np.cos(a) + 0.1 * np.sin(t + ph), y, r * np.sin(a)], 1)
    away = np.linalg.norm(spot - eye, axis=1) / d
    size = rng.uniform(0.012, 0.026, count) * smooth(3.0, 7.0, t) * np.clip((away - 0.75) / 0.25, 0, 1)   # none near the lens
    P = T(spot)
    spin = ph + 0.5 * t
    U = T(np.stack([np.cos(spin), 0 * a, np.sin(spin)], 1) * size[:, None] * 0.58)
    V = T(np.stack([0 * a, 0 * a + 1, 0 * a], 1) * size[:, None])
    edge = np.clip(np.minimum(y + 3.0, 4.0 - y) / 0.8, 0, 1) * (0.55 + 0.45 * np.sin(2.1 * t + ph))
    c = np.concatenate([bloom.line(60, 3 * k) for k in range(count // 60)])
    return P, U, V, T(GOLD) * T(1.6 * edge)[:, None], torch.as_tensor(c, device=DEV) * (1 + bloom.SIDES)


class Heart:
    def __init__(self):
        from scipy.interpolate import PchipInterpolator
        keys = np.array([  # time, turn, height angle, distance (log), target height
            (0.0, 0, 86, math.log(0.98), 0.80),
            (1.8, 14, 83, math.log(1.10), 0.80),
            (4.2, 95, 62, math.log(2.80), 0.66),
            (6.8, 172, 47, math.log(4.90), 0.42),
            (9.2, 232, 47, math.log(6.00), 0.22),
            (11.2, 284, 54, math.log(4.90), 0.42),
            (13.2, 336, 72, math.log(2.10), 0.74),
            (15.0, 360, 86, math.log(0.98), 0.80)])
        self.path = PchipInterpolator(keys[:, 0], keys[:, 1:])
        self.rose = Rose(np.random.default_rng(bloom.SEED))
        self.page = letter()
        green, fixed = np.array([0.05, 0.34, 0.16]), []
        way, length = curve([(0.30, -4.6, 0.1), (0.10, -3.2, -0.05), (-0.10, -1.7, 0.04), (0.0, -0.6, 0.0), (0, 0.04, 0)])
        fixed.append(tube(way, length, 0.055, 2.4, 3.2, green, 0.8))
        for k in range(9):                                      # thorns
            p, a = way[90 + 42 * k], 2.4 * k
            d = np.array([math.cos(a), 0.45, math.sin(a)])
            thorn, l2 = curve([p, p + 0.08 * d, p + 0.17 * d + [0, 0.03, 0]], 60)
            fixed.append(tube(thorn, l2, 0.013, 4.2 + 0.2 * k, 0.4, (0.42, 0.10, 0.08), 0.42))
        for k in range(5):                                      # sepals
            a = 2 * math.pi * k / 5 + 0.3
            fixed.append(leaf((0.05 * math.cos(a), 0.02, 0.05 * math.sin(a)), (math.cos(a), -0.28, math.sin(a)), 0.95, -0.16, 0.13, start=5.0))
        for p, a, s in ((way[330], 0.5, 5.8), (way[265], 3.5, 6.2), (way[190], 5.2, 5.4)):      # leaves, three by three
            d = np.array([math.cos(a), 0.42, math.sin(a)])
            twig, l2 = curve([p, p + 0.35 * d, p + 0.75 * d + [0, 0.02, 0]], 120)
            fixed.append(tube(twig, l2, 0.02, s, 0.6, green, 0.55))
            for turn, at, size in ((0.0, 1.0, 1.0), (0.95, 0.62, 0.74), (-0.95, 0.62, 0.74)):
                b = a + turn
                fixed.append(leaf(twig[int(119 * at)], (math.cos(b), 0.22, math.sin(b)), 0.95 * size, 0.28, 0.27 * size, start=s + 0.6 * at))
        tint = T([0.62, 0.60, 0.55])
        self.fixed = tuple(torch.cat(c) for c in zip(*[(P, U, V, col * (tint if i > 9 else 1.0), c, b)
                                                       for i, (P, U, V, col, c, b) in enumerate(fixed)]))

    def view(self, t):
        turn, high, d, y = self.path(t)
        turn, high, d = math.radians(turn), math.radians(high), math.exp(d)
        eye = np.array([math.sin(turn) * math.cos(high) * d, y + math.sin(high) * d, math.cos(turn) * math.cos(high) * d])
        return look(eye, (0.0, y, 0.0)), d, high

    def shot(self, t):
        cam, d, _ = self.view(t)
        cells = [grown(self.rose.cells(t), t, HOT), grown(self.fixed, t, HOT), grown(self.page, t, HOT, fade=True), dust(t, cam[0].cpu().numpy(), d)]
        rng = np.random.default_rng(bloom.SEED + 1)
        for P, U, V, col, c, b in bloom.loose_petals(rng, t):
            if (P.mean(0) - cam[0]).norm() > 0.6 * d:               # never right in front of the lens
                cells.append(grown((P, U, V, col * T([0.80, 0.12, 0.12]), c, b), t, HOT))
        return bloom.draw(cells, cam, (d + 0.8, d + 8.0))

    def frame(self, t):
        _, d, high = self.view(t)
        img, emit, cover = bloom.expose(self.shot, t, d, lambda t: self.view(t)[0])
        stage = bloom.finish(img, emit * (0.8 + 0.4 * smooth(1.0, 6.0, d)), 1 + 1.5 * math.exp(-d / 1.3))
        pan = 0.6 * (high - 0.42)
        sky = (bloom.smoke(t, pan) + bloom.sparkles(t, 30, pan)).clamp(0, 1)
        return bloom.develop(stage + (1 - stage) * sky * (1 - cover), t)


if __name__ == "__main__":
    bloom.main(Heart, "rose.mp4")
