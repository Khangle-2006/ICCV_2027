"""What to answer, what else to offer and what to ask, for ANY model that answers a click with nested masks and a predicted IoU for each of them
(LIGH, or a promptable segmenter that returns whole, part and subpart). No learned part; needs NumPy and OpenCV only.

    from decisions import Belief, nestedness
    nestedness(masks)                    # 1.0 if every mask lies inside the next larger one; the rules below assume that it is close to 1
    b = Belief(masks, scores)            # masks: H x W bool arrays, scores: the predicted IoU of each
    b.best()                             # index of the mask to show: the highest expected IoU among all masks one could draw (Proposition 1)
    b.alternatives(3)                    # indices of the answers to offer, each adding most to the expected IoU of the best of them
    q = b.question()                     # the pixel to ask about: "does it belong to the thing?" (Proposition 2); None if no reply would help
    b.reply(q.xy, yes=True)              # whoever can tell: a person, or a second touch that shows whether this point moves along
    b.best()
"""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Question:
    xy: tuple                  # pixel (x, y)
    yes: float                 # predicted chance of a yes
    gain: float                # what the reply is expected to add to the IoU of the best answer


def nestedness(masks):
    """mean over neighbours in size: the share of the smaller mask that lies inside the larger one"""
    m = sorted((np.asarray(x, bool) for x in masks), key=lambda x: x.sum())
    return float(np.mean([(a & b).sum() / max(a.sum(), 1) for a, b in zip(m, m[1:])])) if len(m) > 1 else 1.0


def belief(scores, sizes):
    """The belief p over which mask is the true region, so that the expected IoUs sum_l p_l min(s_k, s_l) / max(s_k, s_l) reproduce the scores (Proposition 3).
    Such a p >= 0 exists exactly if s * score(s), as a function of s^2, is concave and never falls. Otherwise the scores are replaced by the least curve of this
    form that is nowhere below them. sizes must increase. sum(p) < 1: the rest is a region that no mask expresses."""
    s, q = np.asarray(sizes, float), np.asarray(scores, float)
    x, f = np.r_[0, s ** 2], np.r_[0, np.maximum.accumulate(s * q)]
    h = [0]
    for k in range(1, len(x)):
        while len(h) > 1 and (f[h[-1]] - f[h[-2]]) * (x[k] - x[h[-1]]) <= (f[k] - f[h[-1]]) * (x[h[-1]] - x[h[-2]]):
            h.pop()
        h.append(k)
    slope, p = np.append(np.diff(f[h]) / np.diff(x[h]), 0), np.zeros(len(s))
    p[np.array(h[1:]) - 1] = np.sqrt(x[h[1:]]) * (slope[:-1] - slope[1:])
    return p


class Belief:
    def __init__(self, masks, scores, doubt=.1):
        """doubt: the weight that a mask keeps when a reply contradicts it, since real regions are only roughly among the masks"""
        if len(masks) != len(scores) or not len(masks):
            raise ValueError('one score per mask is needed')
        masks, scores = [np.asarray(m, bool) for m in masks], np.clip(np.asarray(scores, float), 0, 1)
        area = np.array([int(m.sum()) for m in masks])
        order = [i for i in np.lexsort((-scores, area)) if area[i] > 0]
        order = [i for n, i in enumerate(order) if n == 0 or area[i] > area[order[n - 1]]]               # of masks of the same size the one with the better score
        if not order:
            raise ValueError('all masks are empty')
        self.index, self.masks, self.size, self.doubt = order, [masks[i] for i in order], area[order].astype(float), doubt
        self.iou = np.minimum.outer(self.size, self.size) / np.maximum.outer(self.size, self.size)       # IoU of nested regions
        self.p = belief(scores[order], self.size)
        self.total = float(self.p.sum())
        self.asked = []

    def expected(self):
        """expected IoU of every mask, in the order of their size, given the replies so far"""
        return self.iou @ self.p * self.total / max(self.p.sum(), 1e-12)

    def best(self):
        return self.index[int((self.iou @ self.p).argmax())]

    def alternatives(self, m=3):
        have, left, out = np.zeros(len(self.p)), list(range(len(self.p))), []
        while left and len(out) < m:
            k = max(left, key=lambda j: np.maximum(self.iou[j], have) @ self.p)
            have = np.maximum(have, self.iou[k])
            left.remove(k)
            out.append(self.index[k])
        return out

    def question(self, least=1e-3):
        """Asks about the innermost pixel of a ring between two neighbouring masks: a yes speaks for the larger ones, a no for the smaller ones. The ring is the
        one whose reply leaves the highest expected IoU; among equally good rings the middle one on a log scale."""
        rings, e, total, now = [], self.doubt, max(self.p.sum(), 1e-12), (self.iou @ self.p).max()
        for i in range(len(self.p) - 1):
            ring = self.masks[i + 1] & ~self.masks[i]
            if not ring.any() or any(ring[y, x] for (x, y), _ in self.asked):
                continue
            large = np.arange(len(self.p)) > i
            yes, no = self.iou @ (self.p * large), self.iou @ (self.p * ~large)
            rings.append((((1 - e) * yes + e * no).max() + ((1 - e) * no + e * yes).max() - now, i, (1 - 2 * e) * self.p[large].sum() / total + e, ring))
        if not rings or max(r[0] for r in rings) / total < least:
            return None
        top = max(r[0] for r in rings)
        good = [r for r in rings if r[0] >= top - least * total]
        mid = np.sqrt(self.size[good[0][1]] * self.size[good[-1][1]])
        gain, _, yes, ring = next(r for r in good if self.size[r[1]] >= mid - 1e-9)
        depth = cv2.distanceTransform(np.pad(ring, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
        y, x = np.unravel_index(int(depth.argmax()), depth.shape)
        return Question((int(x), int(y)), float(yes), float(gain / total))

    def reply(self, xy, yes):
        holds = np.array([bool(m[int(xy[1]), int(xy[0])]) for m in self.masks])
        self.p = self.p * np.where(holds == bool(yes), 1 - self.doubt, self.doubt)
        self.asked.append(((int(xy[0]), int(xy[1])), bool(yes)))
        return self
