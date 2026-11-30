"""Historical feature construction. Targets never enter their own profiles."""
from dataclasses import dataclass
import numpy as np
import pandas as pd

DAY = 86400


@dataclass
class Events:
    u: np.ndarray
    t: np.ndarray
    y: np.ndarray
    x: np.ndarray = None
    x_names: tuple = ()
    next_day: bool = False
    min_history: int = 1

    def take(self, mask):
        return Events(self.u[mask], self.t[mask], self.y[mask],
                      None if self.x is None else self.x[mask], self.x_names,
                      self.next_day, self.min_history)

    def __len__(self):
        return len(self.u)


def encode(frame, users, game_genres, genres):
    catalog = pd.crosstab(game_genres.appid, game_genres.genre).reindex(columns=genres, fill_value=0)
    y = catalog.reindex(frame.appid).to_numpy(dtype=np.float32)
    if np.isnan(y).any() or (y.sum(axis=1) == 0).any():
        raise ValueError('Every target must have at least one canonical genre')
    u = users.get_indexer(frame.author_steamid)
    if (u < 0).any():
        raise ValueError('Unknown encoded user')
    return Events(u.astype(np.int32), frame.event_time.to_numpy(dtype=np.int64), y)


def previous_sets(e):
    """Previous strictly earlier timestamp's union of labels, never tied rows.

    Treat same-time reviews as a basket. No artificial genre order or arbitrary
    ordering of simultaneous events is introduced.
    """
    cols = [f'g{i}' for i in range(e.y.shape[1])]
    f = pd.DataFrame(e.y, columns=cols)
    f['u'], f['t'] = e.u, e.t
    grouped = f.groupby(['u', 't'], sort=True)[cols].max()
    prior = grouped.groupby(level=0).shift().fillna(0)
    return prior.reindex(pd.MultiIndex.from_arrays([e.u, e.t])).to_numpy(dtype=np.float32)


class History:
    def __init__(self, events, n_users, cutoff):
        if len(events) == 0 or events.t.max() >= cutoff:
            raise ValueError('History must be nonempty and strictly before cutoff')
        self.events, self.n_users, self.cutoff = events, n_users, int(cutoff)
        self.k = events.y.shape[1]
        self.n = np.bincount(events.u, minlength=n_users).astype(np.int32)
        self.counts = self.aggregate(events.y)
        self.prior = events.y.mean(axis=0)
        self.last_time = np.zeros(n_users, dtype=np.int64)
        np.maximum.at(self.last_time, events.u, events.t)
        self.last = np.zeros((n_users, self.k), dtype=np.float32)
        recent = events.t == self.last_time[events.u]
        np.maximum.at(self.last, events.u[recent], events.y[recent])
        self._decayed = {}

    def aggregate(self, values):
        return np.stack([np.bincount(self.events.u, weights=values[:, j], minlength=self.n_users)
                         for j in range(values.shape[1])], axis=1).astype(np.float32)

    def profile(self, half_life=None, fractional=False):
        key = (half_life, fractional)
        if key not in self._decayed:
            e = self.events
            # A common exponential factor cancels in a user's normalized profile.
            # Center on that user's latest review, keeping at least one weight=1
            # even when the whole history is many years before the cutoff.
            w = np.ones(len(e)) if half_life is None else np.exp2(-(self.last_time[e.u] - e.t) / (half_life * DAY))
            values = e.y / e.y.sum(axis=1, keepdims=True) if fractional else e.y
            counts = self.aggregate(values * w[:, None])
            denom = np.bincount(e.u, weights=w, minlength=self.n_users)
            result = np.divide(counts, denom[:, None], out=np.broadcast_to(self.prior, counts.shape).copy(), where=denom[:, None] > 0)
            self._decayed[key] = result.astype(np.float32)
        return self._decayed[key]

    def popularity(self, days=None):
        y = self.events.y if days is None else self.events.y[self.events.t >= self.cutoff - days * DAY]
        return y.mean(axis=0) if len(y) else self.prior

    def features(self, users, mode='history'):
        age = np.minimum((self.cutoff - self.last_time[users]) / DAY, 3650)
        age[self.n[users] == 0] = 3650
        base = np.column_stack([self.profile()[users], self.profile(90)[users], self.last[users],
                                np.broadcast_to(self.popularity(90), (len(users), self.k)),
                                np.log1p(self.n[users]) / 10, np.log1p(age) / 10]).astype(np.float32)
        if mode == 'history':
            return base
        if not hasattr(self, '_behavior'):
            first = np.full(self.n_users, self.cutoff, dtype=np.int64)
            np.minimum.at(first, self.events.u, self.events.t)
            span = np.maximum((self.last_time - first) / DAY, 0)
            active = pd.DataFrame({'u': self.events.u, 't': self.events.t}).drop_duplicates()
            days = np.bincount(active.u, minlength=self.n_users)
            recent = np.bincount(self.events.u[self.events.t >= self.cutoff - 90 * DAY], minlength=self.n_users)
            p = self.counts / np.maximum(self.counts.sum(axis=1, keepdims=True), 1)
            entropy = -(p * np.log(np.maximum(p, 1e-12))).sum(axis=1)
            self._behavior = np.column_stack([np.log1p(span) / 10, np.log1p(days) / 10,
                np.log1p(span / np.maximum(days - 1, 1)) / 10,
                recent / np.maximum(self.n, 1), entropy / np.log(self.k),
                (self.counts > 0).mean(axis=1)]).astype(np.float32)
        parts = [base, self._behavior[users]]
        if mode in ('metadata', 'exploratory') and self.events.x is not None:
            if not hasattr(self, '_metadata'):
                self._metadata = self.aggregate(self.events.x) / np.maximum(self.n[:, None], 1)
            parts.append(self._metadata[users][:, self.metadata_columns(mode)])
            if mode == 'exploratory' and 'snapshot_log_hours' in self.events.x_names:
                parts.append(self.hours_profile()[users])
        return np.column_stack(parts).astype(np.float32)

    def metadata_columns(self, mode):
        return [i for i, name in enumerate(self.events.x_names)
                if mode == 'exploratory' or not name.startswith('snapshot_')]

    def feature_names(self, mode='history'):
        g = range(self.k)
        names = ([f'profile_g{j}' for j in g] + [f'profile_90d_g{j}' for j in g] + [f'last_day_g{j}' for j in g]
                 + [f'popularity_90d_g{j}' for j in g] + ['log_history_length', 'log_days_since_last'])
        if mode == 'history':
            return names
        names += ['log_active_span', 'log_active_days', 'log_mean_gap', 'recent_90d_share',
                  'genre_entropy', 'genre_breadth']
        if mode in ('metadata', 'exploratory') and self.events.x is not None:
            names += ['mean_' + self.events.x_names[i] for i in self.metadata_columns(mode)]
            if mode == 'exploratory' and 'snapshot_log_hours' in self.events.x_names:
                names += [f'hours_weighted_profile_g{j}' for j in g]
        return names

    def hours_profile(self):
        """Genre shares weighted by log playtime on each reviewed game."""
        if not hasattr(self, '_hours'):
            w = self.events.x[:, self.events.x_names.index('snapshot_log_hours')].astype(np.float64) + .01
            counts = self.aggregate(self.events.y * w[:, None])
            denom = np.bincount(self.events.u, weights=w, minlength=self.n_users)
            self._hours = np.divide(counts, denom[:, None], out=np.broadcast_to(self.prior, counts.shape).copy(),
                                    where=denom[:, None] > 0).astype(np.float32)
        return self._hours

    def transitions(self, alpha=1):
        prev = previous_sets(self.events)
        mask = prev.sum(axis=1) > 0
        prev = prev[mask] / prev[mask].sum(axis=1, keepdims=True)
        counts = prev.T @ self.events.y[mask]
        totals = prev.sum(axis=0)
        return (counts + alpha * self.prior) / (totals[:, None] + alpha)


def first_day_targets(e, min_counts=None, min_history=1):
    """One multi-label basket per user's first day in a future window."""
    if not len(e):
        return e.take(np.zeros(0, dtype=bool))
    f = pd.DataFrame(e.y, columns=range(e.y.shape[1]))
    f['u'], f['t'] = e.u, e.t
    f = f[f.t.eq(f.groupby('u').t.transform('min'))]
    f = f.groupby(['u', 't'], sort=True)[list(range(e.y.shape[1]))].max().reset_index()
    if min_counts is not None:
        f = f[min_counts[f.u.to_numpy()] >= min_history]
    return Events(f.u.to_numpy(), f.t.to_numpy(), f[list(range(e.y.shape[1]))].to_numpy(dtype=np.float32))


def snapshot_examples(e, n_users, mode='history'):
    """Three disjoint target windows wholly inside fitting data.

    Each window freezes features at its left boundary. This mirrors the main
    frozen-cutoff evaluation, instead of using the target's immediate predecessor.
    """
    times = np.sort(e.t)
    edges = [int(times[int(q * len(times))]) for q in [.4, .6, .8]] + [int(times[-1]) + 1]
    xs, ys, us = [], [], []
    for left, right in zip(edges[:-1], edges[1:]):
        target = (e.t >= left) & (e.t < right)
        if not target.any():
            continue
        if not (e.t < left).any():
            continue
        h = History(e.take(e.t < left), n_users, left)
        future = first_day_targets(e.take(target), h.n, e.min_history) if e.next_day else e.take(target)
        if not len(future):
            continue
        xs.append(h.features(future.u, mode)); ys.append(future.y); us.append(future.u)
    if not xs:
        raise ValueError('Not enough distinct timestamps for snapshot training')
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(us)
