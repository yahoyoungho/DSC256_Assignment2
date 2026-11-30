"""Steam V2 cleanup adapted from Young's Steam_V2_Genre_Recommendation.ipynb.

Full-archive scan, stable user sampling, earliest user/game event, explicit
nine-genre join, singleton exclusion and auditable cohort counts. Also builds
per-review side features (catalog metadata, review context, scrape snapshots)
so models can use predictors beyond the genre history itself.
"""
import ast
from array import array
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

GENRES = ['Action', 'Adventure', 'Casual', 'Massively Multiplayer', 'Racing',
          'RPG', 'Simulation', 'Sports', 'Strategy']
SPECS = ['Single-player', 'Multi-player', 'Co-op', 'Online Co-op', 'Local Co-op',
         'Cross-Platform Multiplayer', 'Full controller support', 'VR Support']
TAG_EXCLUSIONS = set(GENRES) | {'Indie', 'Free to Play', 'Early Access'}
TOP_TAGS = 24
DEVELOPER_BUCKETS = 16
SENTIMENT = {'Overwhelmingly Positive': 1., 'Very Positive': .85, 'Positive': .75,
             'Mostly Positive': .65, 'Mixed': .5, 'Mostly Negative': .35,
             'Negative': .25, 'Very Negative': .15, 'Overwhelmingly Negative': 0.}
REVIEW_NAMES = ('review_early_access', 'review_compensated', 'review_log_text_length',
                'review_log_found_funny', 'review_log_game_age_years')
# Hours and library size are recorded when the page was scraped, after the
# review, so they can contain post-cutoff information. Store sentiment and
# metascore aggregate later reviews for the same reason.
SNAPSHOT_NAMES = ('snapshot_log_hours', 'snapshot_hours_observed',
                  'snapshot_log_products', 'snapshot_products_observed',
                  'snapshot_store_sentiment', 'snapshot_sentiment_observed',
                  'snapshot_metascore', 'snapshot_metascore_observed')
RAW_REVIEW = ('hours', 'products', 'early_access', 'compensated', 'text_length', 'found_funny')


def records(path):
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    row = ast.literal_eval(line)
                if not isinstance(row, dict):
                    raise ValueError('Expected dictionary')
            except (ValueError, SyntaxError) as exc:
                raise ValueError(f'{path.name}, line {line_no}: invalid record') from exc
            yield row


def user_key(value, seed=256):
    key = '' if value is None else str(value).strip()
    return hashlib.blake2b(f'{seed}|{key}'.encode(), digest_size=16).hexdigest() if key else ''


def nonnegative(value):
    try:
        x = float(value)
    except (TypeError, ValueError):
        return np.nan
    return x if np.isfinite(x) and x >= 0 else np.nan


def log_scaled(values):
    values = np.asarray(values, dtype=np.float64)
    observed = np.isfinite(values)
    return np.where(observed, np.log1p(np.where(observed, values, 0)) / 10, 0.), observed.astype(float)


def catalog(path):
    """Nine-genre labels plus a static per-game feature vector."""
    items = list(records(path))
    tag_counts = Counter(t for row in items for t in (row.get('tags') or []) if t not in TAG_EXCLUSIONS)
    tags = [t for t, _ in tag_counts.most_common(TOP_TAGS)]
    names = (['catalog_' + s for s in SPECS] + ['catalog_indie', 'catalog_free_to_play',
             'catalog_log_price', 'catalog_price_observed', 'catalog_early_access']
             + ['catalog_tag_' + t for t in tags]
             + [f'catalog_developer_bucket_{i}' for i in range(DEVELOPER_BUCKETS)])
    labels, features, store, release, known, omissions = {}, {}, {}, {}, set(), Counter()
    for row in items:
        game = str(row.get('id') or '').strip()
        if not game:
            continue
        known.add(game)
        raw = row.get('genres') or []
        if not isinstance(raw, list):
            continue
        omissions.update(str(g) for g in raw if g not in GENRES)
        keep = set(raw).intersection(GENRES)
        if not keep:
            continue
        labels.setdefault(game, set()).update(keep)
        specs, row_tags = row.get('specs') or [], set(row.get('tags') or [])
        price = row.get('price')
        free = 'Free to Play' in raw or (isinstance(price, str) and 'free' in price.lower())
        price = 0. if free else nonnegative(price)
        developer = [0.] * DEVELOPER_BUCKETS
        name = str(row.get('developer') or '').strip()
        if name:
            developer[int.from_bytes(hashlib.blake2b(name.encode(), digest_size=4).digest(), 'big') % DEVELOPER_BUCKETS] = 1.
        x = ([float(s in specs) for s in SPECS] + [float('Indie' in raw), float(free),
             float(np.log1p(price) / 10) if np.isfinite(price) else 0., float(np.isfinite(price)),
             float(bool(row.get('early_access')))] + [float(t in row_tags) for t in tags] + developer)
        features[game] = np.asarray(x, dtype=np.float32)
        sentiment = SENTIMENT.get(row.get('sentiment'))
        metascore = nonnegative(row.get('metascore'))
        store[game] = (sentiment or 0., float(sentiment is not None),
                       metascore / 100 if np.isfinite(metascore) else 0., float(np.isfinite(metascore)))
        date = pd.to_datetime(row.get('release_date'), format='%Y-%m-%d', errors='coerce')
        if pd.notna(date):
            release[game] = date.year + date.dayofyear / 366
    gg = pd.DataFrame([(g, label) for g, labels_ in labels.items() for label in sorted(labels_)], columns=['appid', 'genre'])
    return gg, features, store, release, known, omissions, tuple(names)


def event_features(r, features, store, names):
    """Per-review feature matrix aligned with rows of the prepared events."""
    catalog_x = np.stack([features[g] for g in r.appid])
    hours, hours_seen = log_scaled(r.hours)
    products, products_seen = log_scaled(r.products)
    store_x = np.asarray([store[g] for g in r.appid], dtype=np.float32)
    x = np.column_stack([catalog_x, r[list(REVIEW_NAMES)].to_numpy(dtype=np.float32),
                         hours, hours_seen, products, products_seen, store_x]).astype(np.float32)
    return x, tuple(names) + REVIEW_NAMES + SNAPSHOT_NAMES


def history_distribution(frame, stage):
    counts = frame.groupby('author_steamid').size()
    return pd.DataFrame({'stage': stage, 'review_count': counts.value_counts().sort_index().index,
                         'users': counts.value_counts().sort_index().values})


def prepare(data_dir, output, user_fraction=1., seed=256, user_field='username'):
    data_dir, output = Path(data_dir), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if not 0 < user_fraction <= 1 or user_field not in ('username', 'user_id'):
        raise ValueError('Choose a fraction in (0, 1] and username or user_id')
    paths = [data_dir / name for name in ('steam_games.json.gz', 'steam_reviews.json.gz')]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f'{path} is not complete. Finish the download first; partial archives are never used.')
    fingerprint = hashlib.sha256(json.dumps({
        'files': [(str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns) for p in paths],
        'fraction': user_fraction, 'seed': seed, 'user_field': user_field,
        'loader': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    }, sort_keys=True).encode()).hexdigest()
    cache = output / 'prepared_events.pkl'
    audit_path = output / 'preprocessing_audit.json'
    gg, features, store, release, known, omissions, names = catalog(paths[0])
    gg.to_csv(output / 'game_genres.csv.gz', index=False)
    pd.Series(omissions, name='catalog_games').rename_axis('excluded_label').to_csv(output / 'excluded_labels.csv')
    side = dict(features=features, store=store, names=names)
    if cache.exists() and audit_path.exists():
        audit = json.loads(audit_path.read_text())
        if audit.get('fingerprint') == fingerprint:
            # Only read this pipeline's own locally generated cache.
            return pd.read_pickle(cache), gg, side, audit
    counts = Counter()
    keys, games, dates = [], [], []
    numbers = {name: array('f') for name in RAW_REVIEW}
    threshold = int(user_fraction * 2**64)
    for row in records(paths[1]):
        counts['archive_rows'] += 1
        if counts['archive_rows'] % 1_000_000 == 0:
            print(f"Scanned {counts['archive_rows']:,} review records", flush=True)
        key = user_key(row.get(user_field), seed)
        if not key:
            counts['missing_user_key'] += 1
            continue
        if int(key[:16], 16) >= threshold:
            counts['outside_user_sample'] += 1
            continue
        game, date = str(row.get('product_id') or '').strip(), str(row.get('date') or '').strip()
        if not game or not date:
            counts['missing_game_or_date'] += 1
            continue
        keys.append(key); games.append(game); dates.append(date)
        numbers['hours'].append(nonnegative(row.get('hours')))
        numbers['products'].append(nonnegative(row.get('products')))
        numbers['early_access'].append(float(bool(row.get('early_access'))))
        numbers['compensated'].append(float(bool(row.get('compensation'))))
        numbers['text_length'].append(len(row.get('text') or ''))
        numbers['found_funny'].append(nonnegative(row.get('found_funny')))
    r = pd.DataFrame({'author_steamid': keys, 'appid': games, 'date': dates,
                      **{k: np.frombuffer(v, dtype=np.float32) for k, v in numbers.items()}})
    del keys, games, dates, numbers
    counts['sampled_rows_with_keys'] = len(r)
    distributions = [history_distribution(r, 'raw_sample')]
    parsed = pd.to_datetime(r.date, format='%Y-%m-%d', errors='coerce', utc=True)
    counts['invalid_dates_removed'] = int(parsed.isna().sum())
    r = r[parsed.notna()].copy()
    r['event_time'] = parsed[parsed.notna()].astype('int64') // 10**9
    before = len(r)
    r = r.sort_values('event_time', kind='stable').drop_duplicates(['author_steamid', 'appid'], keep='first')
    counts['duplicate_user_game_pairs_removed'] = before - len(r)
    distributions.append(history_distribution(r, 'deduplicated_before_genre_join'))
    counts['missing_catalog_reviews_removed'] = int((~r.appid.isin(known)).sum())
    counts['no_gameplay_genre_reviews_removed'] = int((r.appid.isin(known) & ~r.appid.isin(features)).sum())
    r = r[r.appid.isin(features)].copy()
    distributions.append(history_distribution(r, 'after_genre_join'))
    sizes = r.groupby('author_steamid').size()
    counts['users_before_singleton_filter'] = len(sizes)
    counts['single_review_users_removed'] = int(sizes.eq(1).sum())
    r = r[r.author_steamid.isin(sizes[sizes >= 2].index)].reset_index(drop=True)
    if r.empty:
        raise ValueError('No users with at least two distinct eligible games; increase user fraction.')
    distributions.append(history_distribution(r, 'after_singleton_filter'))
    review_year = pd.to_datetime(r.event_time, unit='s').dt.year.to_numpy()
    released = r.appid.map(release).to_numpy(dtype=float)
    r['review_early_access'] = r.pop('early_access')
    r['review_compensated'] = r.pop('compensated')
    r['review_log_text_length'] = np.log1p(r.pop('text_length')) / 10
    r['review_log_found_funny'] = np.log1p(r.pop('found_funny').fillna(0)) / 10
    r['review_log_game_age_years'] = np.log1p(np.clip(np.nan_to_num(review_year - released, nan=0.), 0, None)) / 10
    counts['retained_events'] = len(r)
    counts['retained_users'] = int(r.author_steamid.nunique())
    counts['retained_games'] = int(r.appid.nunique())
    pd.concat(distributions).to_csv(output / 'user_history_distribution.csv', index=False)
    pd.Series(pd.to_datetime(r.event_time, unit='s').dt.year).value_counts().sort_index().rename_axis('year').rename('reviews').to_csv(output / 'reviews_by_year.csv')
    frequency = r.groupby('appid').size().rename('events')
    gg.join(frequency, on='appid').fillna({'events': 0}).groupby('genre').events.sum().reindex(GENRES).to_csv(output / 'genre_distribution.csv')
    flags = pd.crosstab(gg.appid, gg.genre).reindex(columns=GENRES, fill_value=0)
    flags.T.dot(flags).to_csv(output / 'genre_cooccurrence.csv')
    audit = dict(counts, fingerprint=fingerprint, user_fraction=user_fraction, seed=seed, user_field=user_field,
        identity_note='author_steamid is a legacy column name containing a hashed username/user_id, not a verified Steam ID.',
        cohort_note='Full-observation singleton removal conditions on eventual activity. Evaluation additionally requires past-only history at each cutoff.',
        feedback_note='Reviews record a choice to review, not necessarily liking or purchase. No positive-only flag is assumed.')
    temp = cache.with_suffix('.tmp'); r.to_pickle(temp); temp.replace(cache)
    audit_path.write_text(json.dumps(audit, indent=2) + '\n')
    return r, gg, side, audit
