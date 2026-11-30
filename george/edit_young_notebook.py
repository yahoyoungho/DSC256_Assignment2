"""One-off editor: adds side features, hours profile, FPMC, XGBoost and MLP to Young's V2 notebook."""
import json
from pathlib import Path

PATH = Path(__file__).resolve().parent.parent / 'Steam_V2_Genre_Recommendation.ipynb'
nb = json.loads(PATH.read_text())
cells = nb['cells']


def src(i):
    return ''.join(cells[i]['source'])


def put(i, text):
    cells[i]['source'] = text.splitlines(keepends=True)


def swap(i, old, new, count=1):
    text = src(i)
    assert text.count(old) == count, (i, old[:60], text.count(old))
    put(i, text.replace(old, new))


def md(text):
    return {'cell_type': 'markdown', 'metadata': {}, 'source': text.strip('\n').splitlines(keepends=True)}


def code(text):
    return {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [],
            'source': text.strip('\n').splitlines(keepends=True)}


def find(prefix):
    hits = [i for i, c in enumerate(cells) if src(i).startswith(prefix)]
    assert len(hits) == 1, (prefix, hits)
    return hits[0]


# ---- 2.2: keep playtime and free-copy flags from each review -------------------------------
i = find('def clean_key(value):')
swap(i, 'run_key = f"v1-', 'run_key = f"v2-')
swap(i, '''        rows.append((digest.hex(), game, date))''',
        '''        hours = r.get("hours")
        rows.append((digest.hex(), game, date, "" if hours is None else hours,
                     int(bool(r.get("compensation")))))''')
swap(i, 'frame = pd.DataFrame(rows, columns=["user", "game", "date"])',
        'frame = pd.DataFrame(rows, columns=["user", "game", "date", "hours", "compensated"])')
swap(i, 'raw["date"] = pd.to_datetime(raw["date"], format="%Y-%m-%d", errors="coerce")',
        'raw["date"] = pd.to_datetime(raw["date"], format="%Y-%m-%d", errors="coerce")\n'
        'raw["hours"] = pd.to_numeric(raw["hours"], errors="coerce")\n'
        'raw["compensated"] = pd.to_numeric(raw["compensated"], errors="coerce").fillna(0).astype(np.int8)')

for prefix in ('GENRES = ["Action"', 'from collections import Counter\n\nimport matplotlib'):
    swap(find(prefix), 'data = events.loc[joined, ["user", "game", "date"]].copy()',
         'data = events.loc[joined, ["user", "game", "date", "hours", "compensated"]].copy()')

# ---- 3: model table --------------------------------------------------------------------------
i = find('## 3. Modeling')
put(i, src(i).rstrip('\n') + '''
| Hours-weighted profile | Like user frequency, but each historical game's genres are weighted by log(1 + hours played). |
| BPR (MF) | Matrix factorization of user × genre trained with Bayesian Personalized Ranking (class, ch. 5). |
| FPMC | Factorized Personalized Markov Chain: a BPR-trained user × genre factor plus a factorized genre-to-genre transition from the latest review day (class, ch. 7). |
| Logistic regression | One classifier per genre on history features (class, ch. 3). |
| XGBoost, MLP | Non-linear classifiers (beyond the course) on history features plus side information about the reviewed games. |

The transition blend at weight 1 is an unfactorized first-order Markov chain over genres, so together with FPMC it covers the sequential models from class.
''')

i = find('from dataclasses import dataclass, field')
swap(i, '''    lr_models: dict = field(default_factory=dict)
    bpr: object = None''', '''    lr_models: dict = field(default_factory=dict)
    bpr: object = None
    fpmc: object = None
    rich_models: dict = field(default_factory=dict)
    side: dict = field(default_factory=dict)''')
swap(i, '''    return Fit(pd.Index(users), profiles, daily[last], np.bincount(user_ids), prior, transitions)''',
        '''    fit = Fit(pd.Index(users), profiles, daily[last], np.bincount(user_ids), prior, transitions)
    return attach_side(fit, ordered)        # defined in the side-information cell below''')
swap(i, '''    elif model == "BPR":
        scores[warm] = fit.bpr(known)          # trained with train_bpr, below''',
        '''    elif model == "Hours-weighted profile":
        scores[warm] = fit.side["hours_profile"][known].toarray()
    elif model == "BPR":
        scores[warm] = fit.bpr(known)          # trained with train_bpr, below
    elif model == "FPMC":
        scores[warm] = fit.fpmc(known)         # trained with train_fpmc, below
    elif model in RICH_MODELS:
        scores[warm] = rich_predict(fit.rich_models[model], rich_features(fit, known))''')

side_md = md('''
### Side information beyond the review history

A review also records **hours played** and whether the copy was **received for free**. The catalog adds **store tags**, **specs** (single-player, co-op, VR...), **price / free-to-play**, **early access** and **Indie**. For each user and cutoff we average these over the games they reviewed before the cutoff, and we build an **hours-weighted genre profile** in which a game with more playtime counts more.

*Caveat:* hours are recorded when the review page was scraped, which can be after the cutoff. Treat gains from the hours features as an upper bound on what pre-cutoff playtime would give.
''')
side_code = code('''
TAG_EXCLUSIONS = genre_set | {"Indie", "Free to Play", "Early Access"}
SPECS = ["Single-player", "Multi-player", "Co-op", "Online Co-op", "Local Co-op",
         "Cross-Platform Multiplayer", "Full controller support", "VR Support"]
items = {clean_key(item.get("id")): item for item in records(games_file)}
tag_counts = Counter(t for g in all_games for t in (items[g].get("tags") or []) if t not in TAG_EXCLUSIONS)
TAGS = [t for t, _ in tag_counts.most_common(24)]

def game_vector(item):
    raw, specs, tags, price = item.get("genres") or [], item.get("specs") or [], set(item.get("tags") or []), item.get("price")
    free = "Free to Play" in raw or (isinstance(price, str) and "free" in price.lower())
    price = 0.0 if free else (float(price) if isinstance(price, (int, float)) else np.nan)
    return ([float(s in specs) for s in SPECS] + [float(t in tags) for t in TAGS]
            + [float("Indie" in raw), float(free), np.log1p(price) if np.isfinite(price) else 0.0,
               float(np.isfinite(price)), float(bool(item.get("early_access")))])

META_NAMES = (SPECS + [f"tag: {t}" for t in TAGS]
              + ["Indie", "free to play", "log price", "price known", "early access"])
game_meta = sparse.csr_matrix(np.array([game_vector(items[g]) for g in all_games], dtype=np.float32))
del items

def attach_side(fit, ordered):
    """Per-user side features using only the rows in this history snapshot."""
    uid = fit.users.get_indexer(ordered.user)
    gid = game_index.get_indexer(ordered.game)
    n = len(fit.users)
    counts = np.maximum(fit.counts, 1)
    log_hours = np.log1p(ordered["hours"].fillna(0).to_numpy(dtype=float)) if "hours" in ordered else np.zeros(len(ordered))
    weighted = game_weights[gid].multiply((log_hours + 0.01)[:, None]).tocsr()
    end = ordered.date.max() + pd.Timedelta(days=1)
    last = ordered.groupby(uid).date.max().reindex(range(n))
    fit.side = {
        "meta": group_sum(uid, game_meta[gid], n).toarray() / counts[:, None],
        "hours_profile": unit_rows(group_sum(uid, weighted, n)),
        "log_hours": np.bincount(uid, weights=log_hours, minlength=n) / counts,
        "compensated": np.bincount(uid, weights=ordered["compensated"].to_numpy(dtype=float)
                                   if "compensated" in ordered else np.zeros(len(ordered)), minlength=n) / counts,
        "log_days_since_last": np.log1p((end - last).dt.days.to_numpy(dtype=float)),
    }
    return fit

print(f"{game_meta.shape[1]} catalog features per game, e.g. {META_NAMES[:3]} ... {META_NAMES[-3:]}")
''')

i = find('from dataclasses import dataclass, field')
cells[i + 1:i + 1] = [side_md, side_code]

# ---- FPMC model definition (after the BPR training function) -------------------------------
i = find('def train_bpr(fit, history, K, lamb')
fpmc_md = md('''
### Factorized Personalized Markov Chain (FPMC)

BPR ignores order. FPMC (Rendle et al., 2010; class, ch. 7) adds a factorized first-order transition from the genres of the user's **previous review day** to the next one:

`x_u,l→i = b_i + γ_u · γ_i + (1/|L|) Σ_{l∈L} γ_i^{IL} · γ_l^{LI}`

- **Training pairs:** consecutive review days of the same user. The positive genre `i` comes from the later day, the negative `j` is a genre absent from that day, and `L` is the earlier day's genre mix. The loss is the same BPR objective as above.
- **Advantages:** personal taste *and* short-term dynamics in one model; it reduces to BPR-MF without the transition term and to a factorized Markov chain (FMC) without the user term.
- **Disadvantages:** needs at least two review days per user to learn anything sequential; dates are only day-level, so same-day order is unknown.
''')
fpmc_code = code('''
class FPMCbatch(tf.Module):
    def __init__(self, n_users, K, lamb):
        G = len(GENRES)
        self.b = tf.Variable(tf.zeros(G))
        self.gammaU = tf.Variable(tf.random.normal([n_users, K], stddev=0.1))
        self.gammaI = tf.Variable(tf.random.normal([G, K], stddev=0.1))
        self.gammaIL = tf.Variable(tf.random.normal([G, K], stddev=0.1))   # next genre
        self.gammaLI = tf.Variable(tf.random.normal([G, K], stddev=0.1))   # previous genres
        self.lamb = lamb

    def score(self, u, prev, i):
        mf = tf.reduce_sum(tf.gather(self.gammaU, u) * tf.gather(self.gammaI, i), 1)
        seq = tf.reduce_sum((prev @ self.gammaLI) * tf.gather(self.gammaIL, i), 1)
        return tf.gather(self.b, i) + mf + seq

    def loss(self, u, prev, i, j):
        reg = sum(tf.nn.l2_loss(v) for v in (self.gammaU, self.gammaI, self.gammaIL, self.gammaLI))
        return -tf.reduce_mean(tf.math.log_sigmoid(self.score(u, prev, i) - self.score(u, prev, j))) + self.lamb * reg

def train_fpmc(fit, history, K, lamb, iterations=150, samples=50000):
    """Return a function that scores all nine genres for the given user indices."""
    tf.keras.utils.set_random_seed(SEED)
    rng = np.random.default_rng(SEED)
    ordered = history.sort_values(["user", "date", "game"])
    uid = fit.users.get_indexer(ordered.user)
    dates = ordered.date.to_numpy()
    day_start = np.r_[True, (uid[1:] != uid[:-1]) | (dates[1:] != dates[:-1])]
    day_ids = np.cumsum(day_start) - 1
    day_users = uid[day_start]
    daily = unit_rows(group_sum(day_ids, game_weights[game_index.get_indexer(ordered.game)], len(day_users)))
    nxt = np.flatnonzero(day_users[1:] == day_users[:-1]) + 1          # day with a previous day
    seen_next = daily[nxt].toarray() > 0
    keep = ~seen_next.all(axis=1)
    nxt, seen_next = nxt[keep], seen_next[keep]
    t, genre = np.nonzero(seen_next)                                   # one pair per (transition, genre)
    model = FPMCbatch(len(fit.users), K, lamb)
    optimizer = tf.keras.optimizers.Adam(0.05)
    for _ in range(iterations):
        s = rng.integers(len(t), size=samples)
        rows, i = t[s], genre[s]
        j = np.argmax(rng.random((samples, len(GENRES))) * ~seen_next[rows], axis=1)
        prev = tf.constant(daily[nxt[rows] - 1].toarray())
        with tf.GradientTape() as tape:
            loss = model.loss(day_users[nxt[rows]], prev, i, j)
        grads = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(grads, model.trainable_variables))
    P, Q, b = model.gammaU.numpy(), model.gammaI.numpy(), model.b.numpy()
    IL, LI = model.gammaIL.numpy(), model.gammaLI.numpy()
    return lambda users: b + P[users] @ Q.T + (fit.recent[users].toarray() @ LI) @ IL.T
''')

rich_md = md('''
### Beyond the course: XGBoost and an MLP on history + side information

Both models see the same snapshot features as logistic regression (genre profile, latest day, Markov transition, history length) plus the side information above: average catalog features of the games reviewed, the hours-weighted genre profile, mean log hours, the share of free copies, and days since the last review. Labels are the genres on the first review day after the internal cutoff, exactly like logistic regression.

- **XGBoost** (Chen & Guestrin, 2016): gradient-boosted trees, one binary tree per genre per round. Captures feature interactions (e.g. *free-to-play + multiplayer → Massively Multiplayer*) that a linear model cannot. Rounds are chosen by early stopping on 10% of the training users.
- **MLP:** one hidden layer of 32 ReLU units with nine sigmoid outputs, trained with binary cross-entropy. Also non-linear, but needs feature normalization and is less interpretable than trees.

The validation window is never used to fit or early-stop these models; it only selects among them.
''')
rich_code = code('''
import xgboost as xgb

RICH_MODELS = ("XGBoost", "MLP")
RICH_NAMES = ([f"profile: {g}" for g in GENRES] + [f"latest day: {g}" for g in GENRES]
              + [f"transition: {g}" for g in GENRES] + ["log history length"]
              + [f"mean {m}" for m in META_NAMES] + [f"hours profile: {g}" for g in GENRES]
              + ["mean log hours", "share received free", "log days since last review"])

def rich_features(fit, idx):
    s = fit.side
    return np.column_stack([lr_features(fit, idx), s["meta"][idx], s["hours_profile"][idx].toarray(),
                            s["log_hours"][idx], s["compensated"][idx], s["log_days_since_last"][idx]]).astype(np.float32)

def rich_examples(fit, targets):
    users, labels = targets
    idx = fit.users.get_indexer(users)
    warm = idx >= 0
    return rich_features(fit, idx[warm]), labels[warm].astype(np.float32)

def fit_xgb(X, Y, rounds=None):
    params = dict(learning_rate=0.1, max_depth=6, subsample=0.8, colsample_bytree=0.8, min_child_weight=20,
                  tree_method="hist", multi_strategy="one_output_per_tree", random_state=SEED, n_jobs=-1)
    if rounds is not None:
        return xgb.XGBClassifier(n_estimators=rounds, **params).fit(X, Y)
    stop = np.random.default_rng(SEED).random(len(X)) < 0.1
    model = xgb.XGBClassifier(n_estimators=600, early_stopping_rounds=25, eval_metric="logloss", **params)
    return model.fit(X[~stop], Y[~stop], eval_set=[(X[stop], Y[stop])], verbose=False)

def fit_mlp(X, Y, epochs=None):
    tf.keras.utils.set_random_seed(SEED)
    norm = tf.keras.layers.Normalization()
    norm.adapt(X)
    model = tf.keras.Sequential([tf.keras.Input((X.shape[1],)), norm,
                                 tf.keras.layers.Dense(32, activation="relu"),
                                 tf.keras.layers.Dense(len(GENRES), activation="sigmoid")])
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="binary_crossentropy")
    if epochs is not None:
        model.fit(X, Y, epochs=epochs, batch_size=4096, verbose=0)
        return model
    stop = tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)
    history = model.fit(X, Y, epochs=40, batch_size=4096, validation_split=0.1, callbacks=[stop], verbose=0)
    model.best_epochs = int(np.argmin(history.history["val_loss"])) + 1
    return model

def rich_predict(model, X):
    if isinstance(model, xgb.XGBClassifier):
        return model.predict_proba(X)
    return model.predict(X, batch_size=65536, verbose=0)
''')
cells[i + 1:i + 1] = [fpmc_md, fpmc_code, rich_md, rich_code]

# ---- 4.1: combined metric --------------------------------------------------------------------
i = find('def evaluate(fit, targets, model, alpha=0.0):')
swap(i, '''    summary["Macro-recall@1"] = recall_table(subset, truth[mask])["recall@1"].mean()
    return {"users": len(subset), **summary}''',
        '''    summary["Macro-recall@1"] = recall_table(subset, truth[mask])["recall@1"].mean()
    # Harmonic mean: high only when the model is both accurate and covers many genres.
    summary["Combined"] = 2 / (1 / summary["Hit@1"] + 1 / summary["Macro-recall@1"])
    return {"users": len(subset), **summary}''')
i = find('## 4. Evaluation')
put(i, src(i).rstrip('\n') + '''

**Combined score.** Action appears on most targets, so "always Action" already reaches a high Hit@1 while recommending a single genre (macro-recall@1 = 1/9). We therefore select models on the **harmonic mean of Hit@1 and macro-recall@1**: it is high only when a model is accurate *and* personalized across genres. Hit@1, Hit@3 and MRR are still reported for every model.
''')
i = find('### 4.2 Choose the model on validation')
put(i, '''### 4.2 Choose the model on validation

Use the returning-user **combined score** as the primary selection metric and Hit@1 to break ties. An exact tie favors the earlier, simpler candidate. The transition blend's weight controls how much the latest day and population transitions influence the recommendation. The test window stays untouched during this comparison.
''')

# ---- Validation cells ------------------------------------------------------------------------
i = find('# Transition blend: try four weights')
cells[i + 1:i + 1] = [code('# Hours-weighted profile (uses only playtime and genres, no training)\nvalidate("Hours-weighted profile")')]

i = find('lr_cut = train["date"].quantile(0.75')
swap(i, 'lr_train = lr_examples(early_fit, make_targets(later))',
        'lr_train = lr_examples(early_fit, make_targets(later))\n'
        'rich_train = rich_examples(early_fit, make_targets(later))    # same users, richer features')

i = find('# BPR: choose K and lambda on returning validation users')
swap(i, 'bpr_tuning.sort_values(["Hit@1", "MRR"]', 'bpr_tuning.sort_values(["Combined", "Hit@1"]')
swap(i, '(Hit@1, then MRR)', '(combined score, then Hit@1)')
cells[i + 1:i + 1] = [
    code('''
# FPMC: choose K and lambda on returning validation users (combined score, then Hit@1)
rows = []
for K in (2, 5):
    for lamb in (1e-6, 1e-5, 1e-4):
        val_fit.fpmc = train_fpmc(val_fit, train, K, lamb)
        out = evaluate(val_fit, val_targets, "FPMC")
        rows.append({"K": K, "lambda": lamb, **summarize(out, val_targets[1], out.history.to_numpy() > 0)})
fpmc_tuning = pd.DataFrame(rows)
best = fpmc_tuning.sort_values(["Combined", "Hit@1"], ascending=False, kind="stable").index[0]
fpmc_K, fpmc_lamb = int(fpmc_tuning.K[best]), float(fpmc_tuning["lambda"][best])
display(fpmc_tuning.set_index(["K", "lambda"]).round(4))

val_fit.fpmc = train_fpmc(val_fit, train, fpmc_K, fpmc_lamb)
print(f"Chosen FPMC settings: K={fpmc_K}, lambda={fpmc_lamb:g}")
validate("FPMC")
'''),
    code('''
# XGBoost on history + side information, early-stopped on 10% of the training users
X_rich, Y_rich = rich_train
val_fit.rich_models["XGBoost"] = fit_xgb(X_rich, Y_rich)
xgb_rounds = val_fit.rich_models["XGBoost"].best_iteration + 1
print(f"{len(X_rich):,} training users, {X_rich.shape[1]} features, {xgb_rounds} boosting rounds")
validate("XGBoost")
'''),
    code('''
# Which inputs does XGBoost rely on? Total split gain, top 15
gain = val_fit.rich_models["XGBoost"].get_booster().get_score(importance_type="total_gain")
importance = pd.Series({RICH_NAMES[int(k[1:])]: v for k, v in gain.items()}).sort_values(ascending=False)
ax = (importance.head(15) / importance.sum()).iloc[::-1].plot.barh(color="#547ca6", figsize=(7, 4.5))
ax.set(xlabel="Share of total split gain", title="XGBoost: most useful features")
plt.tight_layout()
plt.show()
'''),
    code('''
# MLP (32 hidden ReLU units), early-stopped on 10% of the training users
val_fit.rich_models["MLP"] = fit_mlp(X_rich, Y_rich)
mlp_epochs = val_fit.rich_models["MLP"].best_epochs
print(f"Best epoch: {mlp_epochs}")
validate("MLP")
'''),
]

i = find('validation_scores = pd.DataFrame(list(val_results.values())).sort_values(')
swap(i, '["Hit@1", "MRR"], ascending=False', '["Combined", "Hit@1"], ascending=False')

# ---- Test cells ------------------------------------------------------------------------------
i = find('# BPR, retrained with the settings chosen on validation')
cells[i + 1:i + 1] = [
    code('# Hours-weighted profile\nevaluate_test("Hours-weighted profile")'),
    code('''
# FPMC, retrained with the settings chosen on validation
test_fit.fpmc = train_fpmc(test_fit, before_test, fpmc_K, fpmc_lamb)
evaluate_test("FPMC")
'''),
    code('''
# XGBoost and MLP: refit with the validation outcomes added, keeping the chosen rounds / epochs
rich_val = rich_examples(val_fit, val_targets)
X_tv, Y_tv = (np.concatenate(parts) for parts in zip(rich_train, rich_val))
test_fit.rich_models["XGBoost"] = fit_xgb(X_tv, Y_tv, rounds=xgb_rounds)
test_fit.rich_models["MLP"] = fit_mlp(X_tv, Y_tv, epochs=mlp_epochs)
pd.concat([evaluate_test("XGBoost"), evaluate_test("MLP")])
'''),
]

i = find('test_scores = pd.DataFrame([row for rows in test_rows.values() for row in rows])')
cells[i + 1:i + 1] = [
    md('''
#### Accuracy versus personalization

Each point is one model on returning test users. Up is more accurate; right covers more genres. "Always Action" sits at the far left (macro-recall = 1/9). The best models move right without dropping much.
'''),
    code('''
returning = test_scores[test_scores.cohort.eq("Returning")].set_index("model")
fig, ax = plt.subplots(figsize=(8, 5))
ax.scatter(returning["Macro-recall@1"], returning["Hit@1"], s=60, color="#176d76")
for name, row in returning.iterrows():
    ax.annotate(name, (row["Macro-recall@1"], row["Hit@1"]), textcoords="offset points", xytext=(5, 4), fontsize=9)
ax.axvline(1 / len(GENRES), color="#abb9c5", linestyle="--", linewidth=1)
ax.set(xlabel="Macro-recall@1 (genre coverage)", ylabel="Hit@1 (accuracy)",
       title="Returning test users: accuracy vs. personalization")
plt.tight_layout()
plt.show()
display(returning[["Hit@1", "Hit@3", "MRR", "Macro-recall@1", "Combined"]]
        .sort_values("Combined", ascending=False).round(4))
'''),
]

# ---- Final recommendations: refit any chosen model -------------------------------------------
i = find('returners = chosen.loc[chosen.history.gt(0)]')
swap(i, '''if chosen_model in LR_WEIGHTS:''', '''if chosen_model == "FPMC":
    final_fit.fpmc = train_fpmc(final_fit, data, fpmc_K, fpmc_lamb)
if chosen_model in RICH_MODELS:
    rich_test = rich_examples(test_fit, test_targets)
    X_all, Y_all = (np.concatenate(parts) for parts in zip(rich_train, rich_val, rich_test))
    final_fit.rich_models[chosen_model] = (fit_xgb(X_all, Y_all, rounds=xgb_rounds) if chosen_model == "XGBoost"
                                           else fit_mlp(X_all, Y_all, epochs=mlp_epochs))
if chosen_model in LR_WEIGHTS:''')

# ---- Discussion ------------------------------------------------------------------------------
i = find('## 6. Discussion and related work')
swap(i, '''This evaluation covers people who return''', '''**Course models versus extensions.** BPR and FPMC are the course's recommender models; FPMC adds the sequential (Markov) term to BPR's matrix factorization, and the transition blend is its unfactorized counterpart. Compare them first to user frequency (does a learned user factor help?) and then to each other (does order help?). XGBoost and the MLP test whether *side information* (tags, specs, price, playtime) adds signal that genre counts alone do not. On the combined score, compare everything against the hours-weighted profile: it needs no training, so a learned model has to beat it to justify its cost.

This evaluation covers people who return''')
swap(i, '''- Apurva Pathak, Kshitiz Gupta and Julian McAuley. *Generating and Personalizing Bundle Recommendations on Steam*. SIGIR, 2017.''',
        '''- Apurva Pathak, Kshitiz Gupta and Julian McAuley. *Generating and Personalizing Bundle Recommendations on Steam*. SIGIR, 2017.
- Steffen Rendle, Christoph Freudenthaler, Zeno Gantner and Lars Schmidt-Thieme. *BPR: Bayesian Personalized Ranking from Implicit Feedback*. UAI, 2009.
- Steffen Rendle, Christoph Freudenthaler and Lars Schmidt-Thieme. *Factorizing Personalized Markov Chains for Next-Basket Recommendation*. WWW, 2010.
- Tianqi Chen and Carlos Guestrin. *XGBoost: A Scalable Tree Boosting System*. KDD, 2016.''')

PATH.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + '\n')
print(f'Wrote {len(cells)} cells to {PATH.name}')
