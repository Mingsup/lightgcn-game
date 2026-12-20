"""Stage B prep: content vectors (char n-gram TF-IDF -> SVD) and daily
exposure matrix from KuaiRec 2.0. Writes local-data/kuairec/prep.npz."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "local-data" / "kuairec" / "extracted" / "KuaiRec 2.0" / "data"
DIM = 64

cap = pd.read_csv(D / "kuairec_caption_category.csv", dtype=str, engine="python",
                  on_bad_lines="warn").fillna("")
cap = cap[cap.video_id.str.fullmatch(r"\d+")]
cap["video_id"] = cap.video_id.astype(int)
cap = cap.drop_duplicates("video_id").set_index("video_id")

daily = pd.read_csv(D / "item_daily_features.csv",
                    usecols=["video_id", "date", "author_id", "show_cnt", "video_tag_name"])
n = int(daily.video_id.max()) + 1
dates = np.sort(daily.date.unique())
T = len(dates)
didx = {d: k for k, d in enumerate(dates)}
show = np.zeros((T, n))
show[daily.date.map(didx).values, daily.video_id.values] = daily.show_cnt.fillna(0).values
present = np.zeros((T, n), bool)
present[daily.date.map(didx).values, daily.video_id.values] = True
author = daily.groupby("video_id").author_id.first().reindex(range(n)).fillna(-1).astype(int).values

def text(i):
    if i not in cap.index:
        return ""
    r = cap.loc[i]
    parts = [r.caption, "" if r.manual_cover_text == "UNKNOWN" else r.manual_cover_text]
    for c in ("first_level_category_name", "second_level_category_name", "third_level_category_name"):
        if r[c] and r[c] != "UNKNOWN":
            parts.append(r[c] + " " + r[c])  # category names weighted x2
    return " ".join(parts)

docs = [text(i) for i in range(n)]
empty = np.array([len(s.strip()) == 0 for s in docs])
tf = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 3), min_df=3, sublinear_tf=True)
M = tf.fit_transform(docs)
Z = TruncatedSVD(DIM, random_state=0).fit_transform(M)
norm = np.linalg.norm(Z, axis=1, keepdims=True)
bad = (norm[:, 0] < 1e-9)
rng = np.random.default_rng(0)
Z[bad] = rng.standard_normal((bad.sum(), DIM))  # no text: random direction (flagged)
Z /= np.linalg.norm(Z, axis=1, keepdims=True)

np.savez_compressed(ROOT / "local-data" / "kuairec" / "prep.npz", X=Z, show=show, present=present,
                    dates=dates, author=author, no_text=bad | empty)
print("items", n, "days", T, "vocab", M.shape[1], "no-text items", int((bad | empty).sum()),
      "active/day median", int(np.median(present.sum(1))), "first day", dates[0], "last", dates[-1])
