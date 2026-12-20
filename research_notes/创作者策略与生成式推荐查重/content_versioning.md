# Item content versioning and temporal consistency of item features in user-history encoding

Scope: how industrial and academic recommenders handle item feature versions when encoding a user's past interactions. Do they use the item's representation as of interaction time (a snapshot) or its current one (recomputed)? Covers graph-based and sequence/generative models, the academic literature that names the issue, and creator post-publication edits.

**Key distinction used throughout.** "Snapshot vs current" means two different things in production, and they behave differently:
- **(a) Raw logged features** (counts, metadata, the list of item IDs in the history). Industry practice is to snapshot these at request time. This is well documented.
- **(b) Learned item representations** (ID-embedding rows, GNN/PinSage vectors, semantic IDs) that get looked up for items in the history. These are almost always the *current* version of the table or model when training or inference runs. They are not a per-interaction snapshot. This is mostly **inferred from architecture**, and no primary source states it outright.

---

## Q1. What do Google's Rules of ML (29–32) and feature-store point-in-time joins imply for item-side features?

### Takeaway
Google's rules and the feature stores (Feast, Databricks) both say training should see the feature values as of the event or serving time. Rule 31 uses item/document features as its example of a table that changes between training and serving. The standard fix is to log at serving time or do a point-in-time (AS-OF) join. That fixes raw item features to interaction time. It says nothing about learned item embeddings, which are model parameters rather than feature-table rows.

### Cited Findings
- Rule #29: "The best way to make sure that you train like you serve is to save the set of features used at serving time, and then pipe those features to a log to use them at training time." The rule reports that YouTube's home page moved to logging features at serving time, with significant quality gains and less code complexity. — [Google, Rules of ML](https://developers.google.com/machine-learning/guides/rules-of-ml)
- Rule #31: "Beware that if you join data from a table at training and serving time, the data in the table may change." The example is joining doc IDs with a table of features for those docs (comments, clicks). Between training and serving those features may change, so the prediction for the same document can differ. Fix: "log features at serving time". Hourly or daily table snapshots get close, but this "still doesn't completely resolve the issue." — [Google, Rules of ML](https://developers.google.com/machine-learning/guides/rules-of-ml)
- Rule #32: reuse code between the training and serving pipelines to remove a source of training-serving skew. — [Google, Rules of ML](https://developers.google.com/machine-learning/guides/rules-of-ml)
- Feast point-in-time joins: the entity dataframe's `event_timestamp` is an inclusive upper bound. Feast returns the latest feature values at or before each row's timestamp, scanning backward up to the feature view's TTL, and the TTL is relative to each row's timestamp. `filter_by_created_timestamp=True` also constrains the created timestamp. — [Feast docs: point-in-time joins](https://docs.feast.dev/getting-started/concepts/point-in-time-joins)
- Databricks Feature Store: an "AS OF join" on primary key + timestamp key uses "the most recent value of the feature at the time of the timestamp". — [Databricks: point-in-time feature joins](https://docs.databricks.com/aws/en/machine-learning/feature-store/time-series.html)
- Meta DLRM data pipeline (ISCA'22): "Since features continuously change, inference servers log features for each request to avoid data leakage." Streaming and batch engines (Spark) join the logged raw features with events into labeled samples, which land in time-partitioned Hive tables. — [Zhao et al., Understanding Data Storage and Ingestion for Large-Scale DLRM Training, arXiv 2108.09373](https://ar5iv.labs.arxiv.org/html/2108.09373)
- ByteDance Monolith: one Kafka queue logs user actions and another logs features. A Flink online joiner "concatenates features with labels from user actions", using a unique request key to pair them. — [Monolith, arXiv 2209.07663](https://ar5iv.labs.arxiv.org/html/2209.07663)

### Inferences
- These sources share one norm: item *features* are fixed to request/interaction time (log-and-wait or AS-OF join). The motivation is training-serving skew and leakage, not creator behavior.
- This norm covers the feature row of the *candidate* item at request time. For items *inside the user's history*, the logged feature is usually a list of item IDs (plus action type and timestamp). The model then maps those IDs through its *current* embedding table at training or serving time. So the content of past items is effectively represented by the current version, even though the raw ID list is snapshotted. This is inferred from architecture. None of these documents discusses it.
- None of these sources considers an item's content changing under the same ID (an edit). Feature stores would treat a creator-editable attribute (title, cover) as a time-varying feature value, so the as-of value is recoverable. But that is a capability, not a documented practice for history items.

### Gaps
- No primary source found that says whether production systems keep per-interaction snapshots of the *content features of history items* (e.g., the title as it was when the user clicked).

---

## Q2. Industrial systems (Pinterest, Meta, YouTube, Kuaishou, ByteDance, Alibaba, LinkedIn): snapshotted or current item embeddings in user history, and how often are they regenerated?

### Takeaway
No industrial paper found says explicitly whether history items are encoded with interaction-time or current embeddings. What the papers do describe implies "current". Pin embeddings are regenerated from scratch daily and user embeddings recomputed daily over the history (Pinterest). ID-embedding tables are updated in place and synced every few minutes (ByteDance). Semantic IDs are computed by a frozen tokenizer, one per item (YouTube). HSTU and OneRec tokenize history as item IDs or semantic IDs. Recent generative-rec papers treat refreshing an item's code as something that disrupts historical sequences, which is direct evidence that history is re-encoded with the current code.

### Cited Findings
**Pinterest (graph + sequence)**
- PinnerFormer: "For each action in a user's sequence, we have a PinSage embedding (256-dimensional)." PinSage is described as an aggregation of visual, text and engagement information. — [PinnerFormer, KDD'22, arXiv 2205.04507](https://ar5iv.arxiv.org/html/2205.04507)
- PinnerFormer serving: Pin embeddings "are inexpensive to compute… so we generate them from scratch daily, then compile a HNSW graph". User embeddings are inferred daily and incrementally, only for users who engaged in the past day, then merged with the previous day's embeddings and uploaded to a KV feature store. Recent actions are also pulled in real time. — [PinnerFormer](https://ar5iv.arxiv.org/html/2205.04507); summarized in [search of arXiv PDF](https://arxiv.org/pdf/2205.04507)
- The PinnerFormer text does not say whether the PinSage embeddings of past actions are logged as of action time or are the latest version. Asked directly, the fetched text contained no statement on PinSage versioning, refresh, or skew. — [PinnerFormer](https://ar5iv.arxiv.org/html/2205.04507)
- PinnerSage "is run daily over the last 90 day actions of a user on a MapReduce cluster", plus a lightweight online component for the latest actions. — [PinnerSage, arXiv 2007.03634](https://arxiv.org/pdf/2007.03634)

**Meta HSTU (generative)**
- HSTU sequentializes features by "merging the features that represent items user engaged with, as the main time series". Slowly changing series (demographics, followed creators) are compressed by keeping "the earliest entry per consecutive segment". Numerical features are removed. Tokens carry timestamps, used via relative attention bias. — [Zhai et al., Actions Speak Louder than Words, arXiv 2402.17152](https://arxiv.org/html/2402.17152)
- The HSTU paper does not say whether history item representations reflect interaction-time or current state. — [arXiv 2402.17152](https://arxiv.org/html/2402.17152) (first ~100k chars of HTML read)

**YouTube semantic IDs**
- "A key design choice in our proposal is to train and then freeze the RQ-VAE model." "As new videos get introduced into the corpus, we generate the Semantic IDs using the frozen RQ-VAE model." RQ-VAEs trained on data about six months apart gave comparable ranking quality: "semantic token space… is stable". — [Singh et al., Better Generalization with Semantic IDs, RecSys'24, arXiv 2306.08121](https://arxiv.org/html/2306.08121v2)
- The paper does not say whether a video's content embedding (and hence its SID) is recomputed if the video's content or metadata changes. — [arXiv 2306.08121](https://arxiv.org/html/2306.08121v2)

**Kuaishou OneRec (generative)**
- Items are tokenized into "coarse-to-fine semantic IDs using a reduced and fixed vocabulary". Inputs are caption, tag, ASR and OCR, combined with collaborative signals via RQ-Kmeans. The short-term user pathway uses "video identifiers vid or semantic identifiers sid". The lifelong pathway uses hierarchical K-means over the user's interaction sequence. The only update cadence stated is model parameters sent to inference "every 1000 steps". No SID regeneration frequency or staleness handling is given. — [OneRec Technical Report, arXiv 2506.13695](https://arxiv.org/html/2506.13695v4)

**ByteDance Monolith (ID-embedding, online training)**
- Sparse parameters are kept in a key-value HashTable keyed by ID. A "hash set of touched keys" is maintained. Sparse params are synced to serving "as frequent as possible (currently at minute-level)", and dense params "at day-level". — [Monolith, arXiv 2209.07663](https://ar5iv.labs.arxiv.org/html/2209.07663)

**Embedding refresh cadence / staleness in other production systems**
- Airbnb moved sequence-based recommendation embeddings from a daily batch to a push-based pipeline (Chronon). Staleness fell from about 2 days to under a minute, offline NDCG rose 1.67%, and uncancelled bookings rose about 0.3% online. — [InfoQ, Oct 2026](https://www.infoq.com/news/2026/10/airbnb-chronon-recommendation/) (secondary trade-press source)
- Instagram DV365: long-term user embeddings were robust to staleness. Fresh and stale (never-updated) versions both gave about 0.35% NE gains over baseline. — [DV365, arXiv 2506.00450](https://arxiv.org/pdf/2506.00450)
- Embedding model version upgrades break downstream consumers. Hu et al. (Stanford + Amazon) learn backward transformations that are composable "to produce any historical version of embedding", evaluated on a real recommender application. — [Learning Backward Compatible Embeddings, KDD'22, arXiv 2206.03040](https://arxiv.org/abs/2206.03040v1)

**Alibaba, LinkedIn**
- Not covered: I found no primary source on Alibaba or LinkedIn history item-embedding versioning within the tool budget.

### Inferences
- **Graph-based (PinSage/LightGCN-style):** an item's embedding depends on its neighbors and is regenerated on a schedule (daily at Pinterest). Every downstream user representation built from history (PinnerFormer, PinnerSage) is recomputed from the *current* item embeddings at each batch run. So an edit to item *j*, or a change in *j*'s neighbors, propagates into the representation of every user who interacted with *j*, retroactively. This is inferred from the daily from-scratch regeneration plus daily user re-inference. Pinterest does not state it.
- **ID-based sequence models (SASRec/HSTU/Monolith-style):** history tokens are item IDs, and the embedding row is a parameter updated continually. History is therefore always encoded with the current row. A content edit under the same ID reaches the representation only through subsequent interaction gradients, or through content features if any. This is inferred.
- **Semantic-ID generative models (TIGER/YouTube/OneRec):** with a frozen tokenizer (YouTube), an item's code is fixed at first tokenization unless its content embedding is recomputed. If the platform re-embeds edited content, the item gets a new SID and every past history containing it is re-tokenized. The continual-tokenization papers in Q3 treat code migration as perturbing historical sequences, which confirms that histories are encoded with the current code.
- So the Rules-of-ML/feature-store norm is "as-of" for raw features, while actual practice for learned item representations in history is "current". The literature does not discuss this gap as a design choice.

### Gaps
- No industrial source explicitly states the snapshot-vs-current policy for history-item embeddings.
- I found no statement from any platform on whether content edits (new title or cover) trigger re-embedding, SID reassignment, or a new item ID.
- PinnerFormer doesn't name which PinSage version is used for history items in training data (logged vs latest).

---

## Q3. Academic literature naming or studying stale vs current item representations in history, temporal leakage through item features, re-encoding history after changes

### Takeaway
Two lines of work exist, and neither one is "content edits by creators":
- **Data leakage / global timeline** (Ji et al., TOIS 2023) is about *future interactions and future items* leaking into training. It does not cover item *features* changing.
- **Continual tokenization / semantic-ID staleness** (2026, several papers, one accepted at KDD 2027 and one at SIGIR 2026) studies *collaborative drift* of existing items' codes. It explicitly frames code refresh as a trade-off against disrupting historical sequences.

I found no paper that studies item content edits (same ID, changed content) and their effect on encoding the history of users who saw the old version.

### Cited Findings
- Ji, Sun, Zhang, Li: many offline evaluations "ignore the global timeline", causing data leakage. BPR, NeuMF, SASRec and LightGCN were tested on MovieLens-25M, Yelp, Amazon-music and Amazon-electronic with a leave-last-one-out split. "all models indeed recommend future items that are not available at the time point of a test instance", and relative performance orders become unpredictable as the amount of leaked future data changes. — [Ji et al., A Critical Study on Data Leakage in Recommender System Offline Evaluation, ACM TOIS 41(3) 2023, arXiv 2010.11060](https://arxiv.org/abs/2010.11060v4); [DBLP](https://dblp.org/rec/journals/tois/JiS0L23)
- Metadata-derived identifiers can leak test information in generative rec. GRAM (ACL 2025) reports a leakage issue in an earlier generative recommender's ID construction. TIGER avoided sequential-integer ID leakage by assigning random integer IDs before splitting. — [GRAM, ACL 2025](https://aclanthology.org/2025.acl-long.1596.pdf); [Rajput et al., TIGER, NeurIPS 2023](https://papers.neurips.cc/paper_files/paper/2023/file/20dcab0f14046a5c6b02b61da9f13229-Paper-Conference.pdf)
- **SCOPE / "Semantic IDs Are Interfaces"** (Xu et al., arXiv 2612.01572, 1 Dec 2026, accepted to KDD 2027). Refreshing semantic IDs in continual settings "can reassign the tokens for old, frequently used items", which disrupts historical sequences and learned token embeddings. The paper treats updated codes as candidates and adopts only migrations expected to help, under explicit stability constraints. It reports better H@10/N@10 than full migration, plus less churn and "sequence perturbation", especially for head items. It does not address content edits or creators. — [arXiv 2612.01572](https://arxiv.org/abs/2612.01572)
- **DACT** (Feng et al., arXiv 2603.29705, Mar 2026). New interactions "induce collaborative drift in existing items". Naively fine-tuning the tokenizer changes codes for over 90% of existing items (per search snippet) and breaks the token-embedding alignment. DACT uses a per-item drift-confidence module plus hierarchical relaxed-to-strict code reassignment to limit unnecessary changes. Drift is attributed to interactions and popularity, not content edits. — [arXiv 2603.29705](https://arxiv.org/abs/2603.29705)
- **Collaborative SID staleness** (Baikalov et al., arXiv 2604.13273, SIGIR 2026). Interaction-informed IDs "become stale, i.e., their collaborative semantics no longer match recent logs". New IDs from recent data are mapped onto the existing vocabulary so the retriever can be warm-start fine-tuned. Recall/nDCG improve over fine-tuning with stale IDs, at about 8–9× less compute than full retraining. — [arXiv 2604.13273](https://arxiv.org/abs/2604.13273)
- Industrial single-level large codebook: as new items arrive and exposure shifts, static codebook partitions become misaligned with traffic. A 5-day online A/B test on 2.5% of traffic gave +0.792% on the primary consumption metric. — [arXiv 2608.21012](https://arxiv.org/pdf/2608.21012)
- A Sep 2026 preprint survey on dynamic catalogs covers item admission, semantic-ID evolution and model adaptation. It is not peer-reviewed. — [preprints.org 202609.1676](https://www.preprints.org/manuscript/202609.1676/v1)
- Embedding staleness defined as "outdated item embeddings caused by delayed retraining, or delayed indexing" (citing Zeng et al. 2024). In a cloud-device setting, reranking quality falls as the cached embedding's refresh gap grows. — [SCaLRec, arXiv 2601.22543](https://arxiv.org/html/2601.22543)
- Graph-learning staleness (historical/cached node embeddings in GNN training) is an established systems topic. Example: VISAGNN, staleness-aware large-graph training. — [arXiv 2511.12434](https://arxiv.org/pdf/2511.12434)
- Backward-compatible embeddings are version management for embedding *models*, not for item content. — [Hu et al., KDD'22](https://arxiv.org/abs/2206.03040v1)
- Strategic-creator models (exposure games) treat each creator's item as a content vector chosen strategically and scored by a fixed or learned recommender. The paper finds that algorithmic choices (e.g., non-negative vs unconstrained factorization) change equilibria. — [Hron et al., Modeling Content Creator Incentives on Algorithm-Curated Platforms, ICLR 2023, arXiv 2206.13102](https://arxiv.org/abs/2206.13102v2); adaptive producers changing content vectors: [arXiv 2401.16641](https://arxiv.org/pdf/2401.16641)

### Inferences
- **What has been studied:** "refreshing an item's representation perturbs the histories that contain it" is now named and studied, as of 2026, but only for *collaborative drift* in semantic-ID generative recommenders. The question asked there is accuracy vs migration cost. Nobody asks which way the refresh policy pushes creators.
- **What appears open:** (i) content edits under a stable item ID as a source of version change; (ii) whether history items should be encoded with the version the user actually saw or the current version; (iii) how that choice, and SCOPE/DACT-style migration rules, change creators' incentives to edit. This matches the coordinator's stated direction (刷新策略的激励设计). The closest neighbors to cite and differentiate from are SCOPE (2612.01572), DACT (2603.29705), Baikalov et al. (2604.13273) and Hron et al. (ICLR 2023).
- **Novelty risk:** SCOPE was posted on 1 Dec 2026 and accepted to KDD 2027, so this neighborhood is active. A content-edit or creator-incentive variant could appear quickly. Re-check arXiv monthly.

### Gaps
- I didn't read the full texts of SCOPE and DACT, so it is unverified exactly how they re-tokenize historical sequences (all past occurrences vs only future ones). The full papers need reading.
- I found no paper auditing whether Amazon Reviews metadata (crawled at one time, e.g., `also_bought`, sales rank) leaks future information into sequential models. The search did not surface one.

---

## Q4. Do platforms let creators edit content after publishing, and is there research on how recommenders treat edits?

### Takeaway
Yes. Post-publication edits of packaging (title, thumbnail, caption, cover) are a first-class feature on YouTube and TikTok, and YouTube even runs native A/B tests of titles and thumbnails. Platform statements describe the recommender reacting to *viewer response* after an edit, not to the edit itself. Academic study of how recommenders treat edits is close to nonexistent. One older observational YouTube study links title and thumbnail changes to traffic changes.

### Cited Findings
- YouTube "Test & Compare" / A/B testing: creators can test up to 3 titles and/or thumbnails. The winner is chosen by watch time rather than CTR. Changing the title or thumbnail during a test stops it automatically. — [YouTube Help: A/B test titles & thumbnails](https://support.google.com/youtube/answer/16391400?hl=en); [Test & compare thumbnails](https://support.google.com/youtube/answer/13861714)
- YouTube says performance changes after a title or thumbnail change happen "because our systems are responding to how viewers are interacting with your video differently rather than the act of changing the video title or thumbnail". — [YouTube Help: performance FAQ](https://support.google.com/youtube/answer/141805?hl=en)
- TikTok "Edit post": newer third-party reports (Oct 2025) describe editing the caption, hashtags, mentions, location and cover after posting, within 7 days and once per day, rolled out gradually. Older 2023–2024 sources say editing was impossible. I couldn't access an official TikTok announcement, so treat the details as unverified. — [Technobezz, Oct 2025](https://www.technobezz.com/how-to-edit-a-tiktok-caption-after-posting/); [Pallyy](https://pallyy.com/blog/how-to-edit-tiktok-captions); older contrary: [Android Authority](https://androidauthority.com/edit-tiktok-after-posting-3158742)
- Xiaohongshu: third-party operator articles advise editing and republishing a note that was rate-limited (限流) for a prohibited word or a non-compliant cover. New notes go through machine and human review, and a sudden spike in engagement may trigger a second review. This is unofficial. — [woshipm 2026](https://www.woshipm.com/share/6481427.html); [digitaling](https://www.digitaling.com/articles/919211.html)
- Empirical: an observational study of YouTube engagement dynamics analyzes post-publication title and thumbnail changes and reports associations with view and traffic changes (search traffic is reported up roughly 25% after title optimization, per the search snippet). It does not separate the algorithm's response from the audience's. — [arXiv 1611.00687](https://arxiv.org/pdf/1611.00687); earlier version [arXiv 1412.4171](https://arxiv.org/pdf/1412.4171)

### Inferences
- Because YouTube offers native title/thumbnail A/B tests, the platform has to handle multiple content versions per item at once, at least for the packaging-driven CTR/watch-time features. How those versions enter user-history encodings or item embeddings is not disclosed.
- The strategic-creator literature models content choice as a once-off, or iterated, choice of vector. It doesn't model "edit an already-published item whose history and graph neighborhood already exist". That is the specific gap the refresh-policy direction targets.

### Gaps
- I found no official documentation from Douyin, Xiaohongshu or Amazon on edit limits or on how edits affect distribution. Amazon listing-edit research was not found within the budget.
- I found no research on how recommenders internally treat post-publication content edits (re-embedding, new ID, versioned features).
