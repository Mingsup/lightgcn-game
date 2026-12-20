# Popularity bias, long-tail exposure and diversity in semantic-ID generative recommendation (2023–Dec 2026)

Scope: TIGER-style RQ-VAE / RQ-KMeans semantic IDs (SIDs) with autoregressive decoding, plus the OneRec family. Search date: 2026-12-20.

How each source was read:
- **[FT]**: I read the full text (arXiv HTML) through the tool.
- **[ABS]**: only the arXiv abstract page.
- **[SNIP]**: only a search-result snippet. Treat these as leads that still need checking.

---

## Q1. What do the main papers name as root causes, and what fixes do they propose?

### Takeaway
The papers name four main mechanisms:
1. **Token-level MLE imbalance.** Tail tokens rarely appear as training targets, so they get little gradient ("gradient starvation"), and frequent tokens get over-predicted.
2. **Popularity-agnostic tokenization.** Tail items share prefixes with head items, so head tokens win at each branching point. Codebooks are also used unevenly or collapse.
3. **Beam-search prefix pruning.** Tail items are cut off early because a prefix is scored by the probability mass of its whole subtree.
4. **No item-level memorization.** Shared-prefix generation does not memorize item co-occurrence the way collaborative filtering does.

The proposed fixes act on the tokenizer (splitting popular tokens, variable-length IDs, skeleton prefixes, balanced quantization), the loss (unlikelihood, token weighting), or decoding and retrieval (debiased beam search, partial matching, co-occurrence pools). Every one of them treats the catalog as fixed and the problem as a single round.

### Cited Findings

**Echoes in Filter Bubble / Ghost (arXiv 2605.16825, v3 28 May 2026) [FT]**
- Two root causes:
  - A "token-level optimization flaw": under NLL, tail-item tokens rarely act as targets and mostly sit in the softmax denominator as negatives. The paper calls this "gradient starvation" (Lemma 1).
  - "Undifferentiated tokenization": RQ-VAE and RQ-KMeans assign SIDs without regard to popularity, so tail items share prefixes with many head items and head tokens dominate at the branching points (Corollary 1, Lemma 2). — [arXiv HTML](https://arxiv.org/html/2605.16825)
- Lemma 2: the head-over-tail ratio grows geometrically with the number of competing decoding steps z, bounded by (γ_min)^(−z) with γ_min > 1. The paper discusses prefix sharing but does not analyze beam search. — [arXiv HTML](https://arxiv.org/html/2605.16825)
- Fix 1, Asymmetric Unlikelihood Optimization: an unlikelihood loss over "undesired" SIDs for each tail item, taken from similar head items (top-200 by cosine similarity, then top-5 by negative longest common prefix), with α=0.1. — [arXiv HTML](https://arxiv.org/html/2605.16825)
- Fix 2, Skeleton-Founded Tokenization: head items get SIDs of length L^h, and each tail item copies its nearest head item's prefix and adds L^t more tokens. This moves the branching point to step L^h+1. — [arXiv HTML](https://arxiv.org/html/2605.16825)
- Setup:
  - Data: Amazon Instruments, Arts and Games.
  - Head/tail split: top 20% of items by popularity are head, the other 80% tail.
  - Backbones: Qwen2.5-3B, plus Qwen3 0.6B–8B for scaling. TIGER is not used as a backbone.
  - Metrics: HR/NDCG overall and on the tail, MGU (mean group unfairness), ARP (average recommendation popularity), and a composite CNS score.
  - Results: tail HR up about 64% and MGU down about 56% on average. Overall HR/NDCG drops about 6–7% relative to LC-Rec. — [arXiv HTML](https://arxiv.org/html/2605.16825)
- Venue: the arXiv page lists none. A NeurIPS 2026 poster page with a near-identical title ("…in Generative Recommender Systems") appeared in search results — [neurips.cc listing, SNIP](https://neurips.cc/virtual/2026/poster/148459). Affiliations: PolyU, Central South University, NSC Tianjin, City University of Macau, Griffith.

**ReSID (arXiv 2611.16404, Nov 2026) [ABS]**
- Root cause: skewed interactions plus tight serving budgets.
- Under equal code lengths, *parallel* SIDs beat *sequential* SIDs on tail items.
- Decoded sequences often reach relevant tail items through partial matches. That recovery fails when beam search prunes every prefix that could be completed within a mismatch tolerance. — [arXiv abs](https://arxiv.org/abs/2611.16404)
- Fix: long parallel SIDs, popularity-debiased and user-semantic-aware beam search, and partial SID matching.
- The authors say it is deployed in production and serves main traffic with "substantial business gains", but give no figures. — [arXiv abs](https://arxiv.org/abs/2611.16404)
- Note: a different paper, arXiv 2602.02338, is also called "ReSID" in a search snippet (SID tokenizers built for recommendation rather than reconstruction) — [SNIP](https://www.arxiv.org/pdf/2602.02338). Don't confuse the two.

**CRAB (arXiv 2604.05113, Apr 2026) [ABS]**
- Imbalanced tokenization inherits popularity bias from historical interactions and can amplify it, and training favors popular tokens. — [arXiv abs](https://arxiv.org/abs/2604.05113)
- Fix (post-hoc): split over-popular tokens while keeping the hierarchy, and add a tree-structured regularizer so unpopular tokens get more informative representations. — [arXiv abs](https://arxiv.org/abs/2604.05113)
- The authors are likely an e-commerce industry group (Kannan Achan et al.). This is inferred from the author list; the page shows no affiliations.

**GENPLUGIN (arXiv 2507.03568, Jul 2025) [ABS]**
- Root causes: "generation exposure bias" (train/inference mismatch in teacher forcing) and poor long-tail ID generalization. — [arXiv abs](https://arxiv.org/abs/2507.03568)
- Fixes:
  - A dual encoder with a shared decoder, plus contrastive alignment of the language and ID views.
  - During training, ground-truth ID tokens are probabilistically replaced by predictions from the language encoder.
  - Retrieval-based augmentation that draws on similar users.
- Note: "exposure bias" here is the seq2seq term, not item exposure. — [arXiv abs](https://arxiv.org/abs/2507.03568)

**Generative Recommenders Forget the Long Tail / CAPE (arXiv 2610.29298, Oct 2026) [ABS]**
- Retrieval: beam search keeps prefixes by the probability mass of their subtrees, so tail items are pruned early, and widening the beam admits only a few more. — [arXiv abs](https://arxiv.org/abs/2610.29298)
- Ranking: even when tail items are admitted, the generator's likelihood puts them below head items.
- Shared cause: shared-prefix generation lacks item-level memorization (co-occurrence) that collaborative filtering provides.
- Fix: a training-free memorization channel that pulls co-occurrence-supported tail items from outside the beam, followed by calibrated ranking. Evaluated offline in product and music domains. — [arXiv abs](https://arxiv.org/abs/2610.29298)

**Token-weighted multi-target learning (arXiv 2601.17787, v2 Aug 2026) [ABS]**
- Uniform token NLL ignores that prefix tokens set coarse groups while later tokens disambiguate. On long-tailed data, rare tokens get too little signal. — [arXiv abs](https://arxiv.org/abs/2601.17787)
- Fix: Front-Greater Weighting (prefix-aware) plus frequency weighting, combined in a multi-target curriculum. — [arXiv abs](https://arxiv.org/abs/2601.17787)
- A search snippet from the HTML says TIGER "disproportionately recommends popular items while overlooking less popular ones". — [SNIP](https://arxiv.org/html/2601.17787)

**VarLenRec (arXiv 2605.17779, v2 Jun 2026, cs.LG) [ABS]**
- "Popularity-Length Paradox": popular items do best with short IDs, while tail items need longer codes because they depend on fine-grained content features. — [arXiv abs](https://arxiv.org/abs/2605.17779)
- Fix:
  - PIBA: optimal ID length should scale as a negative power of popularity.
  - Hyperbolic residual quantization on the Poincaré ball.
  - A differentiable soft length controller. — [arXiv abs](https://arxiv.org/abs/2605.17779)

**CARE (arXiv 2602.03692, WWW 2026) [ABS + SNIP]**
- Abstract: "token-level bias escalates as token generation progresses". — [arXiv abs](https://arxiv.org/abs/2602.03692)
- A search snippet from the PDF reports popularity bias amplified at every generation step: an average 246% amplification on the most popular token group, larger for later fine-grained tokens. The number is not on the abstract page and I have not checked how it was measured. — [SNIP](https://arxiv.org/pdf/2602.03692)

**FSGR (arXiv 2608.12845, v2 Dec 2026) [ABS]**
- "Token Frequency Bias": high-frequency SID tokens are systematically over-predicted. Causes:
  - Imbalanced codebooks during SID construction.
  - Popularity imbalance combined with MLE.
- Because SID tokens map to semantic categories, the bias becomes unfair exposure across item categories. — [arXiv abs](https://arxiv.org/abs/2608.12845)
- Fix: Balanced Semantic Quantization plus Hierarchical Frequency Calibration fine-tuning. Reports "token-level distributional fairness" and item-group exposure fairness. — [arXiv abs](https://arxiv.org/abs/2608.12845)

**Generative News Rec Reproduces Popularity (arXiv 2611.25606, ABCSS workshop @ IEEE BigData 2026) [ABS]**
- Mechanism: memorization. Frequently logged articles become repeated training text, which the model memorizes and reproduces. — [arXiv abs](https://arxiv.org/abs/2611.25606)
- Setup: Llama-3-8B continually trained to generate the next article title, on about 20M sessions from a Japanese news service.
- Deduplicating training targets lowers memorization and concentration but costs accuracy. — [arXiv abs](https://arxiv.org/abs/2611.25606)
- This model generates titles as text, not RQ-VAE SIDs, so it is an adjacent rather than core case.

**Codebook collapse and collision (tokenizer-quality papers; mostly [SNIP])**
- TIGER (NeurIPS 2023) keeps a SID→item lookup table, and detects and fixes collisions only once, after RQ-VAE training. — [TIGER PDF, SNIP](https://arxiv.org/pdf/2305.05065)
- Snapchat's SID report: a single embedding source makes inputs more homogeneous, which "exacerbates collapse". — [arXiv 2604.03949, SNIP](https://arxiv.org/pdf/2604.03949)
- HiD-VAE (arXiv 2508.04618) adds a uniqueness objective. Reported collision rate on Sports: 2.8%, down from 19.5% for RQ-VAE. — [SNIP](https://arxiv.org/pdf/2508.04618)
- FineSID (arXiv 2609.36670) tracks global codebook usage to prevent collapse. — [SNIP](https://arxiv.org/pdf/2609.36670)
- These papers frame collapse and collision as problems of ID quality and uniqueness. I found **no source that directly measures how collisions affect long-tail exposure**.

**Item-side fairness in LLM recommendation (adjacent)**
- IFairLRS (arXiv 2402.15215) is used as a baseline in Ghost — [arXiv](https://arxiv.org/pdf/2402.15215); [Ghost HTML](https://arxiv.org/html/2605.16825)
- FAIDER (arXiv 2611.10285), fairness-aware decoding — [SNIP](https://arxiv.org/pdf/2611.10285)

### Inferences
- The field agrees on a two-part story: imbalance in training targets, compounded by the prefix-tree structure. Ghost's Lemma 2, CARE's per-step amplification, and CAPE's subtree-mass pruning are three views of the same compounding. A natural shared quantity is the probability mass, or exposure, that reaches each prefix node.
- Fixes split into three families: tokenizer reshaping (CRAB, SKT, VarLenRec, FSGR-BSQ, ReSID's parallel SIDs), loss reweighting (AUO, token weighting, FSGR-HFC), and decoding or retrieval (ReSID beam, CAPE).
- Several fixes put popularity directly into the ID structure: VarLenRec makes length a function of popularity, Ghost-SKT gives head and tail different prefix depths, and CRAB splits popular tokens. **None of these papers asks how such a structure reshapes producers' incentives.** If code length or prefix position depends on popularity, items have an incentive to move toward head-item prefixes. This is my inference, not a claim made in any paper.

### Gaps
- For most abstract-only papers (CRAB, GENPLUGIN, CAPE, VarLenRec, FSGR, DACT), I don't know the dataset names or exact metrics.
- I could not verify the 246% figure or how CARE measures it.
- No source quantifies the effect of SID collisions on tail items.

---

## Q2. Which papers use production A/B tests, and which use offline benchmarks?

### Takeaway
Nearly all of the debiasing papers are evaluated offline on Amazon review subsets (Instruments, Arts, Games, Office, Toys, Sports, and similar), sometimes with music or news data. The production evidence comes from three places: the OneRec technical reports, ReSID's bare deployment claim, and a Kwai multi-decoder paper. The most informative production result is OneRec-V2's own appendix, which reports a large drop in cold-start video views.

### Cited Findings
- **OneRec-V2 (arXiv 2508.20900) [FT, Appendix D, Table 9]** compares V2 with V1 in a 1% group, cache disabled:
  - Kuaishou: Cold-Start Video View −44.704%, Cluster Density +11.692%.
  - Kuaishou Lite: Cold-Start Video View −36.730%, Cluster Density +7.933%.
  - The appendix calls the cold-start drop "a critical challenge that requires careful consideration". — [arXiv HTML](https://arxiv.org/html/2508.20900)
- In the main 5% A/B test (Table 8), OneRec-V2 reports no cold-start, diversity, long-tail or creator-side metrics. It does report Follow +4.73% on Kuaishou and +5.63% on Lite. The paper does not describe how SIDs are assigned or refreshed for new or changing videos. — [arXiv HTML](https://arxiv.org/html/2508.20900)
- **OneRec V1 (arXiv 2506.13695) [SNIP]**: a later version says the system handles about 25% of total QPS and improves core metrics "including video cold start, and distribution balance". — [arXiv](https://arxiv.org/pdf/2506.13695)
- **Multi-Decoder OneRec (arXiv 2607.26500, Kwai Brazil) [SNIP]** adds a dedicated cold-start decoder with route quotas. Seven-day test: Cold-Start +2.09%, usage time per device +0.37%. — [arXiv](https://arxiv.org/pdf/2607.26500)
- **ReSID [ABS]** claims production deployment on main traffic with no numbers. — [arXiv abs](https://arxiv.org/abs/2611.16404)
- **Ghost [FT]** is offline only (three Amazon datasets). — [arXiv HTML](https://arxiv.org/html/2605.16825)
- **CRAB, GENPLUGIN, token weighting, VarLenRec, CAPE, FSGR, CARE [ABS]** mention no online test. — see the links in Q1.
- **News memorization** uses real production logs (about 20M sessions) but offline training and analysis. — [arXiv abs](https://arxiv.org/abs/2611.25606)

### Inferences
- The OneRec-V2 numbers are the strongest industrial evidence that moving to a more capable generative recommender can sharply concentrate exposure: fewer cold-start views and denser clusters. It comes from the system builder's own report, not from a debiasing paper.
- The academic debiasing work has not been validated in production, apart from ReSID's unquantified claim.

### Gaps
- I did not find the OneRec V1 cold-start and "distribution balance" numbers in full text.
- No production paper reports creator-side outcomes such as creator retention, upload behavior or content changes.

---

## Q3. Does any paper model feedback loops or item/creator adaptation in generative recommenders?

### Takeaway
I found exactly **one closed-loop, multi-round simulation of SID generative recommenders: RecLoop (arXiv 2606.17707, ACM TOIS 2026)**. It retrains every cycle for 15 cycles with LLM user agents, and finds that code-space concentration builds up, most sharply at the first SID layer. **Its catalog is fixed, it has no creators, and it does not say whether SIDs are rebuilt between rounds.**

A separate 2026 line on continual tokenization (DACT, SCOPE) handles items whose *collaborative* signal drifts and asks which item codes to migrate. They frame this as a stability/accuracy problem, not as exposure or creator incentives, and none of these papers models items' content changing or creators responding strategically.

Creator-incentive and exposure-game work exists for classic recommenders and for generative *search* or QA engines, but **I found nothing that connects creator strategy to SID tokenization or generative recommendation.**

### Cited Findings

**RecLoop: "Do Generative Recommenders Deepen the Information Cocoon?" (arXiv 2606.17707, Shandong University and Renmin University; journal metadata lists ACM TOIS 2026) [FT]**
- Setup:
  - Each cycle the recommender shows a top-5 list, a Qwen3-8B user agent picks one item, and the pick is appended to the user's history. The recommender is retrained at the end of every cycle, for 15 cycles.
  - Data: Amazon Office (4,905 users, 2,420 items) and Toys (19,412 users, 11,924 items).
  - Models: SASRec, Mamba4Rec, TIGER, and OneRec at 0.5B, 1.5B and 3B via MiniOneRec.
  - Tokenization variants: semantic IDs from text embeddings vs. collaborative IDs from SASRec embeddings. — [arXiv HTML](https://arxiv.org/html/2606.17707)
- Exposure metrics: category entropy, pairwise Jaccard across users, coverage, Gini.
- Code-space ("structural cocoon") metrics: layer-wise code entropy, top-κ code concentration, relative entropy reduction per layer, unique prefixes per layer, and active codes per layer. — [arXiv HTML](https://arxiv.org/html/2606.17707)
- TIGER on Office:
  - Entropy reduction by layer: 53.6% (L0), 40.4% (L1), 13.4% (L2).
  - First-token entropy falls from 0.895 to 0.451.
  - Top-10 L0 code mass rises from 27.0% to 86.6%. — [arXiv HTML](https://arxiv.org/html/2606.17707)
- Gini on Toys, cycle 1 → 15: TIGER 0.933 → 0.970, OneRec 0.903 → 0.916, SASRec 0.598 → 0.907. — [arXiv HTML](https://arxiv.org/html/2606.17707)
- Collaborative IDs reduce TIGER's layer-2 unique prefixes markedly, while semantic IDs stay stable. Larger OneRec models keep more codes active. — [arXiv HTML](https://arxiv.org/html/2606.17707)
- The catalog is fixed with no new items, creators are not discussed, and re-tokenization across rounds is not stated (a fixed codebook is implied). The authors list as limitations an uncalibrated simulator, one trajectory per configuration, and only two datasets. — [arXiv HTML](https://arxiv.org/html/2606.17707)

**Continual tokenization and code migration**
- **DACT, Drift-Aware Continual Tokenization (arXiv 2603.29705, Mar 2026) [ABS]**: drift means *collaborative* drift (co-occurrence and popularity change) in existing items. The method separates items whose codes should adapt from items whose codes should stay fixed. It does not mention content edits or creators. — [arXiv abs](https://arxiv.org/abs/2603.29705)
  - A search snippet says naive tokenizer fine-tuning can change the token sequences of most existing items and break token–embedding alignment. — [SNIP via alphaxiv](https://www.alphaxiv.org/audio/2603.29705)
  - A related ACM DOI, "Drift-Aware Incremental Token Adaptation with Collaborative Semantics", appeared in search results — [SNIP](https://doi.org/10.1145/3805712.3809645)
- **SCOPE, "Semantic IDs Are Interfaces" (arXiv 2612.01572, accepted to KDD 2027 per the arXiv comments) [ABS]**: treats refreshed codes as *candidates* and applies only the migrations that are expected to help, under stability constraints.
  - Stability metrics: support-weighted churn and test-sequence position perturbation.
  - It reports "consistently suppressing migrations among high-support head items".
  - It does not address exposure, content changes or creators. — [arXiv abs](https://arxiv.org/abs/2612.01572)
  - A search snippet says updating the recommender while keeping the tokenizer stable is more robust but cannot fully track collaborative drift. — [SNIP](https://arxiv.org/pdf/2612.01572)
- **Semantic Subword Tokenization (arXiv 2608.22734)** re-tokenizes historical items into variable-length subwords. — [SNIP](https://arxiv.org/html/2608.22734)

**Feedback-loop concentration via memorization**
- The news memorization paper describes a loop in words: log popularity becomes training text, which is memorized and then recommended again. It does not simulate multiple rounds. — [arXiv abs](https://arxiv.org/abs/2611.25606)

**Creator incentives (classic recommenders and generative engines, not SID generative recommenders)**
- Exposure games: Hron et al., ICLR 2023 oral. Small architectural choices change whether creator equilibria exist and what they look like. — [OpenReview](https://openreview.net/forum?id=l6CpxixmUg); [ICLR](https://iclr.cc/virtual/2023/oral/12766)
- A 2023 research agenda on recommender ecosystems (mechanism design, RL, generative models). — [arXiv 2309.06375](https://arxiv.org/pdf/2309.06375)
- Strategic publishers competing in generative AI and QA systems — [arXiv 2607.25514](https://arxiv.org/html/2607.25514v1); mechanism design for generative engines — [arXiv 2608.11390](https://arxiv.org/pdf/2608.11390). These cover LLM answer engines and citation, not SID recommenders.
- Classic feedback-loop simulation showing popularity amplification — [CIKM 2020](https://dl.acm.org/doi/pdf/10.1145/3340531.3412152)

### Inferences
- **What has been done:**
  1. Demand-side feedback loops in SID generative recommenders, with a fixed catalog (RecLoop).
  2. Tokenizer refresh as an accuracy/stability trade-off (DACT, SCOPE).
  3. Creator exposure games in embedding or MF recommenders and in generative search.
- **The open intersection:** supply-side adaptation, meaning creators editing content in response to the tokenizer and recommender, combined with refresh and migration policy (which items get re-encoded, which content version user histories point to, whether codes migrate), and the effect of both on exposure concentration in a SID recommender. I found no paper covering this. That supports the user's chosen direction ("刷新策略的激励设计", incentive design for refresh policy), but my search was limited: about 20 queries and fetches, mostly abstracts.
- SCOPE's empirical finding, that it consistently suppresses migrations of high-support head items, is itself a refresh policy with possible distributional effects. Whose codes are allowed to move may advantage incumbents. The paper does not analyze this, and it is a concrete hook for the proposed research.
- RecLoop's concentration result relies on a fixed codebook and a fixed catalog. Adding content edits and re-tokenization would be a natural extension, and RecLoop is the most direct prior work to compare against.

### Gaps
- I did not read the full text of DACT or SCOPE, so it is unconfirmed whether either includes any exposure or popularity-distribution analysis beyond "head-item churn".
- I found no paper on generative recommenders in which item content itself changes (edits, versions), as opposed to collaborative drift.
- I did not run targeted searches on OpenReview or the RecSys/SIGIR 2026 proceedings, so a workshop paper on this intersection could exist without my finding it.

---

## Q4. How is prefix concentration or code-level popularity measured?

### Takeaway
Only a few papers measure concentration in *code space*. RecLoop has the most explicit set: layer-wise code entropy, top-κ code mass, unique prefixes and active codes per layer. FSGR reports "token-level distributional fairness", CARE reports per-step amplification for popular token groups, and SCOPE measures code churn. Ghost argues theoretically at the token level but evaluates only with item-level metrics.

### Cited Findings
- **RecLoop [FT]**:
  - Layer-wise code entropy H_{t,n} and its normalized form (Eq. 6).
  - Top-κ code concentration, the cumulative mass of the κ most frequent codes at layer n (Eq. 7).
  - Relative entropy reduction δ_n (Eq. 8).
  - Unique code prefixes and active codes per layer (shown in figures).
  - It does not use a metric called "prefix entropy", and it does not apply Gini to codes. — [arXiv HTML](https://arxiv.org/html/2606.17707)
- **Ghost [FT]** proves things about token-level dominance (Lemmas 1–2) but evaluates with item-level HR/NDCG on the tail, MGU, ARP and CNS. It has no code-level metric. — [arXiv HTML](https://arxiv.org/html/2605.16825)
- **CARE [SNIP]** reports per-generation-step amplification of popularity bias for the most popular token group (avg. 246%). Method not checked. — [SNIP](https://arxiv.org/pdf/2602.03692)
- **FSGR [ABS]** reports "token-level distributional fairness" and item-group exposure fairness. The exact definitions are not on the abstract page. — [arXiv abs](https://arxiv.org/abs/2608.12845)
- **SCOPE [ABS]** measures support-weighted churn of item codes and test-sequence position perturbation, which is code stability rather than popularity. — [arXiv abs](https://arxiv.org/abs/2612.01572)
- **Tokenizer-quality papers** measure codebook utilization and collision rate, e.g. HiD-VAE at 2.8% vs. 19.5% for RQ-VAE on Sports. — [SNIP](https://arxiv.org/pdf/2508.04618)
- **OneRec-V2** uses "Cluster Density" as an online metric. The paper does not define it relative to SIDs. — [arXiv HTML](https://arxiv.org/html/2508.20900)

### Inferences
- There is no standard metric for prefix concentration. RecLoop's layer-wise entropy and top-κ mass are the closest thing to a reusable baseline. A research project could define exposure mass per prefix node, which counts how much exposure flows through each node of the code tree, and its Gini or entropy by depth. That would connect Ghost's compounding lemma, CAPE's subtree-mass pruning and RecLoop's layer-0 collapse in one quantity.
- None of the metrics tracks how the code-space distribution *responds* to items changing their content or codes, so a metric for supply-side drift into crowded prefixes is still missing.

### Gaps
- I did not see FSGR's or CARE's exact metric definitions, because I lacked full text.
- How OneRec defines Cluster Density, and whether it relates to SID clusters, is unknown.
