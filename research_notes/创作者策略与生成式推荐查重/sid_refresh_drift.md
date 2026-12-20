# Semantic ID drift, staleness, refresh and continual tokenization in generative recommendation (2024–2026): what is known, and whether incentives or welfare are considered

Verification legend used below:
- **[FT]**: checked against the full text (arXiv HTML, read through a fetch and summarize tool; for long pages only the first ~100k characters were read, as noted).
- **[ABS]**: checked against the arXiv abstract page only.
- **[SEARCH]**: seen only in a search snippet or summary; treat as weak.

Searches were run on 2026-12-20. 18 tool calls were made in total.

## Q1. What do the named papers propose and evaluate?

### Takeaway
Every paper in this cluster frames SID refresh as a **stability–plasticity / compute** problem, scored by accuracy (Recall/NDCG/H@10), churn and training cost. The common design pattern is "refresh selectively, protect high-exposure/head items from re-coding": SCOPE uses support-weighted and head-churn constraints, the Kuaishou dynamic codebook uses an exposure-weighted switching penalty, and Grevo uses a 5% budget. None of them models creators, content edits made by creators, incentives, or concentration of exposure as an outcome. Note that **arXiv 2603.29705 is DACT**, not a paper titled "Generative Recommendation and the Challenge of Evolution". I could not find any paper with that title.

### Cited Findings

**SCOPE: "Semantic IDs Are Interfaces: Stability-Constrained Evolution for Continual Generative Recommendation" (arXiv 2612.01572, Xu et al., 1 Dec 2026, accepted at KDD 2027) [FT]**
- Claim: SIDs are the *interface* between a changing catalog and the model. Refreshing SIDs helps adaptation but moves the token targets of old, frequently used items. This disrupts historical sequences and token-embedding alignment, and it costs compute without proportional gains. Unconstrained evolution causes high churn, *especially for high-support/head items*. — [arXiv abs](https://arxiv.org/abs/2612.01572)
- Method: refreshed codes are treated as *candidates*, and only some migrations are kept. The selection is a knapsack: max Σ x_i u_i s.t. Σ x_i ≤ B (B ∈ {10,15,20,25}% of migrated old items), support-weighted churn C_sup ≤ τ_s, and head churn C_head ≤ τ_h. The head set is the top 5% most frequent old items. — [arXiv HTML](https://arxiv.org/html/2612.01572)
- Definitions: C_sup = Σ p_i x_i 1[c_i^t ≠ c̃_i^{t+1}], where p_i is the item's frequency in historical sequences. Drift utility u_i = d(old, new code) − λ_s log(1+p_i), with d the normalized Hamming distance. Rank-aligned utility u_i = Δr_i + α·d − λ_s log(1+p_i). Selection is greedy by u_i/(p_i+ε). Other metrics are item churn, token churn and sequence perturbation C_seq (the fraction of history positions whose token sequence changes). — [arXiv HTML](https://arxiv.org/html/2612.01572)
- Results: better H@10 and N@10 than full migration; support-weighted churn down by up to 82.7%; test-sequence position perturbation down 57.2%; migrations of head items suppressed. Evaluated on continual Amazon benchmarks with TIGER-style backbones. — [arXiv abs](https://arxiv.org/abs/2612.01572)
- Exposure appears only as an *interface-rewriting cost* ("serving exposure", "traffic-weighted exposure budgets"). It is not treated as a fairness or concentration outcome. The paper says nothing about content edits, creators, incentives or strategic behavior. Its stated future direction is that continual GR should report the "stability cost" alongside accuracy. — [arXiv HTML](https://arxiv.org/html/2612.01572)
- Related work it cites on refresh: DACT (Feng et al. 2026); Baikalov et al. 2026 (staleness); Zheng et al. 2025b, "Enhancing embedding representation stability in recommendation systems with semantic id"; Chen et al. 2023 (continual generative retrieval over dynamic corpora); Shi et al. 2023 and Yoo et al. 2025 (incremental or continual LoRA for LLM recommenders). — [arXiv HTML](https://arxiv.org/html/2612.01572)

**"Mitigating Collaborative Semantic ID Staleness in Generative Retrieval" (arXiv 2604.13273, Baikalov, Bagautdinov, Muravyov, Apr 2026, SIGIR 2026) [ABS]**
- Content-only SIDs are stable but ignore interactions. Interaction-informed SIDs go *stale* as interaction patterns drift. Prior practice either keeps the SID vocabulary fixed during fine-tuning or fully rebuilds and retrains. — [arXiv abs](https://arxiv.org/abs/2604.13273)
- Proposal: refresh SIDs from recent logs, then *align* them to the existing vocabulary so the old retriever checkpoint stays compatible for warm-start fine-tuning. Evaluation is strictly chronological on three public benchmarks. Recall@K and nDCG@K improve at high cutoffs over fine-tuning with stale SIDs, and retriever-training compute drops about 8–9× versus full retraining. There is no creator, incentive or exposure content. — [arXiv abs](https://arxiv.org/abs/2604.13273)

**DACT: "Drift-Aware Continual Tokenization for Generative Recommendation" (arXiv 2603.29705, Feng, Liu, Han, Dongsheng Li, Hansu Gu, Peng Zhang, Tun Lu, Ning Gu, 31 Mar 2026) [ABS]**
- Problem: new items cause identifier collisions and shifts, and new interactions cause *collaborative drift* in existing items (co-occurrence, popularity). Naively fine-tuning the tokenizer changes the token sequences of most existing items and breaks the recommender's token-embedding alignment. — [arXiv abs](https://arxiv.org/abs/2603.29705)
- Method: (1) a tokenizer fine-tuned with a Collaborative Drift Identification Module (CDIM) that gives each item a drift confidence, so drifting and stable items are optimized differently; (2) hierarchical code reassignment with a "relaxed-to-strict" strategy that limits unnecessary changes. Framed explicitly as plasticity vs. stability. Tested on three datasets with two recommenders. The abstract does not cover content edits to existing items or creators. — [arXiv abs](https://arxiv.org/abs/2603.29705)
- The "Microsoft Research" attribution in the task brief is not stated on the abstract page. Dongsheng Li and Hansu Gu are commonly MSRA-affiliated, but I did not verify this here.

**"From a Static Multi-Level Small Semantic Codebook to a Dynamic Single-Level Large Semantic Codebook for Generative Recommendation" (arXiv 2608.21012, Xie et al. incl. Peng Jiang and Wenwu Ou, i.e. a Kuaishou-affiliated author list, Aug 2026) [FT, first ~100k of 111k chars]**
- Setup: one large semantic token (SID1) plus a collaborative token (SID2) instead of multi-level RQ. Static codebooks "drift out of step with live traffic" as new items arrive and exposure shifts. — [arXiv abs](https://arxiv.org/abs/2608.21012)
- Exposure-aware dynamic update: item weight w_i(t) = γ w_i(t−1) + (1−γ) a_i(t), with a_i(t) = 1 + log10(max{p_i(t),1}). Items that fall below ε are dropped. Centers are updated by EMA, c_k(t) = (1−α)c_k(t−1) + α c̄_k(t), from exposure-weighted daily means. **Assignment penalty: argmin_k ‖x_i − c_k(t)‖² + λ·w_i(t)·1(k ≠ s_i,ref(t−1))**, so high-exposure items pay more to switch code. — [arXiv HTML](https://arxiv.org/html/2608.21012v1)
- Cadence: "We update the codebook once per day." SID2 is a deterministic hash of a stable item key and does not change across codebook versions. On KuaiRec, 46 of 10,728 items changed SID1 (0.4288%), or 0.4383% PV-weighted. — [arXiv HTML](https://arxiv.org/html/2608.21012v1)
- Results: Recall@10 and NDCG@10 gains for OneRec-V1 and V2 backbones; about 48% fewer decoding FLOPs; QPS +28.6–47.0%; five-day online A/B on 2.5% of traffic, with the primary consumption metric +0.792%. — [arXiv abs](https://arxiv.org/abs/2608.21012)
- The paper does not explicitly cover items whose *content* changes, the handling of user history, creators, incentives or fairness. Log compression is motivated by skewed traffic ("Item frequency in industrial traffic is strongly skewed"). The paper does not discuss the fact that low-exposure items are implicitly *less* protected from reassignment. — [arXiv HTML](https://arxiv.org/html/2608.21012v1)

**SIDScope (arXiv 2608.18779, Ding, Qin, Wu, Cao; v1 Aug 2026, v2 Oct 2026) [ABS]**
- A diagnostic toolkit that audits a released SID mapping's code organization, item resolution and *compatibility with an existing model after a refresh*. It covers nine exports from seven tokenizer families on Amazon and Yelp. Findings: in GRID, tail items use 95.7 distinct codes per 100 items, but only 82.2% have globally unique codes. Prefix-based retrieval is sensitive to code assignment, and original assignments expose more targets than capacity- and popularity-preserving controls. A released refresh repairs missing codes, while model adaptation separately restores new-item recall. No creators, incentives or manipulation. — [arXiv abs](https://arxiv.org/abs/2608.18779)

**SIDInspector (arXiv 2606.10375, Ding, Chang, Qin, Liu; CIKM 2026 Resource Track) [ABS]**
- A mapping-first diagnostic that probes utilization, aliasing, neighborhood alignment, *popularity allocation* and structural cost. It reports "bounded probes linking prefix alignment to candidate exposure". Temporal churn is only an extension hook and is not analyzed. No content updates, creators or incentives. — [arXiv abs](https://arxiv.org/abs/2606.10375)

**RedMall (arXiv 2611.08519, Zhou et al., Xiaohongshu e-commerce, Oct 2026, work in progress) [ABS]**
- Hierarchical SIDs from RQ over multimodal representations, a lightweight SID encoder, sparse MoE, an exposure-aware loss (exposed but unclicked items as negatives), and GRPO plus LambdaRank. Online gains: ADVV +2.24%, CTR +0.59%, GMV +1.08%, DAB +0.95%. The abstract does not give a SID refresh cadence or say how product listing edits are handled. Merchants appear only through the ADVV metric. — [arXiv abs](https://arxiv.org/abs/2611.08519)

**DREAM: "Dynamic Refinement of Early Assignment Mappings" (arXiv 2606.06947, Guan, Wang, Zhang, Chen, Zhaojie Liu, Jun 2026) [ABS]**
- Argues that a one-time offline SID assignment, made before feedback exists, gives poorly discriminative codes to cold-start items. Pipeline: an intent-aware tokenizer generates candidate SIDs; a frozen backbone picks the best one by multi-context user support; a dynamic beam keeps multiple weighted SID hypotheses through training and inference. Only cold-start metrics are reported, on three Amazon sets. No drift, content-edit or incentive framing. — [arXiv abs](https://arxiv.org/abs/2606.06947)

**GenRecEdit (arXiv 2603.14259, Shen, Shi, Yu, Zhang, Jun Xu, Mar 2026) [ABS]**
- Applies LLM model editing to inject cold-start items into a GR model without retraining. It uses iterative token-level edits of multi-token item representations and a one-to-one trigger mechanism to limit interference between edits. Large cold-start gains at about 9.5% of retraining time. It mentions "rapidly evolving recommendation catalogs" but not SID refresh or content edits. — [arXiv abs](https://arxiv.org/abs/2603.14259)

**Additional relevant paper found: Grevo (arXiv 2607.25329, Wang, Guan, Sun, Zhang, Bao, Jul 2026) [ABS via alphaXiv]**
- Treats SID assignment as an *evolvable discrete variable*. The trained recommender acts as a posterior evaluator: it flags "high-risk" items and enumerates candidate tokens from confusable items and underused codes. It commits only a budgeted share of reassignments (example ρ ≈ 5% per round) at designated mutable layers, with vocabulary and length fixed. Lifecycle: Pre-train → Collect → Enumerate → Evolve → Retrain, run "occasionally". Reported average target-token rank falls from about 93.78 to 6.93. No creator or exposure content. — [alphaXiv](https://www.alphaxiv.org/abs/2607.25329)

### Inferences
- The field has converged on a shared objective: maximize accuracy gain from re-coding, subject to churn or stability budgets that are **weighted by exposure or support**. Head items are protected from re-coding, and low-exposure items are cheap to re-code. This is a **policy that treats items differently by popularity**. None of these papers analyzes it as a source of differential treatment, or asks what it does to the incentives of the people behind the items.
- The refresh trigger in all of these papers is *collaborative drift* (changing interactions) or *new items*. **Creator-initiated content edits to existing items** are not a modeled event in any paper here. So the question of which items get re-coded, and when, is answered on the platform side only.
- Exposure is used as an *input weight* (SCOPE's p_i, the Kuaishou paper's w_i, RedMall's loss) or a *diagnostic* (SIDScope, SIDInspector). It is never an *outcome* to be governed, such as concentration across creators.

### Gaps
- I found no paper titled "Generative Recommendation and the Challenge of Evolution". The ID given for it resolves to DACT. The coordinator should check where that title came from.
- DACT, Baikalov, DREAM, GenRecEdit, RedMall, SIDScope and SIDInspector were checked at abstract level only. Their full texts might discuss history handling or content changes. That is unlikely given the abstracts, but unverified.
- The last ~11k characters of 2608.21012 (likely appendices) were not read.

## Q2. Does any paper discuss what happens to user-history encoding when an item's SID changes (re-encode history vs keep old codes)?

### Takeaway
This is acknowledged as a *cost*, but no paper I read specifies or compares an explicit policy for re-encoding history versus keeping the old codes. SCOPE is the closest: it measures how many history positions get "reinterpreted" after migration, but it does not say whether histories are rewritten or kept. This is an open design dimension.

### Cited Findings
- SCOPE says migration "rewrites many historical target tokens" and that changed codes make "high-support supervision and serving history" get "reinterpreted after migration". It defines sequence perturbation C_seq as the fraction of item positions in evaluation histories whose token sequence changes. The text I read does not say whether histories are re-encoded with new codes or kept with old ones. — [arXiv HTML 2612.01572](https://arxiv.org/html/2612.01572)
- DACT motivates its method by saying that changing existing items' token sequences breaks the recommender's learned token-embedding alignment. The abstract gives no history policy. — [arXiv abs 2603.29705](https://arxiv.org/abs/2603.29705)
- Baikalov et al. align refreshed SIDs to the existing vocabulary so the checkpoint stays compatible. This keeps the *vocabulary* stable, but the abstract does not state the history-encoding policy. — [arXiv abs 2604.13273](https://arxiv.org/abs/2604.13273)
- In the Kuaishou dynamic-codebook paper, the dynamic arm fine-tunes from a static checkpoint on targets encoded with the new codebook. User-history handling is not addressed. — [arXiv HTML 2608.21012](https://arxiv.org/html/2608.21012v1)
- In Grevo, the history input is the user's past interaction SIDs, and evolution re-assigns SIDs before retraining. The page summary does not state whether old histories are rewritten. — [alphaXiv 2607.25329](https://www.alphaxiv.org/abs/2607.25329)
- OneRec's report says SIDs are used "for user interaction histories" but does not say whether histories are re-tokenized. — [arXiv HTML 2506.13695v4](https://arxiv.org/html/2506.13695v4)

### Inferences
- From the shared design (fine-tune on targets under new codes, measure perturbation of history positions), the implicit default appears to be **"re-express everything with the current mapping"**, with refresh limited to keep that rewrite small. A dual-version policy, where a history entry keeps the code the user actually saw, appears unexplored. So does any account of which content version a history entry refers to after an edit.
- For the user's research direction (which vectors to recompute, which content version to use in user histories, whether codes migrate), the history-version question is the least-covered piece. It is the clearest open slot.

### Gaps
- I did not read the full texts of DACT, Baikalov or Zheng et al. 2025b ("Enhancing embedding representation stability … with semantic id", cited by SCOPE). Any of them could state a history policy.

## Q3. Do industrial reports (OneRec, OneRec-V2, YouTube, Spotify, Snapchat, Pinterest) state how often SIDs are recomputed or how content edits are handled?

### Takeaway
Mostly no. YouTube's Semantic ID paper explicitly **trains then freezes** the RQ-VAE, argues that the IDs are stable over six months, and assigns codes to new videos with the frozen model. It says nothing about edits to an existing video's content. The OneRec technical report describes a fixed RQ-Kmeans pipeline with no refresh cadence. The only explicit cadence I found is the Kuaishou-affiliated 2608.21012 paper: **daily** codebook updates with an exposure-weighted penalty on switching.

### Cited Findings
- YouTube (Singh et al., "Better Generalization with Semantic IDs", arXiv 2306.08121) [FT]: "A key design choice in our proposal is to train and then freeze the RQ-VAE model from Stage 1". It acknowledges that "Recent data may include items that may not exist in the training distribution". Appendix A.2, "Stability of Semantic IDs over time", compares RQ-VAEs trained six months apart and calls the token space "stable". New videos get IDs from the frozen RQ-VAE, while the ranking model is retrained sequentially on recent logs. The paper gives no RQ-VAE retraining schedule and no handling of content changes after assignment. — [arXiv HTML](https://arxiv.org/html/2306.08121)
- OneRec Technical Report (arXiv 2506.13695v4) [FT, first ~100k of 113k chars]: Section 2.1 describes a "reduced and fixed vocabulary" and nearest-centroid assignment. The multimodal inputs are caption, tags, ASR, OCR, cover and frames. The report gives no recompute cadence and no handling of changes to existing items' codes or of content edits. — [arXiv HTML](https://arxiv.org/html/2506.13695v4)
- The same OneRec report is relevant to concentration. Section 4.3.3 notes that "viral content farms represent a significant portion of content creators". It also says that without post-filtering "the exposure ratio of viral content increases significantly", and that a Specific Industrial Reward cut viral exposure by 9.59%. So concentration is handled at the **reward/RL layer**, not at the tokenizer or refresh layer. — [arXiv HTML](https://arxiv.org/html/2506.13695v4)
- Kuaishou-affiliated 2608.21012: "We update the codebook once per day", with an exposure-weighted penalty on SID change and a hashed, stable SID2. — [arXiv HTML](https://arxiv.org/html/2608.21012v1)
- "Atomic Creator Tokens" (arXiv 2611.00323, Oct 2026) [ABS]: the standard recipe tokenizes each *creator* into a SID by quantizing a frozen embedding. The authors argue that the frozen quantizer blocks gradients, and that SID collisions resolved by a popularity tie-break favor already-popular creators. They replace SIDs with one-to-one creator tokens, with a reported +19.8 Recall@15 and a positive live A/B. — [arXiv abs](https://arxiv.org/abs/2611.00323)

### Inferences
- The industrial default seems to be either a **frozen tokenizer with nearest-code assignment for new items** (YouTube, apparently OneRec) or a **frequent but damped refresh** (daily, exposure-penalized). In both, an item whose content is edited would either keep a stale code or be re-assigned at the platform's discretion. Neither case is documented.
- The Atomic Creator Tokens finding (collision tie-breaks favor popular creators) is the one place I saw where tokenizer mechanics are tied directly to **creator-level exposure concentration**. That is useful prior evidence that tokenization choices have distributional effects.

### Gaps
- I did not search **OneRec-V2, Spotify, Snapchat or Pinterest** reports specifically, for lack of budget. I have no verified statements about their SID refresh cadence or content-edit handling.
- I did not read the final ~13k characters of the OneRec report.

## Q4. Is there any mention of strategic manipulation of tokenization, or of creators gaming code assignment?

### Takeaway
I found no paper that models creators or sellers strategically editing content to change their SID or code assignment, and none that studies the incentive or welfare effects of a refresh policy. Adjacent work exists in two separate silos. (a) *Adversarial* attacks on LLM and generative recommenders by rewriting item text or poisoning interactions; the closest SID-specific one, AlignPoison, explicitly holds the tokenizer fixed. (b) *Strategic-creator / performative* recommendation theory, which does not model SIDs.

### Cited Findings
- AlignPoison (arXiv 2610.14487) studies semantic-ID generative recommenders under top-K query access and interaction-history injection, with **metadata, prompts and tokenizer held fixed**. The attack goes through interactions, not through re-coding. [SEARCH] — [arXiv PDF](https://arxiv.org/pdf/2610.14487)
- Prompt-Unknown Promotion Attacks (arXiv 2604.23640) rewrite a target item's *title* toward language the recommender favors, plus behavioral-context manipulation, against LLM-based sequential recommenders. This is content editing as an attack, but not SID-specific. [SEARCH] — [arXiv PDF](https://arxiv.org/pdf/2604.23640)
- Stealthy Attack on LLM-based Recommendation (arXiv 2402.14836) shows that changing an item's text at test time can significantly boost its exposure. [SEARCH] — [ar5iv](https://ar5iv.arxiv.org/html/2402.14836)
- GuardAgent (arXiv 2611.22274) is a detector for adversarial promotional text in LLM-based recommendation. [SEARCH] — [arXiv PDF](https://arxiv.org/pdf/2611.22274)
- A generative recommendation survey (arXiv 2510.27157) states that attack studies on LLM-based generative recommendation are preliminary and that defenses are limited. [SEARCH] — [arXiv PDF](https://arxiv.org/pdf/2510.27157)
- Strategic-creator theory: "Performative Recommendation: Diversifying Content via Strategic Incentives" (arXiv 2302.04336). An AAAI paper argues that creating content to attract users can strengthen competitors through the recommender and reduce one's own exposure, and that Tullock-contest mechanisms may lack equilibria. Neither involves SIDs. [SEARCH] — [arXiv 2302.04336](https://arxiv.org/pdf/2302.04336); [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/42169/46130)
- Strategic publishers in GenAI answer engines (arXiv 2607.25514): publishers may modify content to increase attribution-based exposure in GenAI responses. The setting is question answering and attribution, not SID recommenders. [SEARCH] — [arXiv PDF](https://arxiv.org/pdf/2607.25514)
- In all of the refresh papers (SCOPE, DACT, Baikalov, 2608.21012, Grevo, SIDScope, SIDInspector), the pages I read have no mention of creators, incentives, strategic behavior or manipulation. — see Q1 sources.

### Inferences
- The gap is specific. *Exposure-weighted refresh rules* (protecting head items from re-coding, re-coding the tail cheaply) are now published and deployed (daily at Kuaishou scale per 2608.21012). These rules decide **whose edits actually move the item's representation**. Nobody has analyzed them as a mechanism that creators respond to, or measured whether they amplify concentration.
- Two literatures must be joined for this direction: (i) continual tokenization (SCOPE, DACT, staleness alignment, the dynamic codebook, Grevo), which supplies the refresh-policy design space and the churn metrics; and (ii) strategic-creator / performative recommendation, which supplies the game-theoretic framing. The attack literature (title rewriting, AlignPoison) shows that content edits move exposure in LLM and generative recommenders. That supports the premise that creators' edits are a real lever.
- Caution for the novelty claim: this search was limited (about 18 calls). One targeted query on "strategic creators + semantic ID" returned nothing on point. But economics-and-computation venues (EC, WINE) and RecSys 2026 short papers were not searched directly.

### Gaps
- I did not read AlignPoison's or the promotion-attack papers' full texts. Statements about them come from search snippets.
- No search was run in EC, WINE or NeurIPS game-theory venues for "tokenization" combined with "strategic"; this should be done before claiming novelty.
- I did not check for patents or industrial blog posts (e.g., Kuaishou or Xiaohongshu engineering blogs) on SID refresh or content-edit policy.
