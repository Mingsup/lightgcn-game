# Strategic content creators in recommender systems (2017–2026): frameworks, representation externalities, and generative / LLM / semantic-ID recommenders

Verification legend (applies to every bullet):
- **[V-text]** checked against the paper's full text (HTML) in this session.
- **[V-abs]** checked against the arXiv abstract or proceedings page in this session. The model details are only as specific as the abstract.
- **[S]** comes only from a search-engine summary. Treat as low confidence.
- **[M]** comes from the researcher's prior knowledge and was not re-checked in this session. These items are in the Gaps sections only.

Search date: 2026-12-20. Roughly 25 tool calls (searches plus fetches). I did not do a complete Google Scholar "cited-by" crawl.

## Q1. Which papers define the core frameworks, and what does each assume?

### Takeaway
The core frameworks share one recommender abstraction. Users are **fixed vectors**, drawn from a fixed distribution and usually pre-learned by MF or a two-tower model and then frozen. An item's score is a dot product between the user vector and the creator-chosen item vector, turned into exposure by hardmax/top-1, softmax, or top-K. Creators pick an item vector, a quality or effort level, or a clickbait level. The solution concepts are Nash equilibrium (pure, mixed, local, or ε) and learning dynamics. Creators interact **only through competition for exposure slots or attention share**. In none of the core models does one creator's change alter other items' representations or users' representations.

### Cited Findings
**Hron, Krauth, Jordan, Kilbertus, Dean, "Modeling Content Creator Incentives on Algorithm-Curated Platforms" (exposure games), ICLR 2023 (top 5%), arXiv 2206.13102** [V-text]
- Users are embeddings c ∈ ℝ^d from a fixed demand distribution P_c. In the experiments, P_c is the empirical distribution of learned user embeddings from PMF/NMF trained on MovieLens-100K and LastFM-360K, and "Embeddings are then fixed." Each producer chooses an item embedding s_i on the unit sphere S^{d-1}. The unit-norm constraint stands in for cost. — [arXiv HTML v2](https://arxiv.org/html/2206.13102v2)
- Exposure is the softmax with temperature τ of ⟨c, s_j⟩. Hardmax (τ→0) gives top-1. The producer's utility is expected exposure. — [arXiv HTML v2](https://arxiv.org/html/2206.13102v2)
- Solution concepts are pure and mixed NE, ε-NE, and local NE (via a Riemannian second-order test). A mixed NE always exists. A pure NE need not exist under either hardmax or softmax. Non-negative versus unconstrained factorization changes whether equilibria exist. — [arXiv HTML v2](https://arxiv.org/html/2206.13102v2); [abstract](https://arxiv.org/abs/2206.13102)
- **Concentration result:** for sufficiently large τ, the profile in which all producers sit at c̄ = E[c]/‖E[c]‖ is an ε-pure NE. High τ (more exploration) pushes creators toward uniform, broadly appealing content. Low τ pushes them toward niche specialization. — [arXiv HTML v2](https://arxiv.org/html/2206.13102v2)
- The paper states its modeling assumption directly: "We assume there is a *fixed* recommender system trained on past data, and a *fixed* population of users". Its limitations section does **not** list retraining feedback. — [arXiv HTML v2](https://arxiv.org/html/2206.13102v2)

**Jagadeesan, Garg, Steinhardt, "Supply-Side Equilibria in Recommender Systems", NeurIPS 2023, arXiv 2206.13489** [V-abs]
- Users and content are D-dimensional vectors. Each user is shown the content with the highest dot product, i.e. top-1. Producers choose a multi-dimensional content vector, are paid per user who is recommended their content, and pay a production cost. — [arXiv abs](https://arxiv.org/abs/2206.13489)
- Main result: with heterogeneous users and multi-dimensional content, producers may **specialize**. A duality argument gives necessary and sufficient conditions for this. Specialization can leave producers with positive equilibrium profit, which means reduced competitiveness. — [arXiv abs](https://arxiv.org/abs/2206.13489)

**Yao, Li, Nekipelov, Wang, Xu, "How Bad is Top-K Recommendation under Competing Content Creators?", ICML 2023, arXiv 2302.01971**
- The paper formalizes competing creators under top-K recommendation. In experiments, user and movie embeddings are trained on MovieLens-1m and the user embeddings serve as the fixed user population. It reports that rewarding creators for user exposure instead of engagement can significantly worsen welfare. — [PMLR PDF](https://proceedings.mlr.press/v202/yao23b/yao23b.pdf) [S]

**Yao et al., "Rethinking Incentives in Recommender Systems: Are Monotone Rewards Always Beneficial?", arXiv 2306.07893**
- The search result exists — [arXiv PDF](https://arxiv.org/pdf/2306.07893); [NSF PAR](https://par.nsf.gov/servlets/purl/10543118). I did not fetch the details. See Gaps.

**Yao, Liao, Liu, Nie, Wang, Xu, Wang, "Unveiling User Satisfaction and Creator Productivity Trade-Offs in Recommendation Platforms", NeurIPS 2024, arXiv 2410.23683** [V-abs via proceedings/search]
- A relevance-driven, low-exploration policy raises short-term user satisfaction but shrinks the long-term variety of the content pool. More aggressive exploration slightly lowers satisfaction but increases content creation volume. The paper proposes an optimizer for exploration strength and frames the model as a pre-deployment audit tool. — [NeurIPS proceedings](https://proceedings.neurips.cc/paper_files/paper/2024/hash/9e2b548fd8d6c555fb79fa34a27592f9-Abstract.html); [arXiv](https://arxiv.org/abs/2410.23683v2)

**Immorlica, Jagadeesan, Lucier, "Clickbait vs. Quality: How Engagement-Based Optimization Shapes the Content Landscape in Online Platforms", arXiv 2401.09804 (2024)** [V-abs]
- Creators choose two things: investment in quality and investment in gaming (clickbait). The platform ranks by engagement. At equilibrium, quality and gaming are positively correlated, which they validate on Twitter data. Average consumed quality can fall when gaming becomes costlier. Engagement-based optimization can give lower user utility than random recommendation, and it is suboptimal in realized engagement compared with quality-based optimization. — [arXiv abs](https://arxiv.org/abs/2401.09804)
- The arXiv page lists no peer-reviewed venue. — [arXiv abs](https://arxiv.org/abs/2401.09804)

**Hu, Jagadeesan, Jordan, Steinhardt, "Incentivizing High-Quality Content in Online Recommender Systems", arXiv 2306.07479 (v3, June 2024)** [V-abs]
- Producers choose quality effort. The platform learns online, using Hedge or EXP3. Today's content affects future recommendations, which creates intertemporal incentives. Under standard learning-rate schedules, these algorithms drive producer effort to approximately zero in the long run. The authors design alternative learning algorithms that induce high effort and high welfare. — [arXiv abs](https://arxiv.org/abs/2306.07479)

**Xu et al. (Tsinghua), "PPA-Game: Characterizing and Learning Competitive Dynamics Among Online Content Creators", arXiv 2403.15524 (KDD 2025 per search)**
- Creators (agents) choose among resources, i.e. topics. Payoffs are shared proportionally according to heterogeneous creator weights. A pure NE is not guaranteed, but prevalent scenarios that ensure one are identified. Dynamics are studied with a multi-player multi-armed bandit framework. — [arXiv](https://arxiv.org/abs/2403.15524); [arXiv HTML v3](https://arxiv.org/html/2403.15524v3) [S for venue]

**Eilat & Rosenfeld, "Performative Recommendation: Diversifying Content via Strategic Incentives", ICML 2023 (PMLR v202), arXiv 2302.04336** [V-abs]
- Creators strategically change their items in response to the learned recommender. The authors add a regularizer that anticipates strategic content changes and penalizes homogeneity, which incentivizes diverse creation instead of re-ranking for diversity. — [arXiv abs](https://arxiv.org/abs/2302.04336); [PMLR PDF](https://proceedings.mlr.press/v202/eilat23a/eilat23a.pdf)

**Wang, Xu, Li, "Lower Bias, Higher Welfare: How Creator Competition Reshapes Bias-Variance Tradeoff in Recommendation Platforms?", arXiv 2511.20289 (KDD 2026 per comments)** [V-abs]
- The platform chooses the regularization strength in **user-feature (representation) estimation**, and creators compete in response. Creator competition shifts the platform's optimal regularization toward weaker regularization (lower bias). Lower bias raises user welfare in strategic settings, supported by synthetic and real benchmark experiments. — [arXiv abs](https://arxiv.org/abs/2511.20289)
- A search summary says that at equilibrium the predicted user embedding coincides with the strategy of at least K creators. — [arXiv HTML](https://arxiv.org/html/2511.20289) [S]

### Inferences
- Hron et al.'s high-τ result already shows a mechanism-driven version of "exposure concentration / homogenization": every creator collapses to c̄. The literature does **not** treat creators imitating a successful style as pathological in itself. It asks which recommender design parameters (temperature, top-K, reward metric, learning rate, regularization) turn that imitation into a welfare loss, a diversity loss, or the absence of an equilibrium. This answers the user's question about whether imitation is just normal behavior. Imitation is normal; the research object is how the design amplifies or dampens it.
- Every core paper treats the user side as an exogenous fixed vector distribution. That assumption is what removes representation-level externalities.

### Gaps
- [M] I did not re-fetch Ben-Porat & Tennenholtz, "A Game-Theoretic Approach to Recommendation Systems with Strategic Content Providers" (NeurIPS 2018, arXiv 1806.00955), or Ben-Porat, Goren, Rosenberg, Tennenholtz, "From Recommendation Systems to Facility Location Games" (AAAI 2019). From memory: fixed users, creators choose a location or topic, Shapley-value-based mediator, stability and welfare guarantees. Verify before citing.
- [M] I did not re-fetch Ben-Porat, Rosenberg, Tennenholtz, "Content Provider Dynamics and Coordination in Recommendation Ecosystems" (NeurIPS 2020), Mladenov et al. (ICML 2020, provider-departure-aware matching), Yao et al. "User Welfare Optimization in Recommender Systems with Competing Content Creators" (arXiv 2404.18319, appeared in a search hit only; [link](https://arxiv.org/pdf/2404.18319)), or Acharya et al. "Producers Equilibria and Dynamics in Engagement-Driven Recommender Systems" (2024).
- I did not verify the venues of Immorlica et al. and Hu et al. The arXiv pages list none.
- I did not verify the exact mechanism for Yao et al. "Rethinking Incentives" (from memory: Backward Rewarding Mechanisms, a potential-game construction). Check before citing.

## Q2. Does any model let one creator's change alter user embeddings or other items' embeddings?

### Takeaway
**I found no model in the core strategic-creator literature in which one creator's content change propagates through a shared learned representation to other items' embeddings or to user embeddings.** That rules out graph propagation (LightGCN-style), joint retraining, and shared codebooks or semantic IDs. Externalities in existing work fall into three types:
- (a) competition for exposure, which is standard;
- (b) intertemporal learning effects, where today's content shifts the platform's future allocation (Hu et al.; Eilat & Rosenfeld);
- (c) **quality spillovers through GenAI reuse** (Ohayon, Taitler, Ben-Porat 2026), which act on quality scalars, not on recommender embeddings.

The closest to "representation as a lever" is Wang, Xu, Li (KDD 2026). There the platform's choice of user-representation regularization interacts with creator competition. Even there, the structure is a platform choice and a creator response, not creator-to-creator representation spillover.

### Cited Findings
- Hron et al. explicitly fix both the recommender and the user population. Embeddings are learned once by PMF/NMF and then frozen. — [arXiv HTML v2](https://arxiv.org/html/2206.13102v2) [V-text]
- Yao et al. (ICML 2023) also train embeddings on MovieLens-1m and use them as a fixed user population. — [PMLR PDF](https://proceedings.mlr.press/v202/yao23b/yao23b.pdf) [S]
- In Hu et al., content produced today affects future recommendations through the platform's online learner (Hedge/EXP3). The externality is intertemporal and allocation-level, not a change in embeddings. — [arXiv abs](https://arxiv.org/abs/2306.07479) [V-abs]
- Eilat & Rosenfeld model recommendation as performative: the learned model shapes creators' content, and the regularizer anticipates their response. The abstract does not say whether one creator's change shifts others' scores via retraining. — [arXiv abs](https://arxiv.org/abs/2302.04336) [V-abs]
- In Wang, Xu, Li, the platform's lever is the regularization strength in user-feature estimation, with creators responding strategically. — [arXiv abs](https://arxiv.org/abs/2511.20289) [V-abs]
- In Ohayon, Taitler, Ben-Porat, "Contests with Spillovers: Incentivizing Content Creation with GenAI" (arXiv 2603.14372, v1 Mar 2026, v3 Jul 2026), creator i's content quality depends on all creators' efforts (positive spillovers via GenAI reuse). The abstract page does not mention recommender representations or embeddings. — [arXiv abs](https://arxiv.org/abs/2603.14372) [V-abs]
- Representation-level coupling **does** appear in the generative-recommendation engineering literature, but without any incentive analysis. Liu et al., "Beyond Semantic IDs: Atomic Creator Tokens for Large-Scale Generative Recommendation" (arXiv 2611.00323, Oct 2026), state that "The creator-to-SID map is many-to-one, so colliding creators must be resolved by a popularity tie-break". This caps creator-level recall and favors already-popular creators. The frozen quantizer also blocks gradients from reaching the creator representation. — [arXiv abs](https://arxiv.org/abs/2611.00323) [V-abs]
- The ACT paper does not analyze creator incentives or strategic behavior. — [arXiv abs](https://arxiv.org/abs/2611.00323) [V-abs]

### Inferences
- In a SID-based generative recommender, creators who share a semantic-ID prefix or collide in the codebook share exposure through the tie-break and through shared token probabilities. If a creator edits content and is re-tokenized, that can change which collision group they enter. It can also change, if the codebook is re-fit, the codes of other creators. This is a concrete representation-level externality that the ACT paper documents empirically but frames purely as an accuracy and popularity-bias problem. No incentive model covers it.
- In graph-propagation recommenders like LightGCN, item embeddings are smoothed over the user–item graph. A creator's change in engagement pattern therefore shifts neighboring users' embeddings, and through them other items' scores. None of the papers found models this. This supports the user's question of whether industry or academia assumes no externality: the theory literature does, implicitly, by fixing user vectors.

### Gaps
- I did not run a full "cited-by" crawl of Hron et al. 2022 or Jagadeesan et al. 2023. A paper on retraining-in-the-loop or MF-with-strategic-items may exist that I missed. Suggested follow-up queries: "strategic items matrix factorization retraining", "performative collaborative filtering", "creator game graph neural network recommender".
- [M] Dean & Morgenstern, "Preference Dynamics Under Personalized Recommendations" (EC 2022), and work on user-preference shift deal with user-side drift, not creator-induced representation spillover. Not re-verified.

## Q3. Work from 2024–2026 on creators facing GenAI, LLM-based ranking, generative recommenders, or semantic IDs: what exactly do they model?

### Takeaway
A fast-growing 2024–2026 cluster exists, mainly from the Technion (Ben-Porat; Tennenholtz/Kurland/Madmon) and Virginia/CMU (Yao, Wang, Xu). It models GenAI in two ways:
- (i) GenAI as a **competitor or content reuser** in a Tullock-style contest;
- (ii) generative search or answer engines that **cite or attribute** publishers, where publishers edit documents to gain citation exposure (game-theoretic GEO).

**None of them model a generative recommender with semantic IDs or tokenization.** None model an LLM recommender's internal item representation as the thing creators optimize against, beyond black-box "exposure under an LLM answer". The adversarial-ML literature (text attacks on LLM recommenders) studies a single manipulator, not equilibrium.

### Cited Findings
- **Yao, Li, Nekipelov, Wang, Xu, "Human vs. Generative AI in Content Creation Competition: Symbiosis or Conflict?"** (arXiv 2402.15467, Feb 2024; the arXiv page lists no venue). The paper uses a Tullock-contest-based competition model between human creators and GenAI. It claims "a stable equilibrium between human and AI-generated content is possible." — [arXiv abs](https://arxiv.org/abs/2402.15467) [V-abs]
- **Keinan & Ben-Porat, "Strategic Content Creation with GenAI: To Share or Not to Share?"** (arXiv 2505.16358, v1 May 2025, v4 Mar 2026). The platform uses GenAI and pays creators from the resulting revenue. Creators choose quality investment and how much content to share with the platform's GenAI. Traffic is allocated by a Tullock contest among creators and the GenAI. The authors claim it is the first game-theoretic model to capture both production and data sharing. — [arXiv](https://arxiv.org/abs/2505.16358v1); [HTML v4](https://arxiv.org/html/2505.16358v4) [S/V-abs]
- **Ohayon, Taitler, Ben-Porat, "Contests with Spillovers: Incentivizing Content Creation with GenAI"** (arXiv 2603.14372, 2026). This is the CCS game. Creators choose effort, and qualities are jointly determined by all efforts (spillovers). Standard contests (winner-takes-all, Tullock) can be unstable. A parametrized family of Provisional Allocation mechanisms guarantees a Pareto-dominant equilibrium. Welfare optimization within the family is hard to approximate in general, and approximation algorithms are given for structured (bounded or tree) spillovers and random instances. — [arXiv abs](https://arxiv.org/abs/2603.14372) [V-abs]
- **Taitler & Ben-Porat, "Braess's Paradox of Generative AI"** (AAAI 2025, arXiv 2409.05506). GenAI weakens the network effect of human Q&A forums, with a Braess-like outcome in which users would be better off without GenAI. The paper gives conditions under which a regulator can make GenAI socially beneficial. A follow-up, "Selective Response Strategies for GenAI" (arXiv 2502.00729, 2025), has GenAI deliberately answer conservatively on emerging topics to sustain human content. — [arXiv](https://arxiv.org/abs/2409.05506); [mlanthology AAAI 2025](https://mlanthology.org/aaai/2025/taitler2025aaai-braess); [arXiv 2502.00729](https://www.arxiv.org/pdf/2502.00729) [S]
- **Dekel, Madmon, Tennenholtz, Kurland, "Learning Dynamics of Strategic Publishers in Generative AI Ecosystems"** (arXiv 2607.25514, 28 Jul 2026, cs.GT/IR/MA). A GenAI search system answers with source attributions, and publishers compete for attribution-based exposure. The authors study better-response dynamics with potential-game tools. Some mechanisms resembling modern systems are unstable. One mechanism is characterized as stable; a search summary says only linear selection functions guarantee convergence [S]. Stability and welfare trade off. The abstract does not specify whether the generator is an LLM or RAG, or the publishers' formal action space. — [arXiv abs](https://arxiv.org/abs/2607.25514) [V-abs]
- **Madmon, Pipano, Reinman, Tennenholtz, "The Search for Stability: Learning Dynamics of Strategic Publishers with Initial Documents"** (arXiv 2305.16695). This is the classic-ranking predecessor. The Probability Ranking Principle and softmax ranking do not guarantee convergence. — [arXiv HTML v6](https://arxiv.org/html/2305.16695v6) [S]
- **Mordo, Dekel, Kordonsky, Madmon, Tennenholtz, Kurland, "Content Promotion as a Strategic Game"** (ICLR 2026 poster). The paper argues for a unified game-theoretic view of publishers facing both traditional search and chat-like systems as a repeated game. It suggests MARL for building competing content-optimization agents. — [ICLR 2026](https://iclr.cc/virtual/2026/poster/10012130); [workshop page](https://agentdesign2026-lang.github.io) [S]
- **Zhang, Wang, Li, "Who Gets Cited? A Game-Theoretic Approach to Generative Engine Optimization"** (arXiv 2612.00972, 1 Dec 2026). Publishers choose presentation edits or supporting material. Nash-GEO searches for profitable publisher edits under the current policy and refines the policy accordingly. If the platform strips presentation edits before generation, those edits give no citation advantage, and with any positive cost no publisher benefits from them. With citation slots full, GEO only redistributes exposure. The policy cuts manipulation's advantage from 4.99% to 0.51% (2.32% with more strategies). — [arXiv abs](https://arxiv.org/abs/2612.00972) [V-abs]
- **Adversarial, non-equilibrium work:** Zhang et al., "Stealthy Attack on Large Language Model based Recommendation" (arXiv 2402.14836, 2024), shows that editing only an item's title at test time can significantly boost its exposure in four LLM-based recommenders. Even inserting words like "best" works. A rewriting defense helps only partially. — [arXiv abs](https://arxiv.org/abs/2402.14836) [S]
- "Stealthy LLM-Driven Data Poisoning Attacks Against Embedding-Based Retrieval-Augmented Recommender Systems" (arXiv 2505.05196, 2025) extends this to RAG recommenders with semantically preserving rewrites. — [arXiv](https://arxiv.org/html/2505.05196v1) [S]
- **Semantic-ID generative recommendation (engineering, no incentives):** in the ACT paper, SID collisions are resolved by popularity, which favors popular creators. A bijective per-creator token removes collisions and gives +19.8 Recall@15 over a matched SID baseline in production. — [arXiv abs](https://arxiv.org/abs/2611.00323) [V-abs]
- An extended search for "strategic content creators generative recommendation semantic ID incentives" returned no paper combining strategic creators with SID or generative recommenders. — [search: Performative Recommendation / ACT / HCGRec hits](https://arxiv.org/abs/2611.00323)

### Inferences
- "GenAI ecosystem" papers (Keinan & Ben-Porat; Ohayon et al.; Yao et al. 2024) are about GenAI **producing** content or **reusing** creators' content. They are not about GenAI **recommending** content. Their spillover is a quality externality, not a representation or tokenization externality.
- GEO and attribution papers (Dekel et al.; Zhang et al.; Mordo et al.) are the closest analogue to "creators facing an LLM ranker". They treat the generator as a black-box selection or citation mechanism, so one publisher's edit affects others only through slot competition.
- The combination "creator edits content → re-tokenization or SID-codebook refresh → other creators' codes or collision groups and users' history encodings change → creators' incentives" appears unclaimed in everything found. This is consistent with the user's planned direction, the incentive design of refresh policies.

### Gaps
- The full texts of Dekel et al. 2026 and Zhang et al. 2026 were not read, so their exact selection functions and action spaces are unverified.
- Coverage of Chinese venues and industry tech reports (e.g., Kuaishou OneRec, Meituan, ByteDance) on creator-side effects of generative recommendation was not searched.
- I did not verify whether Yao et al. 2024 (Human vs GenAI) appeared at ICML 2024 ([M] belief).

## Q4. What platform-side interventions have been proposed, and do any concern representation learning or tokenization rather than exposure allocation?

### Takeaway
Almost all proposed interventions act on **allocation or reward rules**. Examples are exploration temperature or strength, the reward metric (engagement vs. quality vs. exposure), backward or monotone reward mechanisms, learning-algorithm design, provisional allocation contests, the citation-selection function, and stripping presentation edits. Two partial exceptions touch the learning pipeline:
- Eilat & Rosenfeld add a strategic-aware regularizer to the **training objective**.
- Wang, Xu, Li make **user-representation regularization strength** the platform's lever.

**No paper found treats tokenization, semantic-ID codebook design, or embedding-refresh/versioning policy as an incentive-design lever.**

### Cited Findings
- **Temperature and exploration:** high τ induces homogeneous content at c̄, and low τ induces specialization (Hron et al.). — [arXiv HTML v2](https://arxiv.org/html/2206.13102v2) [V-text]
- **Exploration strength:** this trades short-term satisfaction against content-pool variety and creation volume, and can be optimized (Yao et al. NeurIPS 2024). — [NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/9e2b548fd8d6c555fb79fa34a27592f9-Abstract.html) [V-abs]
- **Reward metric:**
  - Rewarding exposure instead of engagement can significantly worsen welfare under top-K (Yao et al. ICML 2023). — [PMLR](https://proceedings.mlr.press/v202/yao23b/yao23b.pdf) [S]
  - Engagement-based ranking is worse than quality-based ranking and can be worse than random (Immorlica et al.). — [arXiv](https://arxiv.org/abs/2401.09804) [V-abs]
- **Learning-algorithm design:** replacing Hedge/EXP3 with incentive-aware learners restores high effort (Hu et al.). — [arXiv](https://arxiv.org/abs/2306.07479) [V-abs]
- **Training-objective regularizer:** anticipates strategic responses to incentivize diversity (Eilat & Rosenfeld, ICML 2023). — [arXiv](https://arxiv.org/abs/2302.04336) [V-abs]
- **User-representation regularization as a policy:** creator competition favors weaker regularization, i.e. lower bias (Wang, Xu, Li, KDD 2026). — [arXiv](https://arxiv.org/abs/2511.20289) [V-abs]
- **Contest design under spillovers:** Provisional Allocation mechanisms (Ohayon et al. 2026). — [arXiv](https://arxiv.org/abs/2603.14372) [V-abs]
- **Selection-mechanism design in GenAI search:**
  - Only certain (linear) selection functions guarantee stable dynamics (Dekel et al. 2026). — [arXiv](https://arxiv.org/abs/2607.25514) [V-abs; "linear" is S]
  - Stripping presentation edits plus policy refinement neutralizes GEO manipulation (Zhang et al. 2026). — [arXiv](https://arxiv.org/abs/2612.00972) [V-abs]
- **GenAI response policy:** selective or conservative answering preserves human contribution (Taitler & Ben-Porat 2025). — [arXiv 2502.00729](https://www.arxiv.org/pdf/2502.00729) [S]
- **Data-sharing and revenue-sharing contracts** with creators (Keinan & Ben-Porat). — [arXiv](https://arxiv.org/abs/2505.16358v1) [S/V-abs]
- **Tokenization choice, studied for accuracy only:** replacing SIDs with atomic per-creator tokens removes popularity tie-breaks (ACT). No incentive analysis. — [arXiv](https://arxiv.org/abs/2611.00323) [V-abs]

### Inferences
- The design space "which embeddings or codes to recompute after a creator edit, which content version user histories reference, and whether to migrate the codebook" is not addressed as a mechanism anywhere in the sources found. The nearest precedents to position against are:
  - Hron et al. (design choices shape equilibria; audit tool);
  - Wang, Xu, Li (a representation-learning hyperparameter as the platform's strategic lever);
  - Eilat & Rosenfeld (the training objective anticipates creator response);
  - ACT (SID collisions create popularity-favoring representation coupling);
  - Ohayon et al. (spillover contests and mechanism design when one creator's effort affects others).
- A plausible publishable contribution would be to replace the "fixed user vectors" assumption with a refresh operator. That operator could be graph propagation, retraining, or SID re-quantization, and it would make creators' utilities depend on others' content through representations. The paper would then characterize how refresh policies change equilibrium concentration. This is an inference, not a finding.

### Gaps
- Industry practice for content-version handling (re-embedding on edit, SID reassignment, codebook versioning) was out of scope here. Another researcher is presumably covering it.
- I did not check whether the RecSys/SIGIR 2025–2026 proceedings contain creator-side analyses of SID collision or popularity bias that frame it as an incentive issue.
