# Performative 推荐、均衡感知推荐与推荐反馈回路（含 AIGC source bias）：供给侧响应调研

调研日期：2026-12-20。核查程度标注说明：
- 【全文核实】：读过论文正文（PDF 文本）。
- 【摘要核实】：只读过 arXiv 摘要页。
- 【检索摘要】：只来自搜索结果的二手摘要，没有打开原文，需要复核。

## 问题 1：关键工作分别提出了什么？（Eilat & Rosenfeld 2023、performative prediction / performative power、推荐生态建模、RecSim NG、Source Echo Chamber、2604.01690 等）

### Takeaway
这条线已经比较成熟。推荐器"预判创作者会改内容"并据此训练（Eilat & Rosenfeld, ICML 2023）、创作者曝光博弈（Hron et al., ICLR 2023 等）、AIGC source bias 在反馈回路中放大（Zhou et al., SIGIR 2025）都有代表作。共同点是：物品（创作者内容）表示要么是外生给定的特征/嵌入，要么推荐器被当作固定的；**没有一篇把"一个物品改内容会经由共享表示（图传播、共享码本/semantic ID）改变其他物品或用户的表示"当作研究对象**。

### Cited Findings
**Eilat & Rosenfeld, "Performative Recommendation: Diversifying Content via Strategic Incentives"（ICML 2023, PMLR 202）【全文核实，前 8 页】**
- 发表在 ICML 2023（PDF 页脚："Proceedings of the 40th International Conference on Machine Learning … PMLR 202, 2023"）。代码公开：github.com/itayeilat/Performative-Recommendation — [arXiv 2302.04336](https://arxiv.org/abs/2302.04336)
- 设定：m 个用户、n 个物品。物品是内容特征向量 x_j（在单位球上），由策略性创作者 j 拥有；系统**学习的是用户向量 u_i**，打分是线性的 f(x;u_i)=u_iᵀx。创作者的效用取决于各自受众的"平均用户"向量 ṽ_j 给出的分数；创作者按 strategic classification 的形式做最优响应 x_j^f = argmax s(x) − c(x_j, x)，代价为二次代价 c = (1/τ)‖x−x′‖² 量级 — [arXiv 2302.04336](https://arxiv.org/abs/2302.04336)
- 把推荐看作 performative prediction（Perdomo et al. 2020）的一个实例，研究**重训练动态**：第 t 轮的模型 f^t 在对 f^{t−1} 做出策略响应后的数据上训练 — [arXiv 2302.04336](https://arxiv.org/abs/2302.04336)
- 方法：在目标函数里加一个可微的多样性正则项（div@k），作用在"预判的策略响应后物品"X^f 上，而不是当前物品上；用 KKT 条件推出最优响应的可微闭式解，再配合可微 learning-to-rank 做端到端优化。目标是在 NDCG 约束下最大化多样性 — [arXiv 2302.04336](https://arxiv.org/abs/2302.04336)
- 与"表示共享外部性"最接近的一句话：各 ṽ_j 不相互独立，用户-物品图 G 的连通结构使各 u_i 相互依赖，导致物品只能相关地一起移动。但这种耦合来自**共享的用户向量**，物品特征本身是外生内容，不是从其他物品学出来的嵌入 — [arXiv 2302.04336](https://arxiv.org/abs/2302.04336)
- 实验只有合成数据和半合成数据（Yelp 餐厅 + 模拟响应）；作者指出忽视策略激励会导致同质化 — [arXiv 2302.04336](https://arxiv.org/abs/2302.04336)

**Hron, Krauth, Jordan, Kilbertus, Dean, "Modeling Content Creator Incentives on Algorithm-Curated Platforms"（ICLR 2023）【检索摘要 + arXiv PDF 标题页】**
- 提出 "exposure game"：推荐器固定（在历史数据上训练）、用户群体固定，创作者选择自己内容的嵌入向量，争夺有限的注意力。覆盖分解模型和（深度）two-tower 架构 — [arXiv 2206.13102](https://arxiv.org/abs/2206.13102)
- 每个 exposure game 至少有一个混合 Nash 均衡，但不一定能达到；用非负分解还是无约束分解这类小的设计选择，会显著改变均衡是否存在及其性质；探索可能激励"统一、广受欢迎"的内容而不是多样内容；作者建议用这类模型做上线前审计 — [arXiv 2206.13102](https://arxiv.org/abs/2206.13102)；[ICLR 2023 poster](https://iclr.cc/virtual/2023/poster/10716)
- 创作者不能直接修改已有物品的嵌入，也看不到用户嵌入 — [arXiv 2206.13102](https://arxiv.org/pdf/2206.13102)

**Performative prediction 与 performative power【检索摘要】**
- Hardt, Jagadeesan, Mendler-Dünner, "Performative Power"（NeurIPS 2022）：把 performative power 定义为算法平台（如内容推荐平台）能在多大程度上因果地"操纵"其参与者；在简单模型中，垄断使 performative power 最大，竞争和外部选项使其降低；建议利用平台展示内容时的不连续性来估计 — [arXiv 2203.17232](https://arxiv.org/abs/2203.17232)；[NeurIPS 2022 PDF](https://proceedings.nips.cc/paper_files/paper/2022/file/90e73f3cf1a6c84c723a2e8b7fb2b2c1-Paper-Conference.pdf)
- 后续工作 Mendler-Dünner, Carovano, Hardt, "An engine not a camera: Measuring performative power of online search"（2024）：用实验测量搜索引擎通过重排结果引导流量的能力 — [arXiv 2405.19073](https://arxiv.org/abs/2405.19073v2)

**Boutilier, Mladenov, Tennenholtz, "Modeling Recommender Ecosystems: Research Challenges at the Intersection of Mechanism Design, Reinforcement Learning and Generative Models"（arXiv 2309.06375, 2023）【摘要核实】**
- 立场/挑战论文，不提供具体系统或模拟器。主张推荐器应显式建模所有参与方（用户、内容提供者、广告主）的激励与行为，以及策略诱导出的相互作用，以改善生态"健康"。所列工具：RL（长期优化）、社会选择（多方效用权衡）、机制设计（考虑策略行为）、行为经济学（用户/提供者建模）、生成式/基础模型（让机制可解释、可落地）— [arXiv 2309.06375](https://arxiv.org/abs/2309.06375)

**Zhou et al., "Source Echo Chamber: Exploring the Escalation of Source Bias in User, Data, and Recommender System Feedback Loop"（arXiv 2405.17998；检索结果称收录于 SIGIR 2025）【摘要核实；会议信息为检索摘要】**
- 主流序列推荐模型会把 AIGC（主要是文本）排得更高，即 source bias。在带"真实模拟器"的反馈回路中，随着用户点击 AIGC、模型在模拟点击上重训，偏好不断升级，进而鼓励更多基于 LLM 的创作、造成流量分配不公；AIGC 主导生态后推荐性能下降。缓解方法：基于 L1-loss 优化的去偏 — [arXiv 2405.17998](https://arxiv.org/abs/2405.17998)
- 注意：该文的"供给侧响应"是 AIGC 占比随回路增加，并不是创作者个体的策略优化模型；所用推荐器是序列推荐，不是生成式 / semantic-ID 推荐 — [arXiv 2405.17998](https://arxiv.org/abs/2405.17998)

**Shi et al.（快手作者团队，含 Fuli Feng）, "Scale over Preference: The Impact of AI-Generated Content on Online Content Ecology"（arXiv 2604.01690, 2026-04；v2 2026-05）【摘要核实】**
- 基于国内一个大型视频平台上千万用户的纵向数据，对比 AIGC 与人类内容（HGC）的创作和消费。发现 "scale-over-preference"：用户明显更偏好 HGC，但 AIGC 创作者靠大量产出获得了与 HGC 相当的互动；平台分发算法调节了这种张力。作者呼吁 AIGC-aware 的分发算法和治理框架 — [arXiv 2604.01690](https://arxiv.org/abs/2604.01690)
- 这是实证观察论文，没有形式化模型，也没有提到生成式推荐器 — [arXiv 2604.01690](https://arxiv.org/abs/2604.01690)

**其他供给侧博弈 / 激励设计工作（相关性高）**
- Ohayon, Taitler, Ben-Porat, "Content Creation with Spillovers: An Incentive Design Approach"（arXiv 2603.14372, 2026-03；v3 2026-07）【摘要核实】：一个创作者的努力可以通过 LLM 的重组/复用提升他人内容的质量，即质量由所有人的努力共同决定，因此存在搭便车；平台基于质量签订合约来最大化社会福利。**这是检索到的唯一明确建模"创作者间外部性"的工作，但外部性的渠道是内容质量的复用，不是推荐器的共享表示；摘要里也没有推荐器模型** — [arXiv 2603.14372](https://arxiv.org/abs/2603.14372)
- Yao, Li, Nekipelov, Wang, Xu, "Human vs. Generative AI in Content Creation Competition: Symbiosis or Conflict?"（ICML 2024）【检索摘要】：在 Tullock contest 基础上推广的竞争模型，区分 GenAI 为外生来源的"exclusive"设定，以及创作者可自选是否用 GenAI 的"inclusive"设定；结论是人类内容与 AI 内容之间可以存在稳定均衡 — [arXiv 2402.15467](https://arxiv.org/abs/2402.15467)；[PMLR](https://proceedings.mlr.press/v235/yao24b.html)
- 后续工作 "How to Strategize Human Content Creation in the Era of GenAI?" 是更微观的模型：大量人类创作者与单个 GenAI 竞争，或把 GenAI 当作工具【检索摘要】— [arXiv 2406.05187](https://arxiv.org/pdf/2406.05187)
- "Producers Equilibria and Dynamics in Engagement-Driven Recommender Systems"（arXiv 2401.16641）【仅标题】— [arXiv 2401.16641](https://arxiv.org/pdf/2401.16641)
- ICML 2025 "Beyond Self-Interest: How Group Strategies Reshape Content Creation in Recommendation Platforms"：创作者之间的策略性合作会改变均衡下的内容分布【检索摘要】— [PDF](https://www.cse.cuhk.edu.hk/~sinnopan/publications/%5BICML25%5DBeyond%20Self-Interest%20How%20Group%20Strategies%20Reshape%20Content%20Creation%20in%20Recommendation%20Platforms.pdf)
- 检索结果还提到 Jagadeesan et al. 2023（无中心推荐器时创作者竞争的福利与 Price of Anarchy，即 supply-side equilibria），以及 Jagadeesan et al. 2024（高质量内容 vs. clickbait 式刷推荐器的权衡）；更早的有 Ben-Porat & Tennenholtz（NeurIPS 2018, "A Game-Theoretic Approach to Recommendation Systems with Strategic Content Providers"）、Raifer et al. 2017、Basat et al.。【检索摘要，未开原文】— [Hron et al. related work（via 搜索结果）](https://arxiv.org/html/2206.13102.pdf)；[Ben-Porat & Tennenholtz NeurIPS 2018](http://papers.neurips.cc/paper/7388-a-game-theoretic-approach-to-recommendation-systems-with-strategic-content-providers.pdf)
- Zhao et al. 2025（arXiv 2510.10511）提出 LoRe：通过信息披露而不是排序算法来影响创作者的创作行为，以提升长期福利【检索摘要】— [arXiv 2510.10511](https://arxiv.org/html/2510.10511v2)

### Inferences
- 这批工作有一个反复出现的建模假设：**物品表示 = 创作者直接选定的向量**（Hron：创作者选嵌入；Eilat：创作者改特征 x_j，系统只学用户向量）。在这种设定下，一个物品改内容不会改变其他物品的表示，只会经由重训用户向量或竞争注意力产生间接影响。用户此前问"业界是不是一般假设没有外部性"——就表示层而言，这个判断基本成立：这些模型没有"表示层外部性"，有的只是"注意力竞争外部性"（零和曝光）。Eilat 提到的"图结构使 u_i 相关"是唯一接近的点，但没有被当作研究对象。
- 在 LightGCN 这类图传播模型中，物品嵌入经由用户聚合其他物品，semantic-ID 模型中多个物品共享码本前缀/码字，这两种情况都会让"改一个物品"在机制上改变邻居物品/用户的表示。已有理论框架没有覆盖这一点，这是可以主张的切入口；但需要另一位调研者确认 GNN / SID 方向是否已有相关工作。
- Eilat & Rosenfeld 的"可微最优响应 + 在预判响应上加正则"是可以直接继承的方法模板；新工作的增量可以是把线性 u_iᵀx 换成"表示依赖于其他物品与用户"的打分函数，此时最优响应不再能逐个物品分解。

### Gaps
- 没有打开 Jagadeesan et al. 2023/2024、Ben-Porat 系列、2401.16641 的原文，相关描述来自检索摘要。
- Source Echo Chamber 的 SIGIR 2025 收录只来自检索结果，未在 ACM DL 上核对。
- 2604.01690 正文里是否有分发算法的具体分析（例如按推荐模型类型分别分析），未核实。

## 问题 2：有没有可以在其上搭建新研究的、带策略性创作者的模拟框架？

### Takeaway
有：RecSim NG（Google, 2021）和 T-RECS（Princeton, 2021）都显式建模内容提供者；2025 年的 CreAgent 用 LLM 智能体模拟创作者，代码公开。但它们都没有内置生成式 / semantic-ID 推荐器，也不关注表示共享。

### Cited Findings
- **RecSim NG**（Mladenov et al., arXiv 2103.08057, 2021）：可扩展、模块化、可微的多智能体推荐模拟器，基于 Edward2/TensorFlow，核心设计与后端无关（可迁移到 JAX/PyTorch）。其生态 demo 中，每个内容提供者有自己的"兴趣向量"，物品围绕它生成；提供者的效用是近期被用户选中的物品数；demo 显示目录逐渐向主流提供者集中，长期损害用户总效用 — [Google Research blog](https://research.google/blog/flexible-scalable-differentiable-simulation-of-recommender-systems-with-recsim-ng/)；[arXiv 2103.08057](https://arxiv.org/abs/2103.08057v1)
- **T-RECS**（Lucherini et al., arXiv 2107.08959）：基于智能体的推荐社会影响模拟工具，支持用户、推荐系统、内容提供者三个层面的动态行为；Python/numpy；作者称 RecLab 是最相似的工具 — [arXiv 2107.08959](https://arxiv.org/pdf/2107.08959)
- **CreAgent**（Ye et al., arXiv 2502.07307, 2025）：基于 LLM 的创作者智能体，包含 profile / memory / belief / creation 四个模块。belief 模块受博弈论启发，刻画创作者对平台的不完全信息；使用 fast-and-slow thinking 框架并用 PPO 微调；与两阶段推荐器以及 RecAgent 用户智能体组成模拟环境，用于评估公平/多样性感知的推荐算法对各方的长期影响；代码 github.com/shawnye2000/CreAgent【检索摘要】— [arXiv 2502.07307（emergentmind 汇总）](https://api.emergentmind.com/papers/2502.07307)；[RecAgent arXiv 2306.02552](https://arxiv.org/pdf/2306.02552)
- Eilat & Rosenfeld 的代码（合成 + Yelp 半合成，可微最优响应）也可以当作轻量实验基座 — [arXiv 2302.04336](https://arxiv.org/abs/2302.04336)
- Source Echo Chamber 提供了"用户—数据—推荐器"回路模拟，但对象是 AIGC 与人类内容的比例，不是创作者的策略优化 — [arXiv 2405.17998](https://arxiv.org/abs/2405.17998)

### Inferences
- 如果研究重点是"刷新策略（哪些向量重算、历史用哪个内容版本、编码是否迁移）如何影响创作者改稿方向"，现有模拟器都缺少"内容版本 / 物品表示刷新"这个环节。比较现实的路线是：参考 Eilat 的最优响应形式，加上 RecSim NG / T-RECS 风格的回路，自己实现一个推荐器（LightGCN 或 SID 生成式），让刷新策略成为可控变量。
- 对 SIGIR/KDD 审稿人来说，CreAgent 可以作为更"真实"的创作者行为补充实验，但 LLM 智能体的行为可信度本身会被质疑。

### Gaps
- 没有找到 SimuLine 的可靠来源（检索未命中），因此不确定它是否存在、是否建模创作者。
- 未检索到 2026 年新的、专门带策略性创作者的开源模拟框架；不能断言不存在。
- CreAgent 的会议收录情况及其推荐器是否可替换为生成式模型，未从原文核实。

## 问题 3：有没有关于曝光集中导致创作者退出 / 参与度下降（供给侧流失）的长期动态研究？

### Takeaway
有，并且是成熟的子方向：Mladenov et al.（ICML 2020，约束匹配）和 Huttenlocher et al.（arXiv 2401.00313，双边退出）都证明了：不考虑提供者存活条件的短视策略会把系统推向低福利、低多样性的均衡。RecSim NG 的 demo 也展示了提供者向主流集中。

### Cited Findings
- Mladenov et al., "Optimizing Long-term Social Welfare in Recommender Systems: A Constrained Matching Approach"（arXiv 2008.00104）：假设提供者的互动量低于阈值就会退出（内容下架）；短视策略常把动态系统推向用户福利低、提供者多样性差的劣均衡；约束匹配方法的目标是达到"由足够多样的存活提供者支撑的最大福利均衡"【检索摘要】— [arXiv 2008.00104](https://arxiv.org/pdf/2008.00104)
- arXiv 2401.00313（检索摘要归于 Huttenlocher et al.；作者归属待核实）：创作者和用户在参与约束得不到满足时都会离开；不考虑创作者退出的、以用户为中心的贪心算法，其总互动可以比"兼顾双边退出的最优算法"差任意多；二手摘要称双边参与约束是计算难度的主要来源【检索摘要】— [arXiv 2401.00313](https://web3.arxiv.org/abs/2401.00313)
- RecSim NG 生态 demo：目录逐渐向主流提供者集中，长期损害用户效用 — [Google Research blog](https://research.google/blog/flexible-scalable-differentiable-simulation-of-recommender-systems-with-recsim-ng/)
- Eilat & Rosenfeld 在引言里把缺乏多样性与长尾供应者受损联系起来，并引用 Mladenov et al. 2020 — [arXiv 2302.04336](https://arxiv.org/abs/2302.04336)
- 2604.01690 的实证：AIGC 靠数量获得与 HGC 相当的互动，说明供给侧构成会随分发规则变化（这是观察性证据，不是关于退出的因果证据）— [arXiv 2604.01690](https://arxiv.org/abs/2604.01690)

### Inferences
- "曝光集中 → 创作者退出"已有理论，新工作若只重复这一点，增量有限。可以主张的新点是：**机制来源不同**。在共享表示（图传播 / SID 码本）下，一个热门物品改稿可能把邻居或同码物品的表示"拉走"，造成非自愿的曝光损失，这是一个此前没被建模的退出诱因。
- 可以直接借用 Mladenov 的"存活阈值"作为退出规则，降低建模负担，也容易被审稿人接受。

### Gaps
- Mladenov 2020 的会议（印象中是 ICML 2020）和 2401.00313 的作者 / 会议未从原文核实。
- 未找到基于真实平台数据、对"曝光集中导致创作者退出"的因果实证研究（2604.01690 最接近，但关注点是 AIGC）。

## 问题 4：这些工作有没有用到生成式 / LLM 推荐器上？有没有涉及"表示共享外部性"（一个物品的内容变化改变用户或其他物品的表示）？

### Takeaway
已有工作开始触及 LLM 推荐的反馈回路（EchoTrace, CIKM 2026）和生成式搜索中的策略性发布者（Dekel et al. 2026-07）。生成式推荐方面有一篇指出 SID 碰撞有利于头部创作者（ACT, 2026-10）。但**没有检索到任何工作研究"创作者策略性改内容 × 生成式 / semantic-ID 推荐器"，也没有工作把"共享表示带来的外部性"作为激励问题来研究**。这是本次调研中最清楚的空白（只是"没检索到"，不等于"不存在"）。

### Cited Findings
- Dekel, Madmon, Tennenholtz, Kurland, "Learning Dynamics of Strategic Publishers in Generative AI Ecosystems"（arXiv 2607.25514, 2026-07）【摘要核实】：在生成式 AI 搜索（生成答案 + 引用）中，发布者通过生成回答及其引用获得曝光；研究 better-response 学习动态，用势博弈分析稳定性；指出实际系统中使用的一些机制不稳定，并给出一个能产生稳定生态的机制；稳定不一定福利最大。对象是 GenAI 搜索，不是推荐器；摘要没有涉及曝光集中，也没有涉及共享模型带来的外部性 — [arXiv 2607.25514](https://arxiv.org/abs/2607.25514)
- Park, Lee, Lee, "EchoTrace: Diagnosing Recursive Risks in LLM-Powered Recommender Systems"（arXiv 2602.07442，收录于 CIKM 2026）【摘要核实】：针对 LLM 的三种角色（数据增强器、画像生成器、推荐模块）给出分阶段诊断框架；在反馈回路中观察到流行度偏差放大、幻觉带来的虚假信号、两极化和自我强化的曝光。摘要中没有建模创作者的策略响应 — [arXiv 2602.07442](https://arxiv.org/abs/2602.07442)
- Liu et al., "Beyond Semantic IDs: Atomic Creator Tokens for Large-Scale Generative Recommendation"（arXiv 2611.00323, 2026-10）【摘要核实】：现有生成式推荐把创作者映射到 SID 时是对冻结嵌入做量化，这一映射是多对一的，碰撞的创作者只能靠流行度 tie-break 区分，这会限制创作者级召回，并偏向已经热门的创作者；冻结的量化器使梯度到不了创作者表示。ACT 给每个创作者一个独立 token，端到端训练（双射，无碰撞），在生产数据上 creator-level Recall@15 提升 19.8 个点（1.84×）。摘要没有讨论创作者激励或改内容 — [arXiv 2611.00323](https://arxiv.org/abs/2611.00323)
- CreGR, "Generate What You Can Trust: Content Credibility in Generative Recommenders"（arXiv 2610.05670）：话题相近的可信内容和不可信内容会被映射到 SID 空间的相邻区域，因此可能推荐不可信内容【检索摘要】— [arXiv 2610.05670](https://arxiv.org/pdf/2610.05670)
- Dai 等人一系列工作，以及 arXiv 2508.17715：神经检索器系统性地偏好 LLM 生成文本，胜过语义等价的人类文本；词项检索器表现不一，机制尚不清楚【检索摘要】— [arXiv 2508.17715](https://arxiv.org/pdf/2508.17715)
- 检索 "generative recommendation semantic ID strategic content creators manipulation" 时，结果都是 SID 设计论文，没有一篇分析创作者如何针对 SID 码或 SID 碰撞调整内容 — [检索结果中的 SID 论文示例：arXiv 2611.40864](https://arxiv.org/pdf/2611.40864)
- Ohayon et al. 2026 研究的是"经由 LLM 复用产生的质量外部性"，不是"经由推荐表示产生的曝光外部性" — [arXiv 2603.14372](https://arxiv.org/abs/2603.14372)
- Hron et al. 的审计会测量策略性物品与周边基线物品嵌入的距离，但检索没有找到直接分析"重训嵌入如何改变其他物品曝光"的工作 — [arXiv 2206.13102](https://arxiv.org/pdf/2206.13102)

### Inferences
- 关于用户问的"生成式推荐好像不太依赖物品间和用户间的连接性？"：SID 式生成式推荐中，物品之间通过**共享码本前缀 / 码字**耦合。ACT 论文的"多对一映射 + 流行度 tie-break"说明这种耦合确实存在，并且已经在实践中造成头部偏向。所以生成式推荐不是"没有物品间连接"，而是把连接从"图上的边"换成了"码本上的共享"。由此推出：一个物品改稿后若重新量化，可能改变它所在码簇的组成，进而影响同码物品的生成概率——这一点属于推论，还没有论文验证。
- 结合上一条和问题 1 的推论：最有区分度的研究问题可以表述为"在共享表示（图传播或 SID 码本）的推荐器下，内容版本刷新策略（重算哪些表示、是否迁移 SID）如何决定创作者的激励，以及能否设计刷新规则，避免最优响应导致曝光集中"。现有文献在这一点上有三个缺口：(a) performative / exposure-game 模型假设物品表示由创作者独立选定；(b) LLM 推荐反馈回路工作（EchoTrace、Source Echo Chamber）不建模创作者策略；(c) 生成式推荐的 SID 工作不建模激励。
- 实验不一定要基于生成式系统：Eilat 式的线性模型 + LightGCN（图传播）就能体现表示共享外部性。生成式 / SID 可以作为第二类共享结构，用来证明机制的一般性，这样也更契合"生成式推荐"的叙事。这一点是判断，不是文献结论。
- 关于"含金量"：在 ICML/NeurIPS 的 performative/strategic learning 社区，"非可分解的最优响应（因共享表示）"是一个可以理论化的点（Eilat 已经指出联合行为带来的复杂性）；在 SIGIR/KDD/WWW 社区，"SID 刷新 / 迁移策略对创作者生态的影响"有工程现实性。两者结合有机会成为一篇较强的会议论文；要发高水平期刊，需要理论结果加真实数据或线上证据。这是判断，不是文献结论。

### Gaps
- 没有找到"创作者策略 × semantic-ID / 生成式推荐"的工作；检索次数有限（约 15 次），不能排除 2026 年下半年有新的 preprint，建议用 "semantic ID refresh/update"、"item tokenization drift"、"codebook re-quantization new items" 等关键词再查一轮。
- 没有找到"GNN / LightGCN 推荐中的策略性创作者"或"图推荐的表示外部性"相关工作（本次检索未专门覆盖，可能由其他调研者负责）。
- 2607.25514 与 2602.07442 的正文是否涉及共享模型的外部性 / 创作者响应，只核实到摘要。
- 内容版本控制（用户历史用哪个版本、SID 是否迁移）在工业界的做法，本次没有检索到一手资料。
