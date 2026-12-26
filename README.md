# Semantic Diversity Metrics

**English** · [繁體中文](README.zh-TW.md)

**What do diversity scores really measure?**

I ran three controlled experiments on three common semantic diversity metrics. Each one changes a single aspect of the data and checks whether the scores follow. The first two went mostly as expected. The third did not: **when some sentences are replaced with copies of others, mean pairwise distance goes up more than a third of the time.**

[![Home page of the interactive site](docs/images/site.png)](https://potato-yen.github.io/semantic-diversity-metrics/)

**[Open the interactive site →](https://potato-yen.github.io/semantic-diversity-metrics/)** Drag data points around and draw from the real experiment results. Nothing to install.

## How to test a score

Every sentence in CLINC150 is labeled with an intent and a domain. For example, "check my balance" is an intent in the "banking" domain. These labels let me build sets of sentences whose diversity is known in advance, then see whether the scores reflect it.

| Metric | What it asks |
|---|---|
| Mean pairwise distance | How far apart are any two sentences, on average? |
| Mean nearest-neighbor distance | How far is each sentence from the one most like it? |
| Vendi Score (q=1) | How many distinct kinds of content is this set worth? |

- **Data**: 22,491 English sentences from [CLINC150](https://github.com/clinc/oos-eval), covering 10 domains and 150 intents.
- **Text representations**: TF-IDF, MiniLM, BGE-base, Qwen3-0.6B, and Qwen3-4B. All distances are cosine distances.
- **Scale**: 300 or 600 sentences per set, with 30 repeats per condition.

## Three experiments

### A · Do scores rise with more intents?

The number of domains stays at 10 while the number of intents grows from 10 to 150.

![Experiment A: change in three metrics as the number of intents grows](docs/images/intents.png)

**Yes.** For all five representations, the average of every metric rises at every step. Mean pairwise distance gains only 2% to 4%, though, while the other two gain about 60% to 103%.

### B · Do scores rise with more domains?

The number of intents stays at 10, spread over 1, 2, 5, or 10 domains.

![Experiment B: change in three metrics as the number of domains grows](docs/images/domains.png)

**It depends on the metric.** Mean pairwise distance and Vendi Score both rise. Mean nearest-neighbor distance shows no consistent direction. It only looks at the most similar sentence, which usually shares the same intent, so the spread of domains may matter little to it.

<sub>Both figures show averages at 600 sentences, relative to the leftmost condition. The metrics use different units, so a larger gain does not make a metric better. The conclusions are the same at 300 sentences.</sub>

### C · Do scores fall when sentences are duplicated?

I replace 10%, 30%, or 50% of the sentences with copies of other sentences from the same intent. The total stays the same but fewer sentences are unique, so the scores should fall.

![Experiment C: how often each metric rose across 900 pairs](docs/images/reversals.png)

**Not always for mean pairwise distance.** It rose in 325 of 900 before/after pairs. Vendi Score rose in 4, and mean nearest-neighbor distance in none.

### Taken together

| | A · More intents | B · More domains | C · Duplicates |
|---|---|---|---|
| Expected response | Rise | Rise | Fall |
| Mean pairwise distance | Rises | Rises | **Often rises instead** |
| Mean nearest-neighbor distance | Rises | No consistent direction | Fell in all 900 uniform-replacement pairs |
| Vendi Score (q=1) | Rises | Rises | Fell in 896 of 900 pairs |

<sub>Column C reports what was observed in experiment C, where each source sentence is copied at most once within its intent. It is not a guarantee for other data or other ways of adding duplicates.</sub>

No single metric can tell you how diverse a dataset is. Decide which kind of diversity you care about before choosing one. [Full results](docs/followup/course.md)

## Follow-up: why does the score go the wrong way?

The surprise in experiment C made me keep digging. Such rises are not new. [Mironov & Prokhorenkova (2025)](https://proceedings.mlr.press/v267/mironov25a.html) gave counterexamples for pairwise distance and Vendi Score, and [Ban et al. (2026)](https://arxiv.org/abs/2610.19570) measured how often single duplications raise several such scores on image embeddings. The follow-up looks at how often it happens under the replacement design of experiment C, and whether that rate can be predicted.

If the sentence that gets replaced was similar to everything else, and the one that gets copied is an outlier, the average distance between sentences can grow even though the data has become more repetitive.

Under random replacement the expected change can be derived exactly, and the score falls on average. But the drop is tiny and often drowned out by the randomness of the replacement itself. A normal approximation estimates the chance of a rise:

```math
P(\Delta>0)\approx\Phi\!\left(-\frac{d}{s}\sqrt{\frac{r}{2n}}\right)
```

Here $n$ is the number of sentences and $r$ is the share replaced with copies. $d$ is the average distance between sentences of the same intent, and $s$ is how much each sentence's average distance to the whole set varies within an intent. With $d$, $s$ and $r$ held fixed, the approximation approaches 50% as $n$ grows. In the data, representations and sizes tested here, the measured rates also rose with $n$. The true rate does not have to follow: there are constructed counterexamples where it stays at $r$ for every $n$. [Derivation, exact definitions and limits](docs/followup/README.md#為什麼平均成對距離會上升)

I then tested it on [WOS](https://doi.org/10.17632/9rw3vkcfy4.6) academic abstracts. Each time, the formula's parameters are estimated from 100 abstracts whose subdomain labels are known, and it predicts how often the score will rise for 600 others. The predictions were made public before the answers were computed. The four neural models are fixed pretrained encoders. The TF-IDF vocabulary and IDF weights were fitted once on all eligible WOS abstracts, without labels and including the 600, so the 100 abstracts are what the parameters are estimated from, not everything TF-IDF has seen.

<img src="docs/images/prediction.png" alt="Predicted and measured share of rises on WOS" width="520">

Each point averages 100 draws. The filled points are the formula, and they fall almost on the diagonal. The hollow points simply reuse the CLINC150 rates, and all of them are too high.

The formula is useful because it needs no simulation and explains where the rises come from, not because it is more accurate. Simulating on the same 100 abstracts and then rescaling to 600 is about as accurate in practice: mean errors of 1.41 and 1.35 percentage points. Without the rescaling, simulation is far off (16.06). The rescaling borrows the formula's square-root relation, so this comparison does not confirm that relation independently. Averaging the measured rates of the other 99 WOS bases, which needs many measurements on the same corpus, was slightly closer (1.16). [Step 3](docs/followup/step3.md)

| Follow-up step | Question |
|---|---|
| [Step 1](docs/followup/step1.md) | Does it still happen with newly drawn sentences? |
| [Step 2](docs/followup/step2.md) | Can the formula predict it on another dataset? |
| [Step 3](docs/followup/step3.md) | Under what conditions does the formula still hold? |
| [Vendi q=2](docs/followup/q2.md) | Does the same formula work for another metric? |

## Reproduce it

You need Python 3.12 and [uv](https://docs.astral.sh/uv/). No GPU is required.

```sh
git clone https://github.com/potato-yen/semantic-diversity-metrics.git
cd semantic-diversity-metrics
uv sync --locked
source .venv/bin/activate

# Rebuild the statistics for A, B, and C from the published scores
python -m diversity.followup.course --verify

# Download CLINC150 and recompute 2,340 TF-IDF scores from the raw text
python -m diversity.followup.course --tfidf-only
```

The first command should end with `Verified 11700 scores and 12 tables from 780 subsets`.

| To reproduce | See |
|---|---|
| New draws, cross-dataset prediction, limits of the formula | [Step 1](docs/followup/step1.md) · [Step 2](docs/followup/step2.md#核對) · [Step 3](docs/followup/step3.md#重現) |
| Encoding with the four neural models on a GPU | [Encoding](docs/followup/full.md) |
| The interactive site on your machine | [dashboard/](dashboard/README.md) |

The detailed documents are written in Traditional Chinese.

## Limits

- Experiments A, B, and C use only CLINC150, and the follow-up adds WOS. Both are in English, and only five text representations were tested.
- Only exact copies were tested, not paraphrases or near-duplicates.
- The formula applies only to uniform random replacement in which each sentence is copied at most once.
- Intent and domain counts are only proxies for semantic diversity, and effects on downstream models were not tested.
- Confidence intervals resample bases drawn from these corpora under a fixed design. They do not cover other corpora, domains or models. The main Step 2 comparison treats the CLINC150 baseline rates as fixed.
- Bases share texts, replacements and models, so counts of pairs or simulated draws are not independent observations. Spearman correlations in A and B use 4 or 5 condition means and describe order only. Cliff's delta compares all 30 × 30 pairs of two conditions.

## Further reading

- [Follow-up overview](docs/followup/README.md): why each step was done, and what can and cannot be concluded
- [Original proposal](docs/proposal.md): motivation and experimental design
- [Raw scores and tables](outputs/followup/)
- [Verification records](docs/followup/verification/): recomputed independently by another AI agent, which is not the same as external replication
- [Earlier version, v1-fp16](https://github.com/potato-yen/semantic-diversity-metrics/tree/v1-fp16): results from before the encoding environment was unified

## References

- Larson et al. (2019). [An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction](https://arxiv.org/abs/1909.02027). The CLINC150 dataset.
- Kowsari et al. (2017). [HDLTex: Hierarchical Deep Learning for Text Classification](https://doi.org/10.1109/ICMLA.2017.0-134). The WOS dataset.
- Friedman & Dieng (2023). [The Vendi Score: A Diversity Evaluation Metric for Machine Learning](https://arxiv.org/abs/2210.02410).
- Mironov & Prokhorenkova (2025). [Measuring Diversity: Axioms and Challenges](https://proceedings.mlr.press/v267/mironov25a.html).
- Su et al. (2026). [Measuring Data Diversity with Embeddings: A Taxonomy and Benchmark for Diversity Measures](https://aclanthology.org/2026.emnlp-main.489/).
- Ban et al. (2026). [Geometric Kernel Diversity: An Axiomatic Diversity Measure in Euclidean Space](https://arxiv.org/abs/2610.19570).

## Generative AI Disclosure

This research was led by a human researcher in deep collaboration with generative AI.

### Researcher contributions

- Proposed the initial research idea and experimental direction.
- Identified the anomaly and its patterns in the experimental results, which set the focus of the follow-up research.
- Led the research direction, the choice among experimental designs, and key research decisions.
- Led the dashboard's information architecture, forms of visualization, and interaction design.

### Generative AI contributions

- **Research design**: helped refine the initial experimental ideas, the controlled variables, and the subsequent validation methods.
- **Literature exploration**: searched, organized, and analyzed related work at scale.
- **Evaluation methods**: helped select statistical methods such as Spearman's rank correlation coefficient and Cliff's delta, defined the reversal rate, and extended the Vendi Score evaluation to q=2 and q=∞.
- **Theoretical exploration**: explored the mathematical mechanisms behind the phenomena identified by the researcher, derived the formulas, and developed explanations.
- **Experimental implementation**: programming, testing, data processing, experiment execution, and statistical computation.
- **Presentation of results**: data reports, research documentation, README writing, and technical implementation of the dashboard.

### Cross-verification and research responsibility

Different generative AI systems were used for cross-review and independent code implementation, in order to check specified experimental results and mathematical derivations. The [verification records](docs/followup/verification/) are publicly available in the research repository. This process is not equivalent to external peer review.

Tools used: GPT (OpenAI), Claude (Anthropic), and Gemini (Google).

The researcher retained final authority over research decisions and takes responsibility for the research methods, the evidence accepted, the conclusions, and the final public content.

---

> **I’m not ashamed of using generative AI. I can defend my research on my own.**
