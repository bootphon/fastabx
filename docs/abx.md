# ABX discriminability

The ABX discriminability task is inspired by match-to-sample tasks used in human psychophysics,
and measures the discriminability between two categories. It is a zero-resource evaluation metric
that does not rely on training an additional probe. It measures what is directly extractable from
the representations. It is dimensionality-agnostic and works with dense or discrete representations.

The task is illustrated in the figure below. It measures how well categories of interest are separated
in the representation space by determining whether tokens from the same category are closer to each
other than to those from a different category.

<figure class="full-width" markdown="span">
  ![Illustration of the ABX discriminability task.](assets/abx_light.svg#only-light){ width="70%" }
  ![Illustration of the ABX discriminability task.](assets/abx_dark.svg#only-dark){ width="70%" }
</figure>

The A, B, and X in the name ABX refer to the methodology. The discriminability of category $A$ from category
$B$ is the probability that a token $x$ of category $A$ is closer to another $a \in A$ than
to a token $b \in B$. For example, to measure the discriminability of the phoneme /a/ from /e/, we construct
$A$ as the set of all the instances of /a/ in our corpus and $B$ as all instances of /e/.

Below is an example of the ABX task where the categories to discriminate are the indices of the underlying
Gaussians. The Gaussians follow $\mathcal{N}(\mathbf{0}, I)$ and $\mathcal{N}(\mathbf{\mu}, I)$.

<figure class="full-width" markdown="span">
  ![ABX task on samples drawn from two Gaussians.](assets/gaussians_light.svg#only-light){ width="100%" }
  ![ABX task on samples drawn from two Gaussians.](assets/gaussians_dark.svg#only-dark){ width="100%" }
</figure>

In this initial formulation, categories have a single attribute: phoneme in our example. However, in many cases,
the input signal is characterized simultaneously by multiple attributes. In speech, for instance, the signal at a
given time window can be characterized both by the underlying phoneme being uttered and by additional factors such as
the surrounding context (previous and following phonemes), and by speaker’s identity. This additional information
can be used to build rich ABX tasks that test the extent to which discriminability remains robust despite variability
induced by one or several other categories.

We can therefore construct an ABX task specified by three conditions, illustrated in the table below.

<div class="table-caption">Example of valid triples for various ABX tasks.</div>

<div class="fruit-table" markdown>

| Task                             |  $a$  |  $b$  |  $x$  |
| -------------------------------- | :---: | :---: | :---: |
| ON fruit                         |  🍎   |  🍋   |  🍏   |
| ON color                         | 🍋‍🟩 |  🍎   |  🍐   |
| ON fruit, BY color               |  🍎   |  🍓   |  🍎   |
| ON fruit, BY color, ACROSS count |  🍏   |  🍐   | 🍏🍏  |

</div>

We say that we measure the ABX discriminability ON the attribute that is identical between the A and X categories,
and that is different for B. We measure BY the attribute that remains the same for A, B and X.
Finally, when an attribute is the same for A and B but different for X, we say that the measure is ACROSS this attribute.
For example, in the standard ABX task that was used in the ZeroSpeech challenges, we measure the ABX discriminability on
phoneme, by context, and by or across speaker, using representations of triphones. With a slight abuse of notations:

- ON: $a = x \neq b$
- BY: $a = b = x$
- ACROSS: $a = b \neq x$

We call "cell" the set of triples $\mathcal{C} = A \times B \times X$. One example of a cell in the standard phoneme
ABX task is the set of all instances of /bag/ and /beg/ spoken by a given speaker. The comparison between tokens is
performed using a distance $d$ on the representations of $a$, $b$ and $x$. The test is successful if the
representations of $a$ and $x$ are closer than the representations of $b$ and $x$. Formally, the ABX discriminability
of a cell is

$$
\mathcal{D}_\mathcal{C} = \frac{1}{|\mathcal{C}|} \sum_{(a, b, x) \in \mathcal{C}} (\mathbf{1}_{d(a, x) < d(b, x)} + \frac{1}{2} \mathbf{1}_{d(a, x) = d(b, x)}).
$$

The overall result can be aggregated in two different ways. `Score.collapse(weighted=True)` weights every
cell by its number of valid triplets. `Score.collapse(levels=...)` instead takes an unweighted mean at each
requested level. The latter balances conditions hierarchically and is what the phoneme ABX task uses: average
first over contexts, then speaker identities, and finally phones. The library reports the **ABX error rate**
$1 - \mathcal{D}$; lower is better and chance level is 0.5.

The distinction between the two aggregation methods is visible below.
Suppose the cell error rates and triplet counts are:

<div class="table-caption">Three example cells.</div>

| Speaker | Context | Error rate | Triplets |
| ------- | ------- | ---------- | -------- |
| s1      | c1      | 0          | 100      |
| s1      | c2      | 1          | 1        |
| s2      | c1      | 1          | 1        |

Hierarchical averaging over context and then speaker gives

$$
\frac{(0 + 1) / 2 + 1}{2} = 0.75.
$$

The triplet-weighted result is instead

$$
\frac{0 \times 100 + 1 \times 1 + 1 \times 1}{100 + 1 + 1} = \frac{2}{102} \simeq 0.0196.
$$

Hierarchical averaging gives each represented condition equal influence, while triplet
weighting gives each triplet equal influence.
