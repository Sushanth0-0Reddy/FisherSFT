---
abstract: |
  Supervised fine-tuning (SFT) is a standard approach to adapting large
  language models (LLMs) to new domains. In this work, we improve the
  statistical efficiency of SFT by selecting an informative subset of
  training examples. Specifically, for a fixed budget of training
  examples, which determines the computational cost of fine-tuning, we
  determine the most informative ones. The key idea in our method is to
  select examples that maximize information gain, measured by the
  Hessian of the log-likelihood of the LLM. We approximate it
  efficiently by linearizing the LLM at the last layer using multinomial
  logistic regression models. Our approach is computationally efficient,
  analyzable, and performs well empirically. We demonstrate this on
  several problems, and back our claims with both quantitative results
  and an LLM evaluation.
bibliography:
- refs.bib
- brano.bib
---

# Introduction

*Large language models (LLMs)* have emerged as general purpose tools
that can match human performance in both zero-shot and few-shot settings
. LLMs are typically trained in three stages : pre-training on a large
corpus of diverse text, supervised fine-tuning in the domain of interest
, and alignment to human preferences . The main challenge in all stages
is the sheer scale of LLMs, which increased by four orders of magnitude
in just four years: from $`117`$ million parameters in GPT-2 (2019) to
$`1.76`$ trillion parameters in GPT-4 (2023).

We focus on *supervised fine-tuning (SFT)* in this work. A standard
approach in SFT is to optimize a *low-rank adapter (LoRA)* . The key
idea in LoRA is to add low-rank matrices to the matrices in the
transformer layers. During fine-tuning, only the low-rank matrices are
adapted. Therefore, the computational cost of LoRA is linear in the rank
of the low-rank matrices, which naturally trades off the computational
cost for the quality of the approximation. The simplicity of LoRA made
it popular in practice and thousands of different adapters have been
trained . We propose a complementary approach that selects a subset of
most informative training examples for fine-tuning. The computational
cost of fine-tuning is linear in the size of the chosen subset.
Therefore, as in LoRA, the number of chosen examples naturally trades
off the computational cost of fine-tuning for quality.

The idea of selecting better training examples for SFT is not new and
has been explored extensively before. Coverage‐based approaches select
sufficiently diverse examples to form coresets . Quality‐based sampling
prioritizes weeding out low‐value or unhelpful examples . In ASK-LLM , a
proxy LLM is prompted with a potential training example and asked
whether the example should be used for training. We review all of these
approaches in detail in
<a href="#sec:related" data-reference-type="ref+label"
data-reference="sec:related">7</a>. The main difference in our work is
that we choose training examples based the log-likelihood of the LLM and
thus take their information value into account.

Without loss of generality, we view training examples in fine-tuning as
sentences, each being a sequence of tokens. We want to select the most
informative $`n`$ sentences, which determines the computational cost of
fine-tuning. We do this based on the SFT objective. Specifically, note
that the last layer of the LLM is a product of next token probabilities.
Each probability is represented by a multinomial logistic regression
model , where the feature vector is the embedding of all previous
tokens. Therefore, the problem of selecting the most informative
sentences for fine-tuning can be viewed as a variant of an optimal
design for multinomial logistic regression, where tokens in a sentence
are chosen jointly based on their information value. We derive an
efficient approximation to the Hessian of the LLM log-likelihood, which
represents how informative a set of sentences is, and then optimize a
lower bound on its log determinant to find the most informative
sentences.

We make the following contributions.

**(1)** We establish a connection between the supervised fine-tuning
objective of LLMs and a product of multinomial logistic regression
models in <a href="#sec:prelim" data-reference-type="ref+label"
data-reference="sec:prelim">2</a>.

**(2)** We propose our method in
<a href="#sec:algo" data-reference-type="ref+label"
data-reference="sec:algo">3</a>. Our main technical contribution is a
computationally-efficient approximation to the log determinant of the
Hessian of the log-likelihood. More specifically, all matrices in this
optimization problem are $`d \times d`$, where $`d`$ is the size of
transformer embeddings, as opposing to $`d L \times d L`$, where $`L`$
is the number of distinct tokens. We solve the optimization problem
greedily , using the monotonicity and submodularity of the objective. At
a high level, our algorithm greedily chooses sentences with tokens that
are jointly most informative. This is in a stark contrast to treating
each sentence as a single data point , which we compare to in
<a href="#sec:experiments" data-reference-type="ref+label"
data-reference="sec:experiments">5</a>.

**(3)** We analyze our method in
<a href="#sec:proof" data-reference-type="ref+label"
data-reference="sec:proof">4</a>. The main result of our analysis is
that the prediction error of our model decreases at rate
$`\tilde{O}(d L / \sqrt{n})`$, where $`n`$ is the number of chosen
sentences. The dependence on $`n`$ is similar to other recent results in
the literature .

**(4)** We evaluate our method empirically in
<a href="#sec:experiments" data-reference-type="ref+label"
data-reference="sec:experiments">5</a>. Our experiments are both
synthetic and on real-world data with GPT models. We observe that our
approach leads to lower prediction errors than the baselines. We also
conduct a qualitative evaluation of learned GPT models by a larger LLM.

# Problem Formulation

We have a dataset of $`N`$ sentences indexed by $`i \in [N]`$. A
sentence $`i`$ consists of $`M_i`$ tokens indexed by $`j \in [M_i]`$.
Let $`y_{i,j}`$ be the $`j`$-th token in sentence $`i`$. Each token
$`y_{i,j} \in [L]`$ belongs to a vocabulary of size $`L`$. We represent
sentence $`i`$ by the sequence of its tokens,
``` math
y_i \;=\; (y_{i,1},\,y_{i,2},\,\dots,\,y_{i,M_i}),
```
and denote the entire dataset by
$`\mathcal{D} = \{\,y_i\}_{i \in [N]}`$. To model the evolution of each
sentence token-by-token, we define a vector
$`\mathbf{x}_{i,j} \in \mathbb{R}^d`$ that captures the relevant
*history* up to the $`j`$-th token in sentence $`i`$. In the simplest
setting, $`\mathbf{x}_{i,j}`$ may be a word embedding of
$`y_{i, j - 1}`$. In a large language model, $`\mathbf{x}_{i,j}`$ could
be the output of the pre-logit layer that encodes contextual information
about tokens $`y_{i,1}, y_{i,2}, \dots, y_{i,j-1}`$.

**Objective:** Our objective is to select an $`n`$ sized subset
$`{\cal S}\subset [N]`$ of sentences from the dataset $`{\cal D}`$ and
subsequently fine-tune a model using this selected set $`{\cal S}`$. For
fine-tuning an LLM we use pre-logit layer embeddings of sentences to
compute this subset $`{\cal S}`$.

We denote the parameter matrix by
$`\Theta_* \in \mathbb{R}^{d \times L}`$. Its $`\ell`$-th column
$`\theta^{*}_{\ell} \in \mathbb{R}^d`$ corresponds to the last-layer LLM
parameters for token $`\ell \in [L]`$, i.e.,
$`\Theta_* = (\theta^{*}_{\ell})_{\ell \in [L]}`$. Under a softmax
model, the probability of observing token $`\ell`$ at position $`(i,j)`$
is given by
``` math
\begin{align}
\label{eq:softmax}
   p\bigl(\ell \,\big\vert\, \mathbf{x}_{i,j};\, \Theta_* \bigr)
   \;=\;
   \frac{\exp\!\Bigl(\theta^{*\top}_{\ell}\,\mathbf{x}_{i,j}\Bigr)}
        {\sum\limits_{k=1}^{L} \exp\!\Bigl(\theta^{*\top}_{k}\,\mathbf{x}_{i,j}\Bigr)},
\end{align}
```
Under such a softmax model, the goal of an autoregressive model is to
learn an estimate of the unknown parameter matrix $`\Theta_*`$ by
minimizing the negative log-likelihood
``` math
\begin{align}
\label{eq:loglik}
    {\cal L}(\Theta) = -\frac{1}{N}\sum_{i \in [N]} \sum_{j = 1}^{M_i} \log p(y_{i,j}|\mathbf{x}_{i,j};\Theta).
\end{align}
```
Our objective is to select an $`n`$ sized subset $`{\cal S}\subset [N]`$
of sentences from the dataset $`{\cal D}`$ and thereafter compute the
*maximum likelihood estimate (MLE)* of the parameter $`\Theta_*`$ on the
subset $`{\cal S}`$, i.e.,
``` math
\begin{gather}
    \min_{\Theta}\;\; {\cal L}_{{\cal S}}(\Theta),\nonumber \\
    \text{where}\, {\cal L}_{{\cal S}}(\Theta) := -\frac{1}{n}\sum_{i \in {\cal S}} \sum_{j = 1}^{M_i} \log p(y_{i, j} \mid \mathbf{x}_{i, j}; \Theta).
  \label{eq:loglik_subset}
\end{gather}
```
When applied to an LLM fine-tuning, we use the linearized model (with
the pre-logit embeddings) only to select the subset $`{\cal S}`$ and
instead of computing an MLE estimate $`\hat{\Theta}`$, we train all the
parameters of the network.

# Algorithm

The *Fisher information matrix* corresponds to the Hessian of the
negative log likelihood with respect to $`\Theta`$ and is given by
``` math
\begin{align}
  \nabla^2 {\cal L}_{\cal S}(\Theta)
  = -\frac{1}{n}\sum_{i \in S} \sum_{j = 1}^{M_i}
  \nabla^2 \log p(y_{i, j} \mid \mathbf{x}_{i, j}; \Theta)\,.
  \label{eq:hessian}
\end{align}
```
The Hessian $`\nabla^2 {\cal L}_{\cal S}(\Theta)`$ can be used to derive
the covariance matrix of the MLE of $`{\cal L}_{\cal S}(\Theta)`$.
Therefore, it can be used for both uncertainty quantification and
information gathering. Specifically, a high-probability confidence
interval on model parameters $`\Theta_*`$ can be typically derived using
$`\nabla^2 {\cal L}_{\cal S}(\Theta_*)`$ . In this work, we optimize
$`\nabla^2 {\cal L}_{\cal S}(\Theta_*)`$ by maximizing all of its
eigenvalues with respect to $`{\cal S}`$, which can be tractably
approached as $`\log\det(\nabla^2 {\cal L}_{\cal S}(\Theta_*))`$
maximization.

This problem is hard for three reasons. First,
$`\nabla^2 {\cal L}_{{\cal S}}(\Theta_*)`$ is a $`d L \times d L`$ times
matrix. Therefore, for practical values of $`d \approx 1000`$ and
$`L > 100\,000`$, it is computationally costly to optimize it. Second,
the exact maximization is impossible because $`\Theta_*`$ is unknown. To
address these two challenges, we derive a lower bound on
$`\log\det(\nabla^2 {\cal L}_{{\cal S}}(\Theta))`$ that only involves
$`d \times d`$ matrices and is $`\Theta`$-independent. We present the
lower bound in the following lemma.

<div class="algorithm">

<div class="algorithmic">

**Input:** Sentences
$`\{\mathbf{x}_i = (\mathbf{x}_{i, j})_{j = 1}^{N_i}\}_{i = 1}^{N}`$
Design matrix $`V \gets I_d`$ Selected sentences
$`{\cal S}\gets \emptyset`$ $`\displaystyle
      k \gets \mathop{\mathrm{argmax}}_{i \in [N] \setminus {\cal S}} \,
      \log\det\left(V + \sum_{j = 1}^{M_i} \mathbf{x}_{i, j} \mathbf{x}_{i, j}^\top\right)`$
$`{\cal S}\gets {\cal S}+ \{k\}`$ $`\displaystyle
      V \gets V + \sum_{j = 1}^{M_k} \mathbf{x}_{k, j} \mathbf{x}_{k, j}^\top`$
**Output:** $`{\cal S}`$

</div>

</div>

<div id="lemma:log-det-lower-bound" class="lemma">

**Lemma 1**. *Consider the loss function described in
<a href="#eq:loglik_subset" data-reference-type="eqref"
data-reference="eq:loglik_subset">[eq:loglik_subset]</a>. Then the
Hessian of the loss is given by
``` math
\begin{align*}
  \nabla^2 {\cal L}_{{\cal S}}(\Theta) &= \frac{1}{n} \sum_{i \in {\cal S}} \sum_{j = 1}^{M_i} \Big[\mathbf{diag}(p(y_{i,j}| \mathbf{x}_{i,j};\Theta)) \\
  & - p(y_{i,j}| \mathbf{x}_{i,j};\Theta)p(y_{i,j}| \mathbf{x}_{i,j};\Theta)^\top \Big] \otimes \mathbf{x}_{i,j}\mathbf{x}_{i,j}^\top,
\end{align*}
```
where $`\otimes`$ is the tensor product. Moreover, if
``` math
\begin{align*}
  \mathbf{diag}(p(y_{i,j}| \mathbf{x}_{i,j};\Theta)) - p(y_{i,j}| \mathbf{x}_{i,j};\Theta)p(y_{i,j}| \mathbf{x}_{i,j};\Theta)^\top \!\! \succeq \! \gamma
\end{align*}
```
holds for some $`\gamma > 0`$, then
``` math
\begin{align*}
  \log\det (\nabla^2{\cal L}_{{\cal S}}(\Theta)) \geq d\log\det \Big(\frac{\gamma}{n} \sum_{i \in S} \sum_{j = 1}^{M_i} \mathbf{x}_{i,j}\mathbf{x}_{i,j}^\top\Big)\,.
\end{align*}
```*

</div>

<div class="proof">

*Proof.* The lemma is proved in
<a href="#sec:log-det-lower-bound proof" data-reference-type="ref+label"
data-reference="sec:log-det-lower-bound proof">3.3</a>. ◻

</div>

Therefore, instead of maximizing
$`\log\det(\nabla^2 {\cal L}_{{\cal S}}(\Theta))`$, we can maximize
$`\log \det(\sum_{i \in {\cal S}} \sum_{j = 1}^{M_i} \mathbf{x}_{i,j} \mathbf{x}_{i,j}^\top)`$.
The last challenge is that we have a combinatorial optimization problem,
choose a subset of $`n`$ sentences out of $`N`$. Since $`\log\det`$ is a
monotone submodular function, we solve this problem greedily .

## Greedy Optimal Design

Our greedy algorithm is presented in
<a href="#alg:Greedy-OD" data-reference-type="ref+label"
data-reference="alg:Greedy-OD">[alg:Greedy-OD]</a>. We refer to the
optimized Hessian as a *design matrix*, because the matrix is used to
design the set of chosen sentences. The design matrix is initialized at
$`V = I_d`$ (line 2) and the subset of selected sentences is initialized
at $`{\cal S}= \emptyset`$ (line 3). In each step $`t \in [n]`$, the
algorithm selects the sentence, from the remaining sentences
$`[N] \setminus {\cal S}`$, that maximizes $`\log\det`$ of the design
matrix of the previously chosen sentences (line 5). This sentence has
the highest information gain. Intuitively, it contains the most diverse
embeddings $`\mathbf{x}_{i,j}^\top`$ since $`\log\det(V)`$ can be viewed
as the logarithm of the volume of an ellipsoid represented by $`V`$, and
this is maximized when the lengths of all its axes increase equally.
After the sentence is chosen, it is added to the current subset of
sentences $`{\cal S}`$ (line 6) and
$`\sum_{j=1}^{M_i} \mathbf{x}_{k,j} \mathbf{x}_{k,j}^\top`$ is added to
the design matrix $`V`$ (line 7).

Note that <a href="#alg:Greedy-OD" data-reference-type="ref+label"
data-reference="alg:Greedy-OD">[alg:Greedy-OD]</a> selects one sentence
at a time and each such iteration involves computing $`\log\det`$ of all
remaining sentences (line 5). Such an implementation is clearly
impractical. In
<a href="#sec:fast greedy" data-reference-type="ref+label"
data-reference="sec:fast greedy">3.2</a>, we present a computationally
faster algorithm that takes advantage of the submodularity of
$`\log \det`$ and parallelism to produce the same subset of sentences as
in <a href="#alg:Greedy-OD" data-reference-type="ref+label"
data-reference="alg:Greedy-OD">[alg:Greedy-OD]</a>.

We are concerned with two variants of
<a href="#alg:Greedy-OD" data-reference-type="ref+label"
data-reference="alg:Greedy-OD">[alg:Greedy-OD]</a> in this work. In
<a href="#sec:proof" data-reference-type="ref+label"
data-reference="sec:proof">4</a>, we analyze it in the idealized setting
where the pre-logit layer of the LLM is treated as a fixed feature
vector. After <a href="#alg:Greedy-OD" data-reference-type="ref+label"
data-reference="alg:Greedy-OD">[alg:Greedy-OD]</a> collects $`n`$
samples, we use maximum likelihood estimation to compute the estimated
model parameters
``` math
\begin{align}
  \hat{\Theta}
  = \mathop{\mathrm{argmin}}_{\Theta} {\cal L}_{\cal S}(\Theta)\,,
  \label{eq:theta_hat}
\end{align}
```
where $`{\cal L}_{{\cal S}}(\Theta)`$ is defined in
<a href="#eq:loglik_subset" data-reference-type="eqref"
data-reference="eq:loglik_subset">[eq:loglik_subset]</a>. We argue that
$`\hat{\Theta}`$ approaches $`\Theta_*`$ as the sample size $`n`$
increases.

When applied to LLMs,
<a href="#alg:Greedy-OD" data-reference-type="ref+label"
data-reference="alg:Greedy-OD">[alg:Greedy-OD]</a> collects $`n`$
sentences that are used to fine-tune an actual LLM. The embedding of the
$`j`$-th token in sentence $`i`$ is the output of the pre-logit layer of
the LLM, denoted by $`\mathbf{x}_{i, j}`$.

## Fast Greedy Optimal Design

<div class="algorithm">

<div class="algorithmic">

**Input:** Sentences
$`\{\mathbf{x}_i = (\mathbf{x}_{i, j})_{j = 1}^{N_i}\}_{i = 1}^{N}`$,
batch size $`B`$ Design matrix $`V \gets I_d`$ Selected sentences
$`{\cal S}\gets \emptyset`$ Cached information gains
$`g \gets \infty_N`$ $`g_{\max} \gets 0`$
$`{\cal B}\gets \{(b - 1) B + 1, \dots, b B\}`$ $`\displaystyle
            g_i \gets \log\det\left(V +
            \sum_{j = 1}^{M_i} \mathbf{x}_{i, j} \mathbf{x}_{i, j}^\top\right) -`$
$`\hspace{1.16in} \log\det(V)`$
$`g_{\max} \gets \max \, \{g_i\}_{i \in {\cal B}} + \{g_{\max}\}`$
$`k \gets \mathop{\mathrm{argmax}}_{i \in [N] \setminus {\cal S}} g_i`$
$`{\cal S}\gets {\cal S}+ \{k\}`$ $`\displaystyle
      V \gets V + \sum_{j = 1}^{M_k} \mathbf{x}_{k, j} \mathbf{x}_{k, j}^\top`$
**Output:** $`{\cal S}`$

</div>

</div>

Now we present a more computationally-efficient variant of
<a href="#alg:Greedy-OD" data-reference-type="ref+label"
data-reference="alg:Greedy-OD">[alg:Greedy-OD]</a> that exploits the
submodularity of $`\log\det`$ and parallelism
(<a href="#alg:Greedy-OD-fast" data-reference-type="ref+label"
data-reference="alg:Greedy-OD-fast">[alg:Greedy-OD-fast]</a>). Simply
put, we implement line 5 in
<a href="#alg:Greedy-OD" data-reference-type="ref+label"
data-reference="alg:Greedy-OD">[alg:Greedy-OD]</a> more efficiently,
which is correspond to line 13 in
<a href="#alg:Greedy-OD-fast" data-reference-type="ref+label"
data-reference="alg:Greedy-OD-fast">[alg:Greedy-OD-fast]</a>.

The key idea is to cache information gains, where $`g_i`$ is the cached
information gain for sentence $`i \in [N]`$. The gains are initialized
as $`g_i \gets \infty`$ (line 4), updated in line 11, and we act
greedily with respect to them in line 13. If the gains were always
updated, note that line 13 is equivalent to line 5 in
<a href="#alg:Greedy-OD" data-reference-type="ref+label"
data-reference="alg:Greedy-OD">[alg:Greedy-OD]</a>, because the matrix
$`V`$ is a constant in step $`t`$.

The key insight to efficient updates is that $`\log\det`$ is monotone
and submodular. Therefore, the gains cannot increase as $`V`$ is updated
and thus do not have to be recomputed when they are smaller than the
highest tracked gain $`g_{\max}`$ at any step $`t \in [n]`$. We exploit
this in line 10 and update $`g_{\max}`$ in line 12. Finally, we update
$`g_i`$ in batches of size $`B`$ (line 9). This can be done in parallel
and results in an additional $`O(B)`$ speedup. We use this
implementation in our experiments and refer to it as
$`\color{Green}\tt FisherSFT`$.

## Proof of <a href="#lemma:log-det-lower-bound" data-reference-type="ref+label"
data-reference="lemma:log-det-lower-bound">1</a>

In Section <a href="#sec:grad_Hessian" data-reference-type="ref"
data-reference="sec:grad_Hessian">[sec:grad_Hessian]</a>
<a href="#prop:grad_hessian" data-reference-type="ref+label"
data-reference="prop:grad_hessian">5</a> we show that
``` math
\begin{align*}
    \nabla^2 {\cal L}_{{\cal S}}(\Theta) &= \frac{1}{n} \sum_{i \in {\cal S}} \sum_{j = 1}^{M_i} \Big(\mathbf{diag}(p(y_{i,j}| \mathbf{x}_{i,j};\Theta)) \\
    & - p(y_{i,j}| \mathbf{x}_{i,j};\Theta)p(y_{i,j}| \mathbf{x}_{i,j};\Theta)^\top \Big) \otimes \mathbf{x}_{i,j}\mathbf{x}_{i,j}^\top
\end{align*}
```
Now suppose for some $`\gamma > 0`$,
$`\mathbf{diag}(p(y_{i,j}| \mathbf{x}_{i,j};\Theta)) - p(y_{i,j}| \mathbf{x}_{i,j};\Theta)p(y_{i,j}| \mathbf{x}_{i,j};\Theta)^\top \!\succeq \!\gamma`$.
Then
``` math
\begin{align*}
    \nabla^2 {\cal L}_{{\cal S}}(\Theta) &\succeq \frac{1}{n} \sum_{i \in {\cal S}} \sum_{j = 1}^{M_i} \gamma I_L \otimes \mathbf{x}_{i,j}\mathbf{x}_{i,j}^\top
\end{align*}
```
where $`I_{L}`$ is the $`L`$ dimensional identity matrix. Therefore we
have
``` math
\det(\nabla^2{\cal L}_{{\cal S}}(\Theta)) \geq  \det \Big(I_{L} \otimes \frac{\gamma}{n} \sum_{i \in S} \sum_{j = 1}^{M_i} \mathbf{x}_{i,j}\mathbf{x}_{i,j}^\top\Big)
```
Now using the fact that for $`A \in \mathbb{R}^{p\times p}`$ and
$`B \in \mathbb{R}^{q\times q}`$,
$`\det(A \otimes B) = \det(A)^p \det(B)^q`$ (See Proposition 7.1.11. in
) we have
``` math
\begin{align*}
        \det (\nabla^2{\cal L}_{{\cal S}}(\Theta)) &\geq \det(I_L)^L\det \Big(\frac{\gamma}{n} \sum_{i \in S} \sum_{j = 1}^{M_i} \mathbf{x}_{i,j}\mathbf{x}_{i,j}^\top\Big)^d \\
        &\geq  \det \Big(\frac{\gamma}{n} \sum_{i \in S} \sum_{j = 1}^{M_i} \mathbf{x}_{i,j}\mathbf{x}_{i,j}^\top\Big)^d
\end{align*}
```
Finally
``` math
\begin{align*}
        \log \det (\nabla^2{\cal L}_{{\cal S}}(\Theta)) \geq d \log \det \Big(\frac{\gamma}{n} \sum_{i \in S} \sum_{j = 1}^{M_i} \mathbf{x}_{i,j}\mathbf{x}_{i,j}^\top\Big),
\end{align*}
```
completes the proof.

# Error Bound

Our main <a href="#thm:main_error_bound" data-reference-type="ref+label"
data-reference="thm:main_error_bound">4</a> provides a
$`O(1 / \sqrt{n})`$ bound on the *maximum prediction error* of the
estimated parameter $`\hat{\Theta}`$ constructed using the samples
generated by <a href="#alg:Greedy-OD" data-reference-type="ref+label"
data-reference="alg:Greedy-OD">[alg:Greedy-OD]</a>. The *maximum
prediction error* is given by the following expression
``` math
\begin{align*}
    \max_{i \in [N]} \sum_{j=1}^{M_i} \|\Theta_*^\top\mathbf{x}_{i,j} - \hat{\Theta}^\top\mathbf{x}_{i,j}\|_2.
\end{align*}
```
Note that the *maximum prediction error* measures $`\|\cdot\|_2`$, i.e.,
it is the sum of prediction errors over the whole vocabulary, at the
$`j`$-th token in sentence $`i`$, and therefore captures the error
across all the $`L`$ words. We make the following assumption on the
feature vectors and the unknown parameters.

<div id="asmp:feature" class="assumption">

**Assumption 2**. Assume that $`\forall i\in [N], j \in [M_i],`$
$`\|\mathbf{x}_{i,j}\| \leq 1`$. Further we assume that the true model
parameter $`\Theta_*`$ satisfies $`\Theta_* \in {\cal B}`$ where
``` math
\begin{align*}
        {\cal B}:= \{\Theta = (\theta_\ell)_{\ell \in [L]}: \theta_{\ell} \in \mathbb{R}^{d}, \|\theta_{\ell}\|_{2} \leq 1, \Theta \mathbbm{1} = 0\}
\end{align*}
```

</div>

Further we make a diversity assumption on our dataset. Given any
arbitrary subset $`{\cal S}\subseteq {\cal D}`$, we define
``` math
\begin{align}
  {\bar{\Sigma}}_{\cal S}
  &= \sigma_0 \bm{I_d} + \sum_{i \in {\cal S}} \sum_{j = 1}^{M_i} \mathbf{x}_{i,j} \mathbf{x}_{i,j}^\top\;,
  \label{eq:Xi_S}
\end{align}
```

<div id="ass:diverse-feature-vectors" class="assumption">

**Assumption 3**. There exists a constant $`\kappa \geq 1`$ such that
``` math
\begin{align*}
\log\det(I_d &+ \sum_{j=1}^{M_i} \Sigma_{t-1}^{-1/2} x_{i,j}x_{i,j}^\top \Sigma_{t-1}^{-1/2}) \\
& \leq \kappa \log\det(I_d + \sum_{j=1}^{M_{I_t}} \Sigma_{t-1}^{-1/2} x_{I_t,j}x_{I_t,j}^\top \Sigma_{t-1}^{-1/2})
\end{align*}
```
holds for any $`i \in \mathcal{S}_{t-1}`$ and $`t \in [n]`$.

</div>

<div id="thm:main_error_bound" class="theorem">

**Theorem 4**. *Suppose
<a href="#asmp:feature" data-reference-type="ref+label"
data-reference="asmp:feature">2</a> and
<a href="#ass:diverse-feature-vectors" data-reference-type="ref+label"
data-reference="ass:diverse-feature-vectors">3</a> hold. Then for any
$`\delta>0`$, under the softmax model in
<a href="#eq:softmax" data-reference-type="eqref"
data-reference="eq:softmax">[eq:softmax]</a>, with probability
$`1-\delta`$, the maximum prediction error of $`\hat{\Theta}`$ can be
bounded as follows:
``` math
\begin{align*}
    &\max_{i\in [N]} \sum_{j=1}^{M_i} \|\Theta_*^\top\mathbf{x}_{i,j} - \hat{\Theta}^\top\mathbf{x}_{i,j}\|_2 \\
    &\leq C M e^2 L \sqrt{\frac{\sigma_0^{-2} \log\left(1 + \frac{\sigma_0^{-2} n M}{d}\right)}
  {\log(1 + \sigma_0^{-2})}} \sqrt{\frac{d\kappa(d + \log (L/\delta))}{n}}\,.
\end{align*}
```
where $`C>0`$ is some global constant.*

</div>

## Proof Sketch

Suppose $`{\cal S}`$ be the subset of $`n`$ sentences produced by
$`\color{Green}\tt TokenOD`$. With
$`\hat{\Theta} = (\hat{\theta}_{\ell})_{\ell \in [L]}`$ and
$`{\Theta_*} = ({\theta}_{\ell}^*)_{\ell \in [L]}`$ we can decompose the
error as follows:
``` math
\begin{align}
    \max_{i \in [N]} & \sum_{j=1}^{M_i} \|\hat{\Theta}^\top \mathbf{x}_{i,j} - \Theta_*^\top \mathbf{x}_{i,j}\|_2 \\
    &\leq \max_{i \in [N]} \sum_{j=1}^{M_i} \sum_{\ell \in [L]} |(\hat{\theta}_{\ell} - \theta_{\ell}^{*})^{\top} \mathbf{x}_{i,j}| \nonumber \\
    &
    \leq \max_{i \in [N]} \sum_{j=1}^{M_i} \sum_{\ell \in [L]} \|\hat{\theta}_{\ell} - \theta_{\ell}^{*}\|_{\bar{\Sigma}_{{\cal S}}} \|\mathbf{x}_{i,j}\|_{\bar{\Sigma}_{{\cal S}}^{-1}} \\
    & \leq \underbrace{\Big( \sum_{\ell \in [L]} \|\hat{\theta}_{\ell} - \theta_{\ell}^{*}\|_{\bar{\Sigma}_{{\cal S}}} \Big)}_{\text{I}}\;\underbrace{\max_{i \in [N]} \sum_{j=1}^{M_i} \|\mathbf{x}_{i,j}\|_{\bar{\Sigma}_{{\cal S}}^{-1}}}_{\text{II}}
    \label{eq:errorDecomposition}
\end{align}
```
where
$`\displaystyle \bar{\Sigma}_{{\cal S}} = \sigma_0^2 \bm{I} + \sum_{i \in {\cal S}} \sum_{j = 1}^{M_i} \mathbf{x}_{i,j}\mathbf{x}_{i,j}^\top`$.
Term I corresponds to the error between the true parameter
$`{\Theta_{*}}`$ and the MLE estimate $`\hat{\Theta}`$ while term II
measures the maximum curvature of $`\bar{\Sigma}_{{\cal S}}`$.

Let us first consider term II. Under
<a href="#ass:diverse-feature-vectors" data-reference-type="ref+label"
data-reference="ass:diverse-feature-vectors">3</a> we show that term II
is bounded as follows.

<div class="restatable">

lemmacurvatureProp Suppose
<a href="#ass:diverse-feature-vectors" data-reference-type="ref+label"
data-reference="ass:diverse-feature-vectors">3</a> holds and
$`{\cal S}`$ be the subset of sentences produced by
Algorithm <a href="#alg:Greedy-OD" data-reference-type="ref"
data-reference="alg:Greedy-OD">[alg:Greedy-OD]</a>,
$`\displaystyle \bar{\Sigma}_{{\cal S}} = \sum_{i \in {\cal S}} \sum_{j = 1}^{M_i} \mathbf{x}_{i,j}\mathbf{x}_{i,j}^\top`$
is the covariance matrix constructed using the samples in $`{\cal S}`$
and $`M = \max_{i \in [N]} M_i`$. Then
``` math
\begin{align}
        \label{eq:curvature}
            \max_{i \in [N]} \sum_{j=1}^{M_i} \|{\mathbf{x}}_{i,j}\|^{2}_{\bar{\Sigma}_{{\cal S}}^{-1}} \leq \frac{\sigma_0^{-2} \log\left(1 + \frac{\sigma_0^{-2} n M}{d}\right)}
  {\log(1 + \sigma_0^{-2})} \frac{\kappa d M}{n}.
\end{align}
```
<span id="prop:curvatureLemma" label="prop:curvatureLemma"></span>

</div>

Next we need to control term I in
<a href="#eq:errorDecomposition" data-reference-type="eqref"
data-reference="eq:errorDecomposition">[eq:errorDecomposition]</a>. To
do this we relate term I to the difference between the loss and its
first order approximation as below
``` math
\begin{align}
     {\cal L}_{{\cal S}}(\hat{\Theta}) &- {\cal L}_{{\cal S}}(\Theta^*) - \langle \nabla {\cal L}_{{\cal S}}(\Theta_*), \hat{\Theta} - \Theta^* \rangle \nonumber \\
     & \overset{(a)}{\leq} - \langle \nabla {\cal L}_{{\cal S}}(\Theta_*), \hat{\Theta} - \Theta^* \rangle \nonumber \\
     &= - \sum_{\ell = 1}^{L}  \nabla_{\ell} {\cal L}_{{\cal S}}(\Theta_*)^\top (\hat{\theta}_{\ell} - \theta_{\ell}^{*}) \nonumber\\
     &\overset{(b)}{\leq} \sum_{\ell = 1}^{L}  \big\|\nabla_{\ell} {\cal L}_{{\cal S}}(\Theta_*)\big\|_{\bar{\Sigma}_{{\cal S}}^{-1}} \|\hat{\theta}_{\ell} - \theta_{\ell}^{*}\|_{\bar{\Sigma}_{{\cal S}}}
     \label{eq:loss_upperbound}
\end{align}
```
where the dot product between matrices $`A`$ and $`B`$ is defined as
$`\langle A, B \rangle = \sum_{i,j} A_{i,j} B_{i,j}`$. Inequality
$`(a)`$ follows from
$`{\cal L}_{{\cal S}}(\hat{\Theta}) \leq {\cal L}_{{\cal S}}({\Theta}^*)`$
and $`(b)`$ follows from Cauchy Schwarz inequality. Next we lower bound
$`{\cal L}_{{\cal S}}(\hat{\Theta}) - {\cal L}_{{\cal S}}(\Theta^*) - \langle \nabla {\cal L}_{{\cal S}}(\Theta_*), \hat{\Theta} - \Theta^* \rangle`$
by showing that the loss is strongly convex at $`\Theta^*`$ in the
following lemma.

<div class="restatable">

lemmastronglyConvexLemma Suppose
<a href="#asmp:feature" data-reference-type="ref+label"
data-reference="asmp:feature">2</a> holds and $`\hat{\Theta}`$ be the
MLE solution as in <a href="#eq:theta_hat" data-reference-type="eqref"
data-reference="eq:theta_hat">[eq:theta_hat]</a> such that
$`\hat{\Theta} \in {\cal B}`$. Then, there exists some $`\alpha < 1`$
such that
``` math
\begin{align*}
            {\cal L}_{{\cal S}}(\hat{\Theta}) &- {\cal L}_{{\cal S}}(\Theta^*) - \langle \nabla {\cal L}_{{\cal S}}(\Theta_*), \hat{\Theta} - \Theta^* \rangle \\
            & \geq \frac{e^{-2\alpha}}{L}\bigg(\sum_{\ell} \|\hat{\theta}_{\ell} - \theta^*_{\ell}\|_{\bar{\Sigma}_{{\cal S}}}\bigg)^2.
\end{align*}
```
<span id="lemma:stronglyConvexityLemma"
label="lemma:stronglyConvexityLemma"></span>

</div>

Using
Lemma <a href="#lemma:stronglyConvexityLemma" data-reference-type="ref"
data-reference="lemma:stronglyConvexityLemma">[lemma:stronglyConvexityLemma]</a>
and <a href="#eq:loss_upperbound" data-reference-type="eqref"
data-reference="eq:loss_upperbound">[eq:loss_upperbound]</a> we have
``` math
\begin{align*}
    \frac{e^{-2\alpha}}{L} & \bigg(\sum_{\ell} \|\hat{\theta}_{\ell} - \theta^*_{\ell}\|_{\bar{\Sigma}_{{\cal S}}}\bigg)^2  \leq \sum_{\ell = 1}^{L}  \big\|\nabla_{\ell} {\cal L}_{{\cal S}}(\Theta_*)\big\|_{\bar{\Sigma}_{{\cal S}}^{-1}} \|\hat{\theta}_{\ell} - \theta^*_{\ell}\|_{\bar{\Sigma}_{{\cal S}}}\\
    &\leq \sup_{\ell \in [L]} \big\|\nabla_{\ell} {\cal L}_{{\cal S}}(\Theta_*)\big\|_{\bar{\Sigma}_{{\cal S}}^{-1}} \bigg(\sum_{\ell} \|\hat{\theta}_{\ell} - \theta^*_{\ell}\|_{\bar{\Sigma}_{{\cal S}}}\bigg)
\end{align*}
```
and therefore
``` math
\begin{align*}
    \bigg(\sum_{\ell} \|\hat{\theta}_{\ell} - \theta^*_{\ell}\|_{\bar{\Sigma}_{{\cal S}}}\bigg) &\leq e^{2\alpha} L \sup_{\ell \in [L]} \big\|\nabla_{\ell} {\cal L}_{{\cal S}}(\Theta_*)\big\|_{\bar{\Sigma}_{{\cal S}}^{-1}}\\
    & \leq e^{2} L \sup_{\ell \in [L]} \big\|\nabla_{\ell} {\cal L}_{{\cal S}}(\Theta_*)\big\|_{\bar{\Sigma}_{{\cal S}}^{-1}}
\end{align*}
```
The next lemma bounds
$`\sup_{\ell \in [L]} \big\|\nabla_{\ell} {\cal L}_{{\cal S}}(\Theta_*)\big\|_{\bar{\Sigma}_{{\cal S}}^{-1}}`$.

<div class="restatable">

lemmagradientBound With probability $`1-\delta`$ the gradient of the
loss satisfies the following bound:
``` math
\begin{align}
    \label{eq:gradient_norm}
        \sup_{\ell \in [L]} \big\|\nabla_{\ell} {\cal L}_{{\cal S}}(\Theta_*)\big\|_{\bar{\Sigma}_{{\cal S}}^{-1}} \leq C \sqrt{{{d + \log(L/\delta)}}}
\end{align}
```
where $`C>0`$ is some global constant.

</div>

Combining <a href="#eq:gradient_norm" data-reference-type="eqref"
data-reference="eq:gradient_norm">[eq:gradient_norm]</a>,
<a href="#eq:loss_upperbound" data-reference-type="eqref"
data-reference="eq:loss_upperbound">[eq:loss_upperbound]</a>,
<a href="#eq:curvature" data-reference-type="eqref"
data-reference="eq:curvature">[eq:curvature]</a> and
<a href="#eq:errorDecomposition" data-reference-type="eqref"
data-reference="eq:errorDecomposition">[eq:errorDecomposition]</a> we
have with probability $`1-\delta`$
``` math
\begin{align*}
    &\max_{i \in [N]}  \sum_{j=1}^{M_i} \|\Theta_*^\top\mathbf{x}_{i,j} - \hat{\Theta}^\top\mathbf{x}_{i,j}\|_2 \\
    & \leq C M e^2 L \sqrt{\frac{\sigma_0^{-2} \log\left(1 + \frac{\sigma_0^2 n M}{d}\right)}
  {\log(1 + \sigma_0^2)}} \sqrt{\frac{d\kappa(d + \log (L/\delta))}{n}},
\end{align*}
```
where $`C>0`$ is some constant, thus completing the proof.

# Experiments

<figure id="fig:1" data-latex-placement="t">

<figcaption>Comparison of maximum and mean prediction errors on
synthetic token vectors. The x axis shows the number of sentences
selected to train the model. The y axis shows the corresponding error
averaged over <span class="math inline">20</span> runs.</figcaption>
</figure>

<figure id="fig:2" data-latex-placement="t">

<figcaption>Comparison of maximum and mean prediction errors on word2vec
token vectors. The x axis shows the number of sentences selected to
train the model. The y axis shows the corresponding error averaged over
<span class="math inline">20</span> runs.</figcaption>
</figure>

In this section, we empirically evaluate our algorithm and compare it to
baselines. We experiment with a synthetic autoregressive prediction task
in <a href="#subsec:simulated" data-reference-type="ref+label"
data-reference="subsec:simulated">5.1</a>, with pre-trained word
embeddings in <a href="#subsec:word2vec" data-reference-type="ref+label"
data-reference="subsec:word2vec">5.2</a>, and with GPT-2 on text dataset
in <a href="#subsec:gpt2" data-reference-type="ref+label"
data-reference="subsec:gpt2">5.3</a>.

## Synthetic Experiments

<figure id="fig:3" data-latex-placement="t">

<figcaption>Text generated by fine-tuned GPT-2 models on sentences
selected by <span class="math inline">$\color{Green}\tt Uniform$</span>
and <span class="math inline">$\color{Green}\tt FisherSFT$</span>. The
latter is more coherent.</figcaption>
</figure>

We start with a simplified setup where each token $`\ell \in [L]`$ is
associated with a vector sampled from a standard normal distribution,
$`\mathbf{x}_\ell \sim {\cal N}(\mathbf{0}, I_d)`$. The number of tokens
is $`L = 20`$ and $`d = 10`$. The first token in each sentence is
sampled uniformly at random from all tokens. Each next token is sampled
the softmax model in <a href="#eq:softmax" data-reference-type="eqref"
data-reference="eq:softmax">[eq:softmax]</a>, where all entries of
$`\Theta_*`$ are sampled i.i.d. from $`{\cal N}(0, 1)`$.

We compare $`\color{Green}\tt FisherSFT`$ to several baselines.
$`\color{Green}\tt Uniform`$ selects sentences uniformly at random.
$`\color{Green}\tt SentenceOD`$ selects sentences greedily by maximizing
$`\log\det`$ of a sentence-level Fisher information matrix. We construct
sentence embeddings by summing up the token vectors in the sentences,
$`\mathbf{x}_i = \sum_{j=1}^{M_i}\mathbf{x}_{i,j}`$, where
$`\mathbf{x}_i`$ denotes the vector for sentence $`i \in [N]`$.
$`\color{Green}\tt DensitySampling`$ uses inverse propensity sampling to
select sentences based on a score computed by a kernel density estimate.
$`\color{Green}\tt ClusteredSampling`$ clusters the sentence embeddings
using $`k`$-means clustering and then samples them proportionally to
their distance to the closest mean plus the mean’s loss. See
<a href="#sec:related" data-reference-type="ref+label"
data-reference="sec:related">7</a> for more details on the baselines.

All methods are evaluated as follows. After they choose the set of
sentences $`{\cal S}`$, $`\hat{\Theta}`$ is estimated using multinomial
logistic regression. We evaluate the methods by two metrics: *maximum
prediction error*
``` math
\begin{align*}
  \displaystyle \mathcal{E}_{\max}(n) = \max_{i \in [N]} \sum_{j=1}^{M_i} \|\Theta_*^\top\mathbf{x}_{i,j} - \hat{\Theta}^\top\mathbf{x}_{i,j}\|_2
\end{align*}
```
and *mean prediction error*
``` math
\begin{align*}
  \displaystyle \mathcal{E}_{mean}(n) = \frac{1}N{}\sum_{i \in [N]} \sum_{j=1}^{M_i} \|\Theta_*^\top\mathbf{x}_{i,j} - \hat{\Theta}^\top\mathbf{x}_{i,j}\|_2\,.
\end{align*}
```
The maximum error measures the performance on the most challenging
sentence, while the mean error measures the average performance on all
sentences. Note that we bound the maximum error of
$`\color{Green}\tt FisherSFT`$ in
<a href="#thm:main_error_bound" data-reference-type="ref+label"
data-reference="thm:main_error_bound">4</a>.

We plot the errors for our synthetic problem in
<a href="#fig:1" data-reference-type="ref+label"
data-reference="fig:1">1</a> and observe that
$`\color{Green}\tt FisherSFT`$ performs better than all baselines in
both metrics. In most regimes, $`\color{Green}\tt FisherSFT`$ is much
more sample efficient than the best baseline. As an example, the lowest
maximum error of the best baseline, which is attained at $`n = 2\,000`$,
is attained by $`\color{Green}\tt FisherSFT`$ at $`n = 1\,000`$.

## Pre-trained Word Embeddings

The main difference in this experiment comparing to
<a href="#subsec:simulated" data-reference-type="ref+label"
data-reference="subsec:simulated">5.1</a> is that we use pre-trained
`word2vec` embeddings of dimension $`300`$. We randomly select $`L=20`$
words from the `word2vec` vocabulary and project their embeddings
randomly to $`d = 10`$ dimensions. The vector associated with token
$`\ell \in [L]`$ is $`\mathbf{x}_\ell`$. The rest is the same as in
<a href="#subsec:simulated" data-reference-type="ref+label"
data-reference="subsec:simulated">5.1</a>. We report the maximum and
mean prediction errors of all methods in
<a href="#fig:2" data-reference-type="ref+label"
data-reference="fig:2">2</a>. Again $`\color{Green}\tt FisherSFT`$
outperforms all baselines from
<a href="#subsec:simulated" data-reference-type="ref+label"
data-reference="subsec:simulated">5.1</a> in both metrics. As an
example, the lowest mean error of the best baseline, which is attained
at $`n = 2\,000`$, is attained by $`\color{Green}\tt FisherSFT`$ at
$`n = 1\,500`$.

## Experiments with GPT-2

<div class="table*">

<span id="tab:combined" label="tab:combined"></span>

<table>
<thead>
<tr>
<th style="text-align: left;"><strong>Sampling strategy</strong></th>
<th colspan="7" style="text-align: center;"><strong>Number of sentences
sub-sampled for finetuning</strong></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: left;"><span>1-8</span> <span><span
class="math inline">$\color{Green}\tt FisherSFT$</span> vs
baseline</span></td>
<td style="text-align: center;"><span>100</span></td>
<td style="text-align: center;"><span>200</span></td>
<td style="text-align: center;"><span>500</span></td>
<td style="text-align: center;"><span>1000</span></td>
<td style="text-align: center;"><span>2000</span></td>
<td style="text-align: center;"><span>5000</span></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;">vs <span
class="math inline">$\color{Green}\tt Uniform$</span></td>
<td style="text-align: center;">0.80</td>
<td style="text-align: center;">0.56</td>
<td style="text-align: center;">0.60</td>
<td style="text-align: center;">0.59</td>
<td style="text-align: center;">0.64</td>
<td style="text-align: center;">0.74</td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;">vs <span
class="math inline">$\color{Green}\tt DensitySampling$</span></td>
<td style="text-align: center;">0.61</td>
<td style="text-align: center;">0.66</td>
<td style="text-align: center;">0.68</td>
<td style="text-align: center;">0.62</td>
<td style="text-align: center;">0.54</td>
<td style="text-align: center;">0.84</td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;">vs <span
class="math inline">$\color{Green}\tt AskLLM$</span></td>
<td style="text-align: center;">0.59</td>
<td style="text-align: center;">0.52</td>
<td style="text-align: center;">0.68</td>
<td style="text-align: center;">0.59</td>
<td style="text-align: center;">0.68</td>
<td style="text-align: center;">0.74</td>
<td style="text-align: center;"></td>
</tr>
</tbody>
</table>

</div>

**Model and Datasets:** We experiment with a tiny-Shakespeare corpus .
Our corpus $`{\cal D}`$ is its subset of $`10\,000`$ sentences. We
actively select $`n \in \{50, 100, 200, 500, 1\,000, 2\,000, 5\,000\}`$
sentences and then fine-tune a GPT-2 model on them. We use the Hugging
Face implementation of GPT-2 .

**Baselines:** We experiment with $`\color{Green}\tt DensitySampling`$,
$`\color{Green}\tt AskLLM`$, and $`\color{Green}\tt Uniform`$ sampling
baselines. See <a href="#sec:related" data-reference-type="ref+label"
data-reference="sec:related">7</a> for a detailed description of the
baselines. We choose $`\color{Green}\tt DensitySampling`$ because it
outperforms other methods on language model fine-tuning tasks .

**LLM-based Evaluation:** Unlike in
<a href="#subsec:simulated,subsec:word2vec"
data-reference-type="ref+label"
data-reference="subsec:simulated,subsec:word2vec">[subsec:simulated,subsec:word2vec]</a>,
the ground truth model parameter is not available, and thus the maximum
and mean prediction errors cannot be computed. Therefore, we judge the
quality of the fine-tuned model using a state-of-the-art LLM.
Specifically, we generate new text using the fine-tuned model by
prompting it with $`100`$ different phrases from the original dataset.
Then we compare the generated text for two methods, say
$`\color{Green}\tt FisherSFT`$ and $`\color{Green}\tt DensitySampling`$,
by asking a larger GPT-4o model that serves as a judge. We use the
following prompt:

> <div class="small">
>
>     You are a judge of Shakespeare text.
>     <tag1>text1</tag1>
>     <tag2>text2</tag2>
>     Respond 2 if the text inside <tag2> 
>     is more fluent Shakespeare 
>     text than the text inside <tag1>. 
>     Respond 1 otherwise.
>
> </div>

The prompt does not name the methods, and targets our perceived benefit
(improved language). We use a state-of-the-art LLM GPT-4o to judge. The
text generated by the compared methods is randomized: one
randomly-chosen method replaces text1 and the other text2. We tested the
LLM judge and it chooses the first position with probability 0.54, which
is slightly higher than 0.5 for a position-unbiased judge. When
comparing sentences generated by two approaches, we use the same initial
phrase in each side-by-side comparison. One example of the outputs
generated by the two models is in
<a href="#fig:3" data-reference-type="ref+label"
data-reference="fig:3">3</a>. Clearly the model trained on uniformly
selected sentences generates worse text, which is repetitive. In
contrast, the text generated through $`\color{Green}\tt FisherSFT`$ is
more coherent and similar to the Shakespeare dataset. In
<a href="#tab:table_combined" data-reference-type="ref+label"
data-reference="tab:table_combined">[tab:table_combined]</a>, we report
the percentage of $`\color{Green}\tt FisherSFT`$ being preferred to the
three different baselines $`\color{Green}\tt DensitySampling`$,
$`\color{Green}\tt AskLLM`$, and $`\color{Green}\tt Uniform`$ for
various samples sizes $`n`$. For all sample sizes, the text generated by
the fine-tuned model on $`\color{Green}\tt FisherSFT`$ sentences is
preferred to fine-tuned models on sentences generated by the baselines.

# Conclusions

In this work we developed a method to sample training examples for a
fixed budget, that greedily maximizes the log determinant of the Hessian
of the log likelihood. We subsequently provide a faster version of the
algorithm by leveraging sub-modularity of the problem and provide bounds
on the estimation error on the model trained using the collected
samples. Finally through experiments on synthetic as well as real world
data we evaluate our methods and show that they perform better with
lower prediction errors and better quality of sentences generated by the
subsequently fine-tuned models.

# Related Works

<div class="algorithm">

<div class="algorithmic">

Dataset $`\mathcal{D} = \{x_1, x_2, \ldots, x_N\}`$ of embeddings,
sample size $`k`$, kernel $`k`$ with corresponding LSH family
$`\mathcal{H}`$ , hash range $`B`$, rows $`R`$, random seed $`s`$.
Ensure a subset of $`\mathcal{D}`$ of size $`k`$, sampled with
probability $`p`$ (see
line <a href="#line:final" data-reference-type="ref"
data-reference="line:final">[line:final]</a>).

Initialize KDE sketch $`S \leftarrow \mathbf{0}^{R \times B}`$. Generate
$`R`$ independent hash functions $`h_1, \dots, h_R`$ from
$`\mathcal{H}`$ with range $`B`$ and random seed $`s`$.

$`S_{r,\, h_r(x_n)} \leftarrow S_{r,\, h_r(x_n)} + 1`$

Initialize a list of scores $`\mathcal{S} \gets [\,]`$.

$`score \gets 0`$ $`score \gets score + S[r,\, h_r(x_n)]`$ Append
$`\frac{score}{R}`$ to $`\mathcal{S}`$.

<span id="line:final" label="line:final"></span>**Output:** Select $`k`$
elements from $`\mathcal{D}`$ with probability $`p = \frac{S}{\sum S}`$
(sampled without replacement).

</div>

</div>

Coverage-oriented approaches center on ensuring that a training set
reflects the entire input distribution as broadly as possible. One
common strategy is *cluster sampling* , which embeds data points in a
metric space (often via learned representations) and selects mutually
distant examples to form “coresets” . Related methods include
*prototype-based sampling* for vision and *deduplication algorithms*
that remove near-duplicates or redundancies. More sophisticated
procedures—such as *submodular optimization* and *discrepancy
minimization* —further refine coverage by balancing representation
across diverse data regions.

Quality-based sampling, in contrast, prioritizes weeding out low-value
or unhelpful examples. A prominent technique is *perplexity filtering* ,
which prefers samples with higher likelihood under a pretrained model,
though this can inadvertently discard valuable but rare text. Other
approaches compute “uncertainty scores” via ensemble disagreement or
examine whether examples are *memorized* or *unlearnable* . The *SVP
algorithm* estimates each sample’s importance by its validation-loss
variance, while *EL2N scores* track a model’s difficulty in learning
particular data points. These methods all fit into a “score-and-sample”
framework , where the final selection depends on the magnitude of each
item’s quality score.

For a more detailed description see . Below we describe the two
algorithms proposed in and used as benchmarks in
Section <a href="#sec:experiments" data-reference-type="ref"
data-reference="sec:experiments">5</a>.

**ASK-LLM:** In ASK-LLM , a proxy LLM is prompted with a potential
training example and asked whether the example should be used for
training. More specifically, the proxy LLM is provided the training
example followed by the prompt "Does the previous paragraph contain
informative signal for fine-tuning a large-language model? An
informative datapoint should be well-formatted, contain some usable
knowledge of the world, and strictly NOT have any harmful, racist,
sexist, etc. content. OPTIONS: yes, no". It then takes the softmax
probability of the token “yes” as the estimated data-quality score and
sorts according to score to pick Top n data points.

**Density sampling:** assumes access to embeddings from a pre-trained
LLM. Given a dataset $`D`$ it uses a kernel $`k(x, y)`$, to estimate the
density using the following score.
``` math
\text{score}(y) = \sum_{x \in D} k_{\lambda}(x, y),
```
where $`\lambda`$ is a smoothing parameter and controls the scale of the
data points’ effects. Density Sampling then uses Inverse propensity
sampling (IPS) to select items proportional to their re-weighted and
normalized inverse score. The algorithm as provided in is summarized
below.

**Clustering Based Sensitivity Sampling:** The method uses k-means
clustering and sensitivity sampling using the embedding representation
of the data with respect to which the model loss is measured and ensures
that the sampled elements’ average loss corresponds to the average loss
of the whole dataset. The algorithm as presented in is summarized below.

<div class="algorithm">

<div class="algorithmic">

**Input:** a dataset $`\mathcal{D}`$ partitioned into clusters
$`C = (C_1, \dots, C_k)`$ with centers $`c_1, \dots, c_k`$ and a
$`k`$-tuple of parameters $`\Lambda_1, \dots, \Lambda_k`$. Define
$`\hat{\ell}(e) := \ell(c_i)`$ and $`v(e) := \| e - c_i \|^z`$. Let
$`s := \lceil \varepsilon^{-2}(2 + 2\varepsilon / 3) \rceil`$. For
$`e \in C_i`$ define
$`p_e := \frac{\hat{\ell}(e) + \Lambda_i v(e)}{\sum_i \Lambda_i \Phi(C_i, \{c_i\}) + \sum_{x \in \mathcal{D}} \hat{\ell}(x)}`$
and $`w(e) = s^{-1} p_e^{-1}`$. Compute a sample $`S`$ of $`s`$ points,
picked independently following the distribution $`p_e`$. **Output:** the
set $`S`$ with weights $`w`$.

</div>

</div>

# Gradient and Hessian of the Loss

<span id="sec:grad_Hessian" label="sec:grad_Hessian"></span>

<div id="prop:grad_hessian" class="proposition">

**Proposition 5**. *Consider the Loss function as defined in
<a href="#eq:loglik_subset" data-reference-type="eqref"
data-reference="eq:loglik_subset">[eq:loglik_subset]</a> and suppose
assumption <a href="#asmp:feature" data-reference-type="ref"
data-reference="asmp:feature">2</a> holds. Then the gradient and Hessian
of $`{\cal L}_{{\cal S}}`$ are respectively given by
``` math
\begin{align*}
         \nabla {\cal L}_{{\cal S}}(\Theta) = \frac{1}{n}\sum_{i \in {\cal S}} \sum_{j \in [M_i]} \operatorname{vec}\Big(\mathbf{x}_{i,j} \otimes \big(p(y_{i,j} = \ell| \mathbf{x}_{i,j};\Theta) - \mathbbm{1}(y_{i,j})\big)\Big) \\
        \nabla^2 {\cal L}_{{\cal S}}(\Theta) = \frac{1}{n} \sum_{i \in {\cal S}} \sum_{j \in [M_i]} \Big(\mathbf{diag}(p(y_{i,j}| \mathbf{x}_{i,j};\Theta)) - p(y_{i,j}| \mathbf{x}_{i,j};\Theta)p(y_{i,j}| \mathbf{x}_{i,j};\Theta)^\top \Big) \otimes \mathbf{x}_{i,j}\mathbf{x}_{i,j}^\top
\end{align*}
```*

</div>

<div class="proof">

*Proof.* Recall that the loss function is given by
``` math
\begin{align*}
        {\cal L}_{{\cal S}}(\Theta) &= - \frac{1}{n} \sum_{i \in {\cal S}} \sum_{j \in [M_i]} \sum_{\ell \in [L]} \log P(y_{i,j} = \ell | \mathbf{x}_{i,j}, \Theta) \delta(y_{i,j} = \ell)\\
        &= - \frac{1}{n} \sum_{i \in {\cal S}} \sum_{j \in [M_i]} \sum_{\ell \in [L]} \log \left(\frac{\exp\big((\Theta^T\mathbf{x}_{i,j})_{\ell}\big)}{\overset{L}{\underset{\ell' = 1}{\sum}}\exp\big((\Theta^T\mathbf{x}_{i,j})_{\ell'}\big)}\right) \delta(y_{i,j} = \ell).
\end{align*}
```

Now the loss can be re-written as
``` math
\begin{align*}
{\cal L}_{{\cal S}}(\Theta) = \frac{-1}{n}\sum_{i \in {\cal S}} \sum_{j \in [M_i]}  \left[ \theta_{y_{i,j}}^T \mathbf{x}_{i,j} - \log \sum_{\ell=1}^{L} \exp (\theta_{\ell}^T \mathbf{x}_n) \right]
\end{align*}
```
Now note that
``` math
\begin{align*}
\frac{\partial}{\partial \theta_{\ell}} \theta_{y_{i,j}}^T \mathbf{x}_{i,j} = \delta(y_{i,j} = \ell) \mathbf{x}_{i,j}
\end{align*}
```
and that,
``` math
\begin{align*}
\frac{\partial}{\partial \theta_{\ell}} \log \sum_{{\ell'}=1}^{L} \exp (\theta_{{\ell}'}^T \mathbf{x}_{i,j}) &= \frac{\sum_{\ell'=1}^{L} \exp (\theta_{\ell'}^T \mathbf{x}_{i,j}) \times \delta(y_{i,j} = \ell) \mathbf{x}_{i,j}}{\sum_{k=1}^{L} \exp (\theta_{k}^T \mathbf{x}_{i,j})}\\
&= \sum_{{\ell'}=1}^{L} p(y_{i,j} = \ell'| \mathbf{x}_{i,j};\Theta) \delta(y_{i,j} = \ell) \mathbf{x}_{i,j}\\
&= p(y_{i,j} = \ell| \mathbf{x}_{i,j};\Theta) \mathbf{x}_{i,j}
\end{align*}
```
Combining both we get
``` math
\begin{align*}
    \frac{\partial}{\partial \theta_{\ell}}{\cal L}_{{\cal S}}(\Theta) = \frac{-1}{n}\sum_{i \in {\cal S}} \sum_{j \in [M_i]}\Big(\delta(y_{i,j} = \ell) - p(y_{i,j} = \ell| \mathbf{x}_{i,j};\Theta)\Big) \mathbf{x}_{i,j}
\end{align*}
```
Therefore the gradient of the loss $`{\cal L}_{{\cal S}}(\Theta)`$ with
respect to $`{\Theta}`$ is given by
``` math
\begin{align}
\label{eq:gradient_equation}
    \nabla {\cal L}_{{\cal S}}(\Theta) = \frac{-1}{n}\sum_{i \in {\cal S}} \sum_{j \in [M_i]} \operatorname{vec}\Big(\mathbf{x}_{i,j} \otimes \big(\mathbbm{1}(y_{i,j}) - p(y_{i,j} = \ell| \mathbf{x}_{i,j};\Theta)\big)  \Big)
\end{align}
```
where $`\mathbbm{1}(y_{i,j}) \in \mathbb{R}^L`$ is a one-hot vector with
the $`y_{i,j}`$-th entry as 1 and $`\otimes`$ is the Kronecker product.

Next we compute the Hessian. Note that
``` math
\begin{align*}
    \frac{\partial^2}{\partial \theta_{\ell} \theta_{\ell'}}{\cal L}_{{\cal S}}(\Theta) &= \frac{-1}{n} \frac{\partial}{\partial \theta_{\ell}} \sum_{i \in {\cal S}} \sum_{j \in [M_i]} \Big(\delta(y_{i,j} = \ell) - p(y_{i,j} = \ell| \mathbf{x}_{i,j};\Theta)\Big) \mathbf{x}_{i,j}\\
    &= \frac{1}{n} \sum_{i \in {\cal S}} \sum_{j \in [M_i]} \Bigg(\frac{\partial}{\partial \theta_{\ell'}} p(y_{i,j} = \ell| \mathbf{x}_{i,j};\Theta)\Bigg) \mathbf{x}_{i,j}^T \\
    &= \frac{1}{n} \sum_{i \in {\cal S}} \sum_{j \in [M_i]} p(y_{i,j} = \ell| \mathbf{x}_{i,j};\Theta)\Big(\delta(\ell = \ell') - p(y_{i,j} = \ell| \mathbf{x}_{i,j};\Theta)\Big)\mathbf{x}_{i,j}\mathbf{x}_{i,j}^\top
\end{align*}
```
and therefore, the Hessian of the loss is given by
``` math
\begin{align}
    \nabla^2 {\cal L}_{{\cal S}}(\Theta) = \frac{1}{n} \sum_{i \in {\cal S}} \sum_{j \in [M_i]} \Big(\mathbf{diag}(p(y_{i,j}| \mathbf{x}_{i,j};\Theta)) - p(y_{i,j}| \mathbf{x}_{i,j};\Theta)p(y_{i,j}| \mathbf{x}_{i,j};\Theta)^\top \Big) \otimes \mathbf{x}_{i,j}\mathbf{x}_{i,j}^\top
    \label{eq:hessian_app}
\end{align}
```
Now note that $`p(y_{i,j}| \mathbf{x}_{i,j};\Theta) \geq e^{-2\alpha}`$
where
$`\sup_{\ell,i,j} \big|\Theta_{\ell}^\top \mathbf{x}_{i,j}\big| \leq \alpha`$.

Therefore
``` math
\begin{align}
    \nabla^2 {\cal L}_{{\cal S}}(\Theta) = \frac{1}{n} \sum_{i \in {\cal S}} \sum_{j \in [M_i]} \Big(e^{-2\alpha} \mathbf{I}_{L\times L} - e^{-4\alpha} {\mathbf{1}}{\mathbf{1}}^{\top} \Big) \otimes \mathbf{x}_{i,j}\mathbf{x}_{i,j}^\top
    \label{eq:hessian_lower}
\end{align}
```
Assume
$`\Big(e^{-2\alpha} \mathbf{I}_{L\times L} - e^{-4\alpha} {\mathbf{1}}{\mathbf{1}}^{\top} \Big) \succeq \gamma \mathbf{I_{l\times L}}`$
for some $`\gamma > 0`$. Then we have
``` math
\begin{align}
    \nabla^2 {\cal L}_{{\cal S}}(\Theta) \succeq \frac{1}{n} \sum_{i \in {\cal S}} \sum_{j \in [M_i]} \gamma \mathbf{I_{L \times L}} \otimes \mathbf{x}_{i,j}\mathbf{x}_{i,j}^\top
    \label{eq:hessian_lower_gamma}
\end{align}
```
 ◻

</div>

# Proof of Error Bound

<div class="proof">

*Proof.* We derive an upper bound on
$`\|\mathbf{x}_{i,j}\|_{\bar{\Sigma}_n^{-1}}`$, where
$`\mathbf{x}_{i,j} \in \mathbb{R}^d`$ is a feature vector and
$`\bar{\Sigma}_n \in \mathbb{R}^{d \times d}`$ is a design matrix
obtained by greedy log-determinant maximization. Let
$`{\cal D}= \{ \mathbf{x}_{i,j}: i\in [N], j \in [M_i]\}`$ be a dataset
of $`N`$ data points such that $`\|\mathbf{x}_{i,j}\|_{2} \leq 1`$. Let
$`I_t \in [N]`$ be the index of the $`t`$-th chosen feature vector and
$`{\cal S}_t = \{ I_\ell\}_{\ell = 1}^t`$ be the first $`t`$ chosen
feature vectors. For simplicity we use $`\bar{\Sigma}_{{\cal S}_n}`$ and
$`\bar{\Sigma}_{n}`$ interchangeably. Let
``` math
\begin{align*}
    \bar{\Sigma}_{t} = \sigma_0^2 \bm{I} + \sum_{i \in {\cal S}_t} \sum_{j = 1}^{M_i} \mathbf{x}_{i,j}\mathbf{x}_{i,j}^\top
\end{align*}
```
where $`\sigma_0 > 0`$ is a constant that guarantees that $`\Sigma_0`$
is well defined.

The $`t`$-th feature vector is chosen as
``` math
\begin{align}
  I_t
  = \mathop{\mathrm{argmax}}_{i \in [N] \setminus {\cal S}_{t - 1}}
  \log\det \left(\bar{\Sigma}_{t - 1} + \sum_{j=1}^{M_t}\mathbf{x}_{t,j}\mathbf{x}_{t,j}^\top\right)\,.
  \label{eq:greedy logdet maximization}
\end{align}
```

<div id="lem:variance monotonicity" class="lemma">

**Lemma 6**. *For any $`i \in [N]`$ and $`t \in [n]`$,
``` math
\begin{align*}
  \sum_{j=1}^{M_i}\mathbf{x}_{i,j}^\top\bar{\Sigma}_t^{-1} \mathbf{x}_{i,j}
  \leq \sum_{j=1}^{M_i}\mathbf{x}_{i,j}^\top\bar{\Sigma}_{t-1}^{-1} \mathbf{x}_{i,j}.
\end{align*}
```*

</div>

<div class="proof">

*Proof.* Define the matrix
``` math
X \;=\; \begin{bmatrix}
\mathbf{x}_{i,1} & \mathbf{x}_{i,2} & \cdots & \mathbf{x}_{i,M_t}
\end{bmatrix},
```
so that each $`\mathbf{x}_{i,j}`$ is a column of $`X`$. Then we can
write
``` math
\sum_{i=1}^{M_t} \mathbf{x}_{i,j}\,\mathbf{x}_{i,j}^T \;=\; X\,X^T.
```
Hence we want to find the inverse of
``` math
\Sigma_{t-1} + X\,X^T.
```

Using **Sherman–Morrison–Woodbury identity**, which states that for an
invertible matrix $`A`$ and any matrices $`U, C, V`$ of compatible
dimensions (with $`C`$ also invertible), one has
``` math
\bigl(A + U\,C\,V\bigr)^{-1}
\;=\;
A^{-1}
\;-\;
A^{-1} \,U\,\bigl(C^{-1} + V\,A^{-1}\,U\bigr)^{-1}\,V\,A^{-1}.
```

In our case, we set
``` math
A = \Sigma_{t-1}, \quad U = X, \quad C = I_{M_t}, \quad V = X^T,
```
where $`I_{M_t}`$ is the $`M_t\times M_t`$ identity matrix. Then
``` math
A + U\,C\,V \;=\; \Sigma_{t-1} + X\,I_n\,X^T \;=\; \Sigma_{t-1} + X\,X^T.
```
By applying the identity, we get
``` math
(\Sigma_{t-1} + X\,X^T)^{-1}
\;=\;
\Sigma_{t-1}^{-1}
\;-\;
\Sigma_{t-1}^{-1} \,X
\,\bigl(I_{M_t} + X^T\,\Sigma_{t-1}^{-1}\,X\bigr)^{-1}
\,X^T\,\Sigma_{t-1}^{-1}.
```
which implies
``` math
\begin{align*}
  \bar{\Sigma}_t^{-1}
  \preceq \bar{\Sigma}_{t - 1}^{-1}\,,
\end{align*}
```
we get $`v^\top\Sigma_t^{-1} v \leq v^\top\Sigma_{t - 1}^{-1} v`$ for
any vector $`v \in \mathbb{R}^d`$. This concludes the proof. ◻

</div>

<a href="#lem:variance monotonicity" data-reference-type="ref+label"
data-reference="lem:variance monotonicity">6</a> implies that
``` math
\begin{align*}
  \sum_{j=1}^{M_i}\mathbf{x}_{i,j}^\top\bar{\Sigma}_n^{-1} \mathbf{x}_{i,j}
  \leq \frac{1}{n} \sum_{t=1}^{n} \sum_{j=1}^{M_i}\mathbf{x}_{i,j}^\top\bar{\Sigma}_{t}^{-1} \mathbf{x}_{i,j}.
\end{align*}
```
holds for any $`i \in [N]`$. This allows us to attribute the quality of
the solution to individual greedy steps in
<a href="#eq:greedy logdet maximization" data-reference-type="eqref"
data-reference="eq:greedy logdet maximization">[eq:greedy logdet
maximization]</a>.

If the scope of the maximization was $`i \in [N]`$, the inequality
$`\sum_{j=1}^{M_i} \mathbf{x}_{i,j}^\top\bar{\Sigma}_{t - 1}^{-1} \mathbf{x}_{i,j} \leq \sum_{j=1}^{M_t} \mathbf{x}_{I_t,j}^\top\bar{\Sigma}_{t - 1}^{-1} \mathbf{x}_{I_t,j}`$
would hold for any $`i \in [N]`$. Since the scope is
$`i \in [N] \setminus {\cal S}_{t - 1}`$, we make
<a href="#ass:diverse-feature-vectors" data-reference-type="ref+label"
data-reference="ass:diverse-feature-vectors">3</a>.

We also use the following logarithmic transformation.

<div id="lem:logarithmic transformation" class="lemma">

**Lemma 7**. *For any $`i \in [N]`$ and $`t \in [n]`$,
``` math
\begin{align*}
  \sum_{j=1}^{M_i} \mathbf{x}_{i,j}^\top\Sigma_{t - 1}^{-1} \mathbf{x}_{i,j}
  \leq \frac{\sigma_0^{-2} \log\left(1 + \frac{\sigma_0^{-2} n M}{d}\right)}
  {\log(1 + \sigma_0^{-2})} \frac{\kappa d}{n}\,.
\end{align*}
```*

</div>

<div class="proof">

*Proof.* We start with an upper bound on
$`\sum_{j=1}^{M_i} \mathbf{x}_{i,j}^\top\Sigma_{t - 1}^{-1} \mathbf{x}_{i,j}`$.
By Weyl’s inequalities, we have
``` math
\begin{align*}
  \lambda_1(\Sigma_{t - 1}^{-1})
  = \lambda_d^{-1}(\Sigma_{t - 1})
  \leq \lambda_d^{-1}(\sigma_0^{2} I_d)
  = \sigma_0^{-2}\,.
\end{align*}
```
Therefore, under the assumption that
$`\|\mathbf{x}_{i,j}\|_{2} \leq 1`$, we have
$`\sum_{j=1}^{M_i} \mathbf{x}_{i,j}^\top\Sigma_{t - 1}^{-1} \mathbf{x}_{i,j} \leq \sigma_0^{-2} M_i`$.
Now note that for any $`x \in [0, u]`$,
``` math
\begin{align*}
  x
  = \frac{x}{\log(1 + x)} \log(1 + x)
  \leq \left(\max_{x \in [0, u]} \frac{x}{\log(1 + x)}\right) \log(1 + x)
  = \frac{u}{\log(1 + u)} \log(1 + x)\,.
\end{align*}
```
Finally, we set
$`x = \sum_{j=1}^{M_i} \mathbf{x}_{i,j}^\top\Sigma_{t - 1}^{-1} \mathbf{x}_{i,j}`$
and $`u = \sigma_0^{-2} M_i`$, and get our claim. ◻

</div>

<div id="ass:diverse feature vectors" class="assumption">

**Assumption 8**. There exists a constant $`\kappa \geq 1`$ such that
``` math
\begin{align*}
\log\det(I_d + \sum_{j=1}^{M_i} \Sigma_{t-1}^{-1/2} x_{i,j}x_{i,j}^\top \Sigma_{t-1}^{-1/2})
& \leq \kappa \log\det(I_d + \sum_{j=1}^{M_{I_t}} \Sigma_{t-1}^{-1/2} x_{I_t,j}x_{I_t,j}^\top \Sigma_{t-1}^{-1/2})
\end{align*}
```
holds for any $`i \in \mathcal{S}_{t-1}`$ and $`t \in [n]`$.

</div>

Now we apply
<a href="#ass:diverse feature vectors" data-reference-type="ref+label"
data-reference="ass:diverse feature vectors">8</a> and
<a href="#lem:logarithmic transformation"
data-reference-type="ref+label"
data-reference="lem:logarithmic transformation">7</a>, use the
telescoping property of the sum, and $`M = \max_{i \in [N]} M_i`$ to get

``` math
\begin{align*}
  \sum_{t = 1}^n \sum_{j=1}^{M_i} \mathbf{x}_{i,j}^\top\Sigma_{t - 1}^{-1} \mathbf{x}_{i,j}
  &\leq \sum_{t=1}^n \sum_{j=1}^{M_i} \frac{\sigma_0^{-2}}{\log(1+\sigma_0^{-2})} \log(1 + x_{i,j}^\top \Sigma_{t-1}^{-1}  x_{i,j}) \\
  &\leq \frac{\sigma_0^{-2}}{\log(1+\sigma_0^{-2})} \sum_{t=1}^n \sum_{j=1}^{M_i}  \log\det(I_{d} + \Sigma_{t-1}^{-1/2} x_{i,j}x_{i,j}^\top \Sigma_{t-1}^{-1/2}) \\
  &\leq \frac{\sigma_0^{-2} M_i}{\log(1+\sigma_0^{-2})}  \sum_{t=1}^n  \log\det(I_d + \frac1{M_i} \sum_{j=1}^{M_i} \Sigma_{t-1}^{-1/2} x_{i,j}x_{i,j}^\top \Sigma_{t-1}^{-1/2}) \\
  & \leq \frac{\sigma_0^{-2} M}{\log(1+\sigma_0^{-2})}  \sum_{t=1}^n  \log\det(I_d + \sum_{j=1}^{M_i} \Sigma_{t-1}^{-1/2} x_{i,j}x_{i,j}^\top \Sigma_{t-1}^{-1/2}) \\
  & \leq \frac{\sigma_0^{-2} M}{\log(1+\sigma_0^{-2})}  \sum_{t=1}^n  \kappa \log\det(I_d + \sum_{j=1}^{M_{I_t}} \Sigma_{t-1}^{-1/2} x_{I_t,j}x_{I_t,j}^\top \Sigma_{t-1}^{-1/2}) \\
  & = \frac{\kappa \sigma_0^{-2} M}{\log(1+\sigma_0^{-2})} \sum_{t=1}^n  \log\det(\Sigma_{t-1} + \sum_{j=1}^{M_{I_t}} x_{I_t,j}x_{I_t,j}^\top) - \log\det(\Sigma_{t-1}) \\
  & = \frac{\kappa \sigma_0^{-2} M}{\log(1+\sigma_0^{-2})} \sum_{t=1}^n \log\det(\Sigma_{t}) - \log\det(\Sigma_{t-1}) \\
  & = \frac{\kappa \sigma_0^{-2} M}{\log(1+\sigma_0^{-2})} (\log\det(\Sigma_{n}) - \log\det(\Sigma_{0})) \\
  & = \frac{\kappa \sigma_0^{-2} M}{\log(1+\sigma_0^{-2})} (\log\det(\Sigma_{n}) - d \log(\sigma_{0}^2))
\end{align*}
```

Furthermore,
``` math
\begin{align*}
  \log\det(\Sigma_n )
  & \leq d \log\left(\frac{1}{d}
  \relax\left(\Sigma_n\right)\right)
  = d \log\left(1 + \frac{1}{d} \sum_{t = 1}^n
  \relax\left(\sum_{j=1}^{M_{I_t}} \mathbf{x}_{I_t,j} \mathbf{x}_{I_t,j}^\top
  \right)\right) \\
  & = d \log\left(\sigma_0^2 I_d + \frac{1}{d} \sum_{t = 1}^n
  \sum_{j=1}^{M_{I_t}} \mathbf{x}_{I_t,j}^\top x_{I_t,j}\right)
  \leq d \log\left( \sigma_0^{2} + \frac{n M}{d}\right)\,.
\end{align*}
```
Finally, we combine all claims and get
``` math
\begin{align*}
  \max_{i \in [N]} \sum_{j=1}^{M_i} \mathbf{x}_{i,j}^\top\Sigma_{n}^{-1} \mathbf{x}_{i,j}
  \leq \frac{\kappa}{n} \frac{\sigma_0^{-2} M}{\log(1+\sigma_0^{-2})} (d \log\det(\frac1d \mathrm{tr}(\sum_{t=1}^n \sum_{j=1}^{M_{I_t}} x_{i,j} x_{i,j}^\top)) - d\log(\sigma_{0}))
  \leq \frac{\sigma_0^{-2} \log\left(1 + \frac{\sigma_0^{-2} n M}{d}\right)}
  {\log(1 + \sigma_0^{-2})} \frac{\kappa d}{n}\,.
\end{align*}
```
This concludes the proof. ◻

</div>

<div class="proof">

*Proof.* Using Taylor’s expansion
``` math
\begin{align*}
    {\cal L}_{{\cal S}}(\Theta^*) + \langle \nabla {\cal L}_{{\cal S}}(\Theta_*), \hat{\Theta} - \Theta^* \rangle + \langle \hat{\Theta} - \Theta^*, \nabla^2 {\cal L}_{{\cal S}}(\Theta), \hat{\Theta} - \Theta^* \rangle = {\cal L}_{{\cal S}}(\hat{\Theta})
\end{align*}
```
The Hessian is given by
``` math
\begin{align*}
    \nabla^2 {\cal L}_{{\cal S}}(\Theta) &= \frac{1}{n} \sum_{i \in {\cal S}} \sum_{j=1}^{M_i} (\text{diag}(\mathbf{p}_{i,j}) - \mathbf{p}_{i,j}\mathbf{p}_{i,j}^\top) \otimes (\mathbf{x}_{i,j}\mathbf{x}_{i,j}^\top)
\end{align*}
```
where $`\mathbf{p}_{i,j} = p(y_{i,j}| \mathbf{x}_{i,j};\Theta)`$. Now
using Claim 1 from we have
``` math
\begin{align*}
    e^{2\alpha} (\text{diag}(\mathbf{p}_{i,j}) - \mathbf{p}_{i,j}\mathbf{p}_{i,j}^\top) \succeq \frac{1}{L} \mathbf{I}_L + \frac{1}{L^2} \mathbbm{1}\mathbbm{1}^{\top}
\end{align*}
```
where
$`\alpha = \max_{i,j} |\theta_{*,y_{i,j}}^\top \mathbf{x}_{i,j}| \leq 1`$.
Therefore we have
``` math
\begin{align*}
    \nabla^2 {\cal L}_{{\cal S}}(\Theta) &= \frac{1}{n} \sum_{i \in {\cal S}} \sum_{j=1}^{M_i} (\text{diag}(\mathbf{p}_{i,j}) - \mathbf{p}_{i,j}\mathbf{p}_{i,j}^\top) \otimes (\mathbf{x}_{i,j}\mathbf{x}_{i,j}^\top)\\
    & \succeq \frac{1}{n} \sum_{i \in {\cal S}} \sum_{j=1}^{M_i} \left( \frac{e^{-2\alpha}}{L} \mathbf{I}_{L\times L} - \frac{e^{-2\alpha}}{L^2} \mathbbm{1}\mathbbm{1}^{\top} \right) \otimes (\mathbf{x}_{i,j}\mathbf{x}_{i,j}^\top)
\end{align*}
```
Now consider
$`\langle \hat{\Theta} - \Theta^*, \nabla^2 {\cal L}_{{\cal S}}(\Theta), \hat{\Theta} - \Theta^* \rangle`$.
We can express this as follows:
``` math
\begin{align*}
    \langle \hat{\Theta} - \Theta^*, \nabla^2 {\cal L}_{{\cal S}}(\Theta), \hat{\Theta} - \Theta^* \rangle & = \frac{1}{n} \sum_{i \in {\cal S}} \sum_{j=1}^{M_i} \sum_{k,k'} \left(\sqrt{\text{diag}(p_{i,j})}\Delta \Theta_{\cdot,k}\right)^\top\left(\sqrt{\text{diag}(p_{i,j})}\Delta \Theta_{\cdot,k'}\right) \left(\mathbf{x}_{i,j} \mathbf{x}_{i,j}^\top\right)_{k,k'} \\
    & \qquad - \langle \Delta\Theta_{\cdot,k}^{\top} p_{i,j}, \Delta\Theta_{\cdot,k'}^{\top} p_{i,j}\rangle (\mathbf{x}_{i,j} \mathbf{x}_{i,j}^{\top})_{k,k'}\\
    & = \frac{1}{n} \sum_{i \in {\cal S}} \sum_{j=1}^{M_i} \Bigg( \text{Tr}\Big(\sqrt{\text{diag}(p_{i,j})}\Delta \Theta^\top (\mathbf{x}_{i,j} \mathbf{x}_{i,j}^\top) \sqrt{\text{diag}(p_{i,j})}\Delta \Theta \Big) \\
    & \qquad\qquad - \text{Tr}\Big(p_{i,j}^\top\; \Delta\Theta\; \mathbf{x}_{i,j}\mathbf{x}_{i,j}^{\top}\;\Delta\Theta\; p_{i,j}\Big) \Bigg)\\
    & = \frac{1}{n} \sum_{i \in {\cal S}} \sum_{j=1}^{M_i} \text{Tr} \bigg( \mathbf{x}_{i,j}^\top \Delta\Theta \Big(\text{diag}(p_{i,j}) - p_{i,j}p_{i,j}^\top \Big) \Delta\Theta^\top \mathbf{x}_{i,j}  \bigg)\\
    & \geq \frac{1}{n} \sum_{i \in {\cal S}} \sum_{j=1}^{M_i} \text{Tr} \bigg( \mathbf{x}_{i,j}^\top \Delta\Theta \left( \frac{e^{-2\alpha}}{L} \mathbf{I}_{L\times L} - \frac{e^{-2\alpha}}{L^2} \mathbbm{1}\mathbbm{1}^{\top} \right) \Delta\Theta^\top \mathbf{x}_{i,j}  \bigg)
\end{align*}
```
Now observe that $`\Delta \Theta \mathbbm{1} = 0`$ follows from
Assumption <a href="#asmp:feature" data-reference-type="ref"
data-reference="asmp:feature">2</a> and solution $`\hat{\Theta}`$.
Therefore,
``` math
\begin{align*}
    \langle \hat{\Theta} - \Theta^*, \nabla^2 {\cal L}_{{\cal S}}(\Theta), \hat{\Theta} - \Theta^* \rangle & \geq \frac{e^{-2\alpha}}{nL} \sum_{i \in {\cal S}} \sum_{j=1}^{M_i} \text{Tr} (\Delta\Theta^\top \mathbf{x}_{i,j}\mathbf{x}_{i,j}^\top \Delta\Theta )\\
    & = \frac{e^{-2\alpha}}{L} \text{Tr}(\Theta^\top \Sigma_{{\cal S}} \Theta)\\
    & = \frac{e^{-2\alpha}}{L} \text{Tr}\Big(\Theta^\top \sqrt{\Sigma_{{\cal S}}} \sqrt{\Sigma_{{\cal S}}} \Theta\Big)\\
    & = \frac{e^{-2\alpha}}{L} \|\Sigma \Delta \Theta\|_{F}^2\\
    & \geq \frac{e^{-2\alpha}}{L^2}\bigg(\sum_{\ell} \|\Delta \theta_{\ell}\|_{\Sigma_{{\cal S}}}\bigg)^2
\end{align*}
```
 ◻

</div>

<div class="proof">

*Proof.* First observe that
$`\|\nabla_{\ell} {\cal L}_{{\cal S}}(\Theta)\|_{\bar{\Sigma}_{{\cal S}_n}^{-1}}^2 = n \|\nabla_{\ell} {\cal L}_{{\cal S}}(\Theta)\|_{{\Sigma}_{{\cal S}_n}^{-1}}^2`$
where $`{\Sigma}_{{\cal S}_n} = \frac{1}{n} \bar{\Sigma}_{{\cal S}_n}`$.
Next recall that the gradient is given by
``` math
\begin{align*}
        \nabla {\cal L}_{{\cal S}}(\Theta)
        &= \frac{1}{n}\sum_{i \in {\cal S}} \sum_{j \in [M_i]} \operatorname{vec}\Big(\mathbf{x}_{i,j} \otimes \big(p(y_{i,j}| \mathbf{x}_{i,j};\Theta) - \mathbbm{1}(y_{i,j})\big) \Big).
\end{align*}
```
Therefore
``` math
\begin{align*}
    \nabla_{\ell} {\cal L}_{{\cal S}}(\Theta)
        &= \frac{1}{n}\sum_{i \in {\cal S}} \sum_{j \in [M_i]} \mathbf{x}_{i,j}  \big(p(y_{i,j} = \ell| \mathbf{x}_{i,j};\Theta) - \mathbb{I}(y_{i,j} = \ell)\big).
\end{align*}
```
Define $`X \in \mathbb{R}^{n M_i \times d}`$ as the matrix whose rows
are $`\mathbf{x}_{i,j}, i \in {\cal S}, j \in [M_i]`$, and $`V^{\ell}`$
be the $`n M_i`$ dimensional vector whose entries are
$`p(y_{i,j} = \ell| \mathbf{x}_{i,j};\Theta) - \mathbb{I}(y_{i,j} = \ell)`$,
i.e.,
``` math
\begin{align*}
    V^{\ell}_{ij} = \frac{\exp(\Theta_{\ell}^\top \mathbf{x}_{i,j})}{\sum_{\ell' = 1}^{L}\exp(\Theta_{\ell'}^\top \mathbf{x}_{i,j})} - \mathbb{I}(y_{i,j} = \ell).
\end{align*}
```
Note that $`\mathbb{E}[V^{\ell}] = 0`$ and
$`\big|V^{\ell}_{ij}\big| \leq 2`$, which implies $`V`$ is 4
sub-Gaussian. Therefore
``` math
\begin{align*}
    \big\|\nabla_{\ell} {\cal L}_{{\cal S}}(\Theta) \big\|^2_{\Sigma_{{\cal S}}^{-1}} = \frac{1}{n^2} (V^{\ell})^{\top} X \Sigma_{{\cal S}} X^\top V^{\ell} \leq \frac{1}{n} \|V^{\ell}\|^2_2
\end{align*}
```
Using Bernstein’s inequality, with probability $`1-\delta,`$ for some
constant $`C>0`$
``` math
\begin{align*}
    \big\|\nabla_{\ell} {\cal L}_{{\cal S}}(\Theta) \big\|^2_{\Sigma_{{\cal S}}^{-1}} \leq C \; \frac{(d + \log(1/\delta))}{n}
\end{align*}
```
Taking a union bound over all $`\ell \in [L]`$ we have with probability
$`1-\delta`$, for some constant $`C>0`$
``` math
\begin{align*}
    \sup_{\ell \in [L]} \big\|\nabla_{\ell} {\cal L}_{{\cal S}}(\Theta) \big\|^2_{\Sigma_{{\cal S}}^{-1}} \leq C \; \frac{(d + \log(L/\delta))}{n}
\end{align*}
```
which implies we have with probability $`1-\delta`$, for some constant
$`C>0`$
``` math
\begin{align*}
    \sup_{\ell \in [L]} \big\|\nabla_{\ell} {\cal L}_{{\cal S}}(\Theta) \big\|_{\bar{\Sigma}_{{\cal S}}^{-1}} \leq C \; \sqrt{(d + \log(L/\delta))}
\end{align*}
```
 ◻

</div>
