# Adaptive Transport Control for Facial Attribute Editing with ChordEdit

**Tang Xuan Bac, Vo Gia Huy, Le Dai King**  
University of Science, Vietnam National University Ho Chi Minh City

> **Status: Scientific manuscript draft — awaiting approval.** This file is the authoritative prose draft for review, not the final IEEE LaTeX paper. Do not begin Codex-driven visualization, qualitative image selection, LaTeX integration, or report compilation until the manuscript is approved. Figure descriptions below are evidence-selection requirements, not claims that images have already been visually examined. Numerical claims should be preserved when converting to LaTeX; any discrepancy must be surfaced for scientific review rather than silently corrected.

## Abstract

Facial attribute editing requires modifying a requested visual property while preserving the subject's identity and minimizing unintended changes. ChordEdit enables inversion-free editing through a low-energy transport field derived from a pretrained diffusion model, but its default transport parameters are fixed across images and editing tasks. We propose **Adaptive Transport Control (ATC)**, a learned image-conditioned policy that selects ChordEdit's transport strength and effective editing timestep from six configurations without fine-tuning the generator. ATC combines frozen SD-Turbo generation with a separately trained lightweight parameter-selection network. The controller is supervised offline by attribute-correctness and facial-identity measurements and compared against the original ChordEdit configuration and validation-selected fixed policies. Experiments cover 120 held-out CelebA requests spanning eight editing directions, with and without proximal refinement. Automatic evaluation is complemented by a blinded human audit of 144 outputs and a controlled GPU efficiency benchmark. Without refinement, adaptive control achieves 58/120 automatic attribute successes, compared with 56/120 for direction-specific tuning, but yields slightly lower mean ArcFace similarity (0.719 versus 0.727). With refinement, the corresponding success counts are 73/120 and 74/120. Human judgments do not establish a consistent adaptive advantage. Refinement substantially reduces severe visual artifacts but also decreases apparent identity retention. The controller adds approximately 11.4 ms per request and 0.328 GiB of allocated GPU memory on a Tesla T4. These results establish ATC as a practical method for per-image transport selection, while demonstrating that this implementation does not consistently outperform strong validation-tuned fixed baselines.

**Index Terms—** facial attribute editing, ChordEdit, image editing, diffusion models, adaptive parameter selection, identity preservation.

## I. Introduction

Text-guided facial attribute editing aims to modify a specified property of a portrait while preserving the identity and unrelated visual characteristics of its subject. Typical operations include changing hair color, adding eyeglasses, or modifying facial expressions. These objectives can conflict: an editing procedure that conservatively preserves the source image may fail to produce the requested attribute, whereas aggressive editing may alter facial structure or introduce artifacts.

Recent inversion-free editing methods reuse pretrained generative models rather than training a separate transformation network for every editing task. ChordEdit [1] performs latent-space editing using a stabilized transport field constructed from source- and target-conditioned predictions; a follow-up study [2] examined its effective editing timestep. Its optional proximal refinement can further modify the output toward the target description. However, the same transport strength and effective editing timestep are ordinarily applied to different source images and editing requests.

**We introduce Adaptive Transport Control (ATC)** to address this limitation. ATC is a source-image- and direction-conditioned policy trained to select ChordEdit transport parameters before generation, without modifying the pretrained model or performing an expensive per-image action search. Our contribution is the parameter-selection mechanism, not a replacement diffusion backbone or ChordEdit control field.

An adaptive policy is not necessarily preferable to a fixed policy. If useful parameter choices are largely determined by the requested attribute, a validation-tuned direction-specific configuration may capture most of the available benefit. Moreover, an adaptive controller trained using automatic image-quality proxies may learn preferences that do not correspond to human assessments. A meaningful evaluation therefore requires strong fixed baselines and evidence beyond the controller's own training objective.

We develop and train ATC for four CelebA attribute families: hair color, smiling, eyeglasses, and mustache editing. The backbone and evaluation models remain frozen. Only our proposed parameter-selection network is trained.

Our contributions are threefold. **First**, we propose ATC, a lightweight learned method for selecting transport strength and effective timestep from frozen visual features and edit-direction encodings, trained with offline edit-quality supervision without fine-tuning ChordEdit. **Second**, we systematically compare ATC against the original and validation-tuned fixed policies, including direction-specific tuning, under independent refinement conditions. **Third**, we assess the method using held-out automatic scores, a blinded human audit, and controlled GPU latency and memory measurements, documenting both its capabilities and its negative results.

Our results do not demonstrate a consistent advantage for adaptive control. Instead, they reveal that direction-specific tuning is a competitive baseline, that proximal refinement induces a substantial quality–identity trade-off, and that the controller's computational overhead is small relative to the underlying editing pipeline.

## II. Related Work

### A. Facial Attribute Editing

Facial attribute editing has been addressed through learned multi-domain translation, latent manipulation, and text-conditioned generation. StarGAN [3] provided a unified model for multi-domain image translation, while STGAN [4] introduced selective transfer to better preserve unrelated image content. InterFaceGAN [5] uncovered semantic editing directions in learned face GAN latent spaces, and StyleCLIP [6] combined CLIP representations with StyleGAN to enable text-driven editing.

These systems demonstrate that target-attribute manipulation and preservation are competing objectives. Our ATC method addresses this trade-off through a different intervention: it selects an action for an existing frozen ChordEdit transport procedure rather than training a new face generator or modifying GAN latents.

### B. Diffusion-Based Image Editing and ChordEdit

Latent diffusion models [7] enable efficient text-conditioned image generation, while adversarial diffusion distillation [8] enables few-step generation in the family of methods underlying SD-Turbo. Other image-editing methods include the instruction-following InstructPix2Pix [9], cross-attention-based Prompt-to-Prompt [10], and inversion-based Null-text Inversion [11]. InfEdit [12] and FlowEdit [13] instead pursue inversion-free editing, avoiding explicit recovery of a complete generative trajectory.

ChordEdit [1] constructs a low-energy latent transport field from pretrained source- and target-conditioned predictions, optionally followed by proximal refinement. Li et al. [2] analyzed the effective timestep and possible simplifications of ChordEdit's control field. Although these works motivate varying transport parameters, their results do not establish the benefit of a learned per-image selection policy.

**ATC is our proposed extension of ChordEdit's parameter-selection mechanism:** it learns which existing transport strength and effective timestep to apply to a particular source portrait and requested edit. The ChordEdit field, backbone, and proximal operation themselves are unchanged.

### C. Automatic Evaluation and Its Limitations

CLIP [14] supplies transferable visual representations used in our controller and attribute evaluator. FaceNet [15] helped establish face-embedding similarity as a metric-learning approach to identity comparison; ArcFace [16] uses an additive angular-margin objective for discriminative facial identity embeddings. These representations enable scalable evaluation, but their scores do not constitute perceptual ground truth.

This matters because the same class of automatic scores supplies ATC's offline supervision and held-out evaluation. Improvements could reflect genuine editing quality, evaluator preferences, or both. We therefore additionally use blinded human judgments and report agreement and disagreements between measurement sources.

## III. Methodology

### A. Frozen ChordEdit Backbone

Let $x$ denote a source portrait and $c_s,c_t$ its source and target text prompts. A frozen variational autoencoder encodes the image into latent representation $z_0=E(x)$.

For normalized noise level $r$, ChordEdit constructs

$$
z_r=\alpha_r z_0+\sigma_r\epsilon,\qquad \epsilon\sim\mathcal N(0,I).
$$

Using the pretrained noise prediction model $\hat\epsilon_\theta$, the predicted clean latent conditioned on prompt $c$ is

$$
P_\theta(z_r,r,c)=\frac{z_r-\sigma_r\hat\epsilon_\theta(z_r,r,c)}{\alpha_r}.
$$

The source–target residual is defined by

$$
R_\theta(z_0,r)=P_\theta(z_r,r,c_t)-P_\theta(z_r,r,c_s),
$$

where the source and target predictions use the same noise realization.

Following the ChordEdit formulation used in our implementation, the stabilized control field with effective timestep $\tau$ and offset $\delta$ is

$$
\hat u_\theta(z_0;\tau,\delta)
=\frac{(\tau+\delta)R_\theta(z_0,\tau)+\delta R_\theta(z_0,\tau+\delta)}{\tau+2\delta}.
$$

The transported latent is

$$
z_{\mathrm{tr}}=z_0+\lambda\hat u_\theta(z_0;\tau,\delta),
$$

where $\lambda$ controls transport strength.

The released default corresponds to $(\lambda,\tau)=(1.0,0.75)$ with $\delta=0.15$. We retain the pretrained SD-Turbo components, ChordEdit scheduler, and original time-indexing implementation throughout the study.

### B. Transport Policies and Proposed Adaptive Selection

We examine four transport-selection strategies.

**Original ChordEdit** uses the published default parameters for every request.

**Global tuning** selects one parameter pair that maximizes mean validation utility across all attribute directions.

**Direction-specific tuning** independently selects a parameter pair for each of the eight editing directions using the corresponding validation examples.

**Proposed Adaptive Transport Control (ATC)** predicts a parameter pair from the source portrait and editing direction, as detailed below.

The shared action space is

$$
\mathcal A=\{0.5,0.7,1.0\}\times\{0.65,0.75\},\qquad|\mathcal A|=6.
$$

All strategies operate on the same frozen ChordEdit backbone and use the same parameter grid.

The global validation-selected policy coincides with the original default $(1.0,0.75)$. Consequently, its generated outputs and automatic quality measurements are identical to those of original ChordEdit. We retain this result for completeness but do not treat global tuning as an independent improvement.

### C. Proposed ATC Controller Architecture

ATC uses a frozen CLIP ViT-B/32 image encoder [14] and an eight-dimensional one-hot representation of the requested editing direction.

For source image $x$ and edit direction $d$, the input is

$$
h(x,d)=[\operatorname{normalize}(f_I(x));e_d],
$$

where $f_I(x)\in\mathbb R^{512}$ is the projected CLIP image representation and $e_d\in\{0,1\}^{8}$ is the direction encoding.

A multilayer perceptron with two hidden layers of 128 units, ReLU activations, and dropout probability 0.1 maps the resulting 520-dimensional feature vector to six action logits. The chosen action is the highest-scoring output.

Unlike the initial proposal, the implemented controller does not include an explicit difference between target and source text embeddings. The editing request is represented through the direction encoding instead.

The controller is evaluated once per source request; its selected transport action is reused for both refinement conditions. No per-image candidate grid search is performed at inference time.

### D. Offline Supervision for the Proposed Controller

For each training request $i$, we generate candidate edits using all six actions under both refinement conditions. Each candidate is scored by a frozen attribute classifier and an ArcFace identity evaluator.

Let $p_i^{(r)}(a)$ denote the predicted probability of the target attribute being present for action $a$ and refinement condition $r\in\{0,1\}$. Let $\theta_d$ be the frozen attribute threshold for the requested direction.

Automatic attribute success is determined by the desired target state. For attribute addition, success requires $p_i^{(r)}(a)\geq\theta_d$; for attribute removal, success requires $p_i^{(r)}(a)<\theta_d$.

A signed confidence margin is computed relative to the appropriate threshold:

$$
m_i^{(r)}(a)=
\begin{cases}
\dfrac{p_i^{(r)}(a)-\theta_d}{1-\theta_d}, &\text{attribute presence},\\[6pt]
\dfrac{\theta_d-p_i^{(r)}(a)}{\theta_d}, &\text{attribute absence}.
\end{cases}
$$

The margin is clipped to $[-1,1]$.

For a valid source–output face pair, identity similarity is the cosine similarity between normalized ArcFace embeddings,

$$
s_i^{(r)}(a)=\phi(x_i)^\top\phi(y_i^{(r)}(a)).
$$

The implemented candidate utility is

$$
U_i^{(r)}(a)=\mathbf1[\text{attribute success}]+0.25m_i^{(r)}(a)+0.5\operatorname{clip}(s_i^{(r)}(a),0,1).
$$

Candidates with unusable face detections receive utility $-1$; generation failures receive utility $-2$. No synthetic identity similarity is assigned to failed detections.

To train one controller for both refinement conditions, the two utilities are averaged:

$$
\bar U_i(a)=\frac{U_i^{(0)}(a)+U_i^{(1)}(a)}2.
$$

Instead of choosing only the highest-scoring candidate, ATC uses a soft supervision distribution over actions. This is analogous to soft-target matching in knowledge distillation [17], except that our target distribution is constructed from measured edit utilities rather than output by a separately trained teacher network:

$$
p_i^*(a)=\frac{\exp(\bar U_i(a)/T)}{\sum_{b\in\mathcal A}\exp(\bar U_i(b)/T)},\qquad T=0.25.
$$

The controller parameters $\psi$ minimize

$$
\mathcal L(\psi)=\frac1N\sum_{i=1}^N D_{\mathrm{KL}}\left(p_i^*\;\|\;\pi_\psi(\cdot\mid h_i)\right).
$$

Only the MLP is optimized. The image encoder, diffusion backbone, VAE, text encoder, and automatic evaluators remain frozen.

### E. Optional Proximal Refinement

We evaluate refinement as an independent binary factor. Given transported latent $z_{\mathrm{tr}}$, the unrefined output is

$$
y^{(0)}=D(z_{\mathrm{tr}}).
$$

For refinement, the transported latent is perturbed at the fixed cleanup timestep $t_c=0.30$, followed by target-conditioned prediction:

$$
z_c=\alpha_{t_c}z_{\mathrm{tr}}+\sigma_{t_c}\epsilon',
\qquad y^{(1)}=D(P_\theta(z_c,t_c,c_t)).
$$

Each transport-selection policy uses the same selected parameters for refinement-on and refinement-off outputs. This permits comparison of the refinement step without changing the parameter-selection strategy.

**Figure 1 — Required evidence:** A complete pipeline diagram showing source image, frozen CLIP features, direction encoding, MLP action prediction, six-action transport selection, frozen ChordEdit generation, and optional refinement. Distinguish trainable from frozen components.

## IV. Experimental Setup

### A. Dataset and Editing Tasks

We use aligned CelebA [18] portraits and their official train, validation, and test partitions. The study covers four attribute families and eight editing directions: black-to-blond hair, brown-to-blond hair, smile addition/removal, eyeglasses addition/removal, and mustache addition/removal.

The experiment uses 400 training requests, 80 validation requests, and 120 held-out test requests. Requests are balanced across directions, yielding 50 training, 10 validation, and 15 test requests per direction.

Source eligibility is checked against CelebA attribute annotations. The request manifests preserve source identifiers, split membership, directions, and frozen prompt definitions. Source images are converted to RGB and processed using ChordEdit's centered 512-by-512 input transformation.

All main generation experiments use seed 42, a single noise sample, one transport step, and FP32 model execution.

The training and validation candidate grids contain 4,800 and 960 generated outputs, respectively. The held-out evaluation contains four policies under two refinement conditions, or 960 scheduled outputs. Because the globally tuned parameters equal the original defaults, those two policies also provide an exact-output reproducibility check.

### B. Training and Model Selection

The controller is trained with AdamW [19] using learning rate $10^{-3}$, weight decay $10^{-4}$, batch size 64, and a maximum of 100 epochs. Early stopping uses validation KL divergence with patience 10.

The selected checkpoint is from epoch 12, with best validation KL divergence 0.231018.

The fixed direction-specific configurations are selected using their respective validation groups of 10 requests. This relatively small validation allocation is a potential source of selection variance.

The tuned policies, controller checkpoint, and automatic evaluator are frozen before held-out test evaluation.

### C. Automatic Evaluation

Target-attribute correctness is measured using a frozen CLIP-based linear attribute classifier with validation-fixed thresholds. The primary reported statistic is the number of outputs classified as satisfying the requested target attribute.

Identity preservation is measured using ArcFace cosine similarity between source and edited faces. When either image lacks a usable detected face, the pair is excluded from the cosine mean and the detection failure is reported separately.

These quantities provide complementary information but should not be collapsed into a single notion of successful editing. In particular, high identity similarity can result from an output that barely changes the source and fails the requested edit.

### D. Blinded Human Audit

A fixed subset of 24 held-out requests, three per editing direction, was selected independently of the automatic scores.

Two raters independently assessed 144 outputs from the original, direction-specific, and adaptive policies, each with refinement disabled and enabled. Method labels were concealed and presentation order randomized.

Each output was assessed for target-attribute correctness (yes/no), apparent identity preservation (retained/changed/uncertain), and visual artifacts (none/minor/severe).

A third teammate adjudicated disputed judgments while preserving the independent ratings. The 144 output items yielded 288 initial rating records, with disagreements on 59 image items involving 69 individual judgment fields.

### E. Efficiency Benchmark

A separate controlled efficiency experiment was conducted on a Tesla T4 GPU with Python 3.13.16, PyTorch 2.11.0+cu130, and FP32 execution.

For each of the original, direction-specific, and adaptive policies, the benchmark used the same 120 test requests, both refinement conditions, four warm-up iterations, and two timed repetitions.

CUDA synchronization was performed around measured execution. Source-image loading, output file writing, and offline evaluator execution were excluded from pipeline timings, while pipeline output construction was included.

For the adaptive method, CLIP feature extraction and MLP prediction were measured separately. Memory was reported using peak PyTorch-allocated GPU memory, including resident model parameters.

## V. Results

### A. Automatic Editing Performance

Table I summarizes the held-out automatic evaluation.

**Table I. Automatic attribute success and ArcFace identity similarity on 120 test requests per condition.**

| Policy | Refinement | Attribute success | ArcFace cosine |
|---|---|---:|---:|
| Original | Off | 57/120 (47.5%) | 0.646 |
| Original | On | 74/120 (61.7%) | 0.309 |
| Global tuned | Off | 57/120 (47.5%) | 0.646 |
| Global tuned | On | 74/120 (61.7%) | 0.309 |
| Direction-specific | Off | 56/120 (46.7%) | 0.727 |
| Direction-specific | On | 74/120 (61.7%) | 0.339 |
| Adaptive | Off | 58/120 (48.3%) | 0.719 |
| Adaptive | On | 73/120 (60.8%) | 0.341 |

*ArcFace means use valid detected face pairs: 120 pairs for every refinement-off row, 119 pairs for Original/Global and Adaptive with refinement, and 120 pairs for Direction-specific with refinement.*

Without refinement, direction-specific tuning increases mean ArcFace similarity from 0.646 to 0.727 relative to original ChordEdit, but its automatic attribute success decreases from 57 to 56 requests. The adaptive controller achieves 58 successes, two more than direction-specific tuning, while obtaining slightly lower ArcFace similarity (0.719 versus 0.727).

With refinement enabled, original and direction-specific policies achieve 74 successes, while the adaptive controller achieves 73. ArcFace means are 0.309, 0.339, and 0.341, respectively. The differences between the two tuned policies are therefore small.

These aggregate results do not establish that adaptive selection improves the attribute–identity trade-off. Differences of one or two successes among 120 requests are especially limited evidence, and the ArcFace measurements remain perceptual proxies.

**Figure 2 — Required evidence:** Paired attribute-success versus ArcFace-similarity comparison showing all four policies under both refinement conditions; annotate global policy's coincidence with original.

### B. Dependence on Editing Direction

Results vary substantially across the eight editing directions.

Eyeglasses addition is comparatively successful: all four methods achieve at least 13/15 successes without refinement and 14/15 with refinement. In contrast, eyeglasses removal records zero automatic successes out of 15 for every method and both refinement conditions.

This failure illustrates the limitations of interpreting identity similarity alone. For eyeglasses removal without refinement, direction-specific tuning obtains mean ArcFace similarity 0.930, compared with 0.667 for original ChordEdit, while neither policy succeeds in removing the target attribute according to the classifier. The greater similarity therefore cannot be interpreted as improved editing performance.

The adaptive controller achieves five automatic successes for mustache removal without refinement, compared with three for both original and direction-specific tuning. However, the advantage does not persist under refinement: adaptive achieves 8/15 compared with 9/15 for the fixed baselines.

Black-to-blond hair editing is also difficult, with zero automatic successes without refinement and five with refinement for the original and direction-specific policies, matched by the adaptive policy on this direction.

These cases suggest that task difficulty and the quality of the underlying editing trajectory can dominate parameter selection. Adjusting transport strength and timestep cannot necessarily resolve a failure mode shared by the available candidate actions.

### C. Learned Action Selection

The controller selects all six available actions over the held-out test set, but the distribution is strongly concentrated.

The original default $(1.0,0.75)$ is selected for 69/120 requests (57.5%), and $(1.0,0.65)$ for another 24/120 (20.0%). The remaining four actions collectively account for 27 requests.

Within several editing directions, the controller produces different parameter choices for different images, demonstrating input-dependent decisions. However, the predominance of two configurations and the similarity between adaptive and direction-specific results indicate that this conditional flexibility does not reliably translate into measurable editing gains.

### D. Blinded Human Evaluation

Table II presents the adjudicated human evaluations.

**Table II. Human audit results. Each row contains 24 blinded outputs.**

| Policy | Refine | Correct attribute | Identity retained | Severe artifacts | Joint satisfactory |
|---|---|---:|---:|---:|---:|
| Original | Off | 12 | 16 | 20 | 2 |
| Original | On | 18 | 10 | 3 | 6 |
| Direction-specific | Off | 12 | 17 | 13 | 6 |
| Direction-specific | On | 17 | 11 | 2 | 5 |
| Adaptive | Off | 12 | 17 | 16 | 3 |
| Adaptive | On | 18 | 11 | 2 | 6 |

*Joint satisfactory denotes attribute correctness, retained apparent identity, and no severe artifacts simultaneously.*

The human audit provides a different perspective from the automatic measurements.

First, refinement consistently reduces severe artifacts. For original ChordEdit, severe-artifact judgments fall from 20/24 without refinement to 3/24 with refinement. Direction-specific tuning decreases from 13/24 to 2/24, and adaptive control from 16/24 to 2/24.

Second, this improvement is accompanied by lower apparent identity preservation. Original ChordEdit falls from 16 retained-identity judgments to 10; both direction-specific and adaptive policies fall from 17 to 11.

Third, adaptive control does not consistently outperform direction-specific tuning. Without refinement, the direction-specific policy has six joint-satisfactory outputs, compared with three for adaptive control. With refinement, their counts are five and six, respectively.

Although these differences are informative descriptively, the audit contains only three requests per direction and does not support strong method-superiority claims.

**Figure 3 — Required evidence:** Human-audit comparison of correctness, retained identity, and severe-artifact rates by method and refinement condition. Emphasize the refinement trade-off instead of ranking methods by a single aggregate score.

### E. Inter-Rater Reliability and Evaluator Agreement

Using Cohen's kappa for categorical inter-rater agreement [20], we found that before adjudication agreement between the two original raters was 95.1% for attribute correctness, 68.1% for apparent identity, and 88.9% for artifact severity. The corresponding Cohen's kappa coefficients were 0.897, 0.449, and 0.822.

Thus, attribute correctness and artifact severity were rated with substantially greater consistency than apparent identity preservation. The comparatively low identity agreement limits the precision of conclusions based on small differences in retained-identity counts.

We also compared the automatic attribute classifier with the adjudicated human correctness labels on the same 144 outputs. The classifier agreed with the human labels on 127/144 items (88.2%; Cohen's kappa 0.764). There were 17 cases judged correct by humans but rejected by the classifier, and no cases judged incorrect by humans but accepted by the classifier.

These disagreements were concentrated in hair-color and smiling edits. Many involved outputs that were identical across multiple policies, so the 17 disagreements should not be treated as 17 independent image-level failures.

ArcFace cosine also tracked apparent human identity retention at an aggregate level: human-retained outputs had higher mean similarity than uncertain or changed outputs. Nevertheless, refinement condition affects both ArcFace scores and the distribution of human identity judgments. This prevents a pooled association from establishing a refinement-independent calibration of identity quality.

The audit therefore supports using automatic measurements for scalable comparison while cautioning against treating them as definitive ground truth.

### F. Computational Efficiency

Table III reports the controlled efficiency benchmark.

**Table III. Mean pipeline inference latency and peak allocated GPU memory on Tesla T4.**

| Policy | Refine off (s) | Refine on (s) | Peak memory (GiB) |
|---|---:|---:|---:|
| Original | 2.749 | 3.082 | 5.787 |
| Direction-specific | 2.744 | 3.080 | 5.787 |
| Adaptive | 2.750 | 3.082 | 6.115 |

*Pipeline latency excludes controller inference. Each condition contains 240 measurements from 120 requests and two repetitions.*

The three policies have nearly identical ChordEdit execution times. The small millisecond-scale differences should not be interpreted as meaningful computational advantages because the policies were benchmarked in sequential rather than randomized interleaved runs.

Enabling refinement adds approximately 0.33 seconds per generated output, corresponding to an increase of about 12% over non-refined inference.

The adaptive controller adds a mean of 10.87 ms for CLIP feature extraction and 0.54 ms for MLP prediction, totaling 11.42 ms per request. This overhead is incurred once when producing the two refinement conditions for the same source request.

Including controller overhead, generating both adaptive outputs requires approximately 5.844 seconds per source request, compared with 5.824 seconds for direction-specific tuning. The difference is approximately 19 ms, or 0.33%.

Peak allocated GPU memory increases from 5.787 GiB for fixed policies to 6.115 GiB for adaptive control, an increase of approximately 0.328 GiB (5.7%). This reflects the additional resident feature-extraction and controller components rather than a larger ChordEdit transport computation.

The measured overhead suggests that adaptive parameter selection is computationally feasible on the tested GPU. Whether this extra cost is worthwhile depends on an improvement in editing quality, which the present experiments do not consistently demonstrate.

## VI. Discussion

### A. What Does the Proposed Controller Learn?

ATC learns a nonconstant policy and chooses different actions for some images even within the same edit direction. This is a concrete methodological capability, but the additional flexibility does not establish a consistent performance advantage.

On automatic attribute success, adaptive control is ahead of direction-specific tuning by two requests without refinement and behind by one request with refinement. Their average ArcFace scores are similarly close. The human audit does not resolve this ambiguity in favor of adaptive control.

A plausible explanation is that the strongest transport actions for many requests are already captured by direction-level tuning. Another possibility is that the CLIP representation and small training set are insufficient for learning robust image-specific preferences. The current experiments do not isolate these explanations.

The controller's training target also combines imperfect attribute and identity proxies. Consequently, the learned action ranking may favor evaluator-specific trade-offs rather than perceptual improvements.

We therefore distinguish the methodological contribution—a feasible, lightweight learned policy for transport-parameter selection—from the unestablished claim that the extra complexity improves editing quality over strong fixed policies.

### B. Refinement Changes the Failure Profile

Across all policies, proximal refinement generally increases automatic attribute success while reducing ArcFace similarity. In the human audit, refinement strongly reduces severe visual artifacts but also reduces the number of outputs judged to retain apparent identity.

This reveals an important distinction between three desirable outcomes: satisfying the requested attribute, retaining the subject's identity, and producing an artifact-free image. These outcomes do not necessarily move together.

In particular, an output can be visually cleaner after refinement yet differ more from the source person's appearance. Conversely, an unrefined output can preserve the source face more closely while containing severe artifacts or failing the requested edit.

For face-editing applications, a single classifier score or identity similarity value is therefore insufficient to characterize overall quality.

### C. Limits of Transport Parameter Selection

The failure to remove eyeglasses across all candidate policies is a concrete example of a limitation shared by the available transport actions.

For such requests, reducing transport strength may improve ArcFace similarity without producing the desired modification. An automatic utility containing both attribute correctness and identity similarity can still rank these outputs differently, but it cannot create an effective edit if none of the candidate actions succeeds.

This suggests that improving adaptive selection alone may have limited value when the action space does not contain sufficiently capable editing trajectories.

Our experiments do not establish whether a broader parameter space, alternative control field, or additional conditioning would resolve this issue.

### D. Limitations and Reproducibility

Several limitations affect interpretation.

**Dataset and scope.** All experiments use CelebA and a single frozen SD-Turbo backbone. CelebA's limited image resolution, attribute-label imperfections, and demographic characteristics may influence results. Cross-backbone transfer and evaluation on more diverse facial datasets were not tested. Image overlap between the official partitions is controlled by the recorded manifests, but identity overlap was not independently established using CelebA identity annotations.

**Statistical precision.** The held-out experiment contains 15 requests per direction and uses a single generation seed. The manual audit contains only three requests per direction. Small differences between methods should not be interpreted as conclusive evidence of generalization or statistical superiority.

**Proxy measurements.** The frozen attribute classifier and ArcFace evaluator are imperfect proxies. Their limitations are particularly consequential because the same types of measurements also supervise the controller. Human identity judgments showed only moderate inter-rater reliability.

**Repeated outputs.** Many outputs are identical between the adaptive and direction-specific methods. Across the audit, some visually identical images also received differing identity or artifact judgments, providing further evidence of measurement noise.

**Design changes from the proposal.** The implemented fixed policy is selected per editing direction rather than per attribute family. The controller uses CLIP image features and direction one-hot encoding without an explicit source–target text-embedding difference. The timestep grid uses $\{0.65,0.75\}$ rather than the initial illustrative $\{0.70,0.75\}$. These choices were frozen before final test evaluation and are documented to distinguish the executed experiment from the proposed design.

**Efficiency measurement.** GPU timings describe warmed inference in one software and hardware configuration. Peak allocated PyTorch memory is not equivalent to total physical VRAM usage. Benchmark runs were sequential, and loading time, storage I/O, and evaluator execution were excluded.

Finally, facial image manipulation raises concerns about consent, privacy, representation, and misuse. Prior work documented demographic performance disparities in commercial facial-analysis systems [21], motivating caution about subgroup reliability; those findings do not directly quantify bias in our ArcFace evaluator. The project uses CelebA for controlled academic evaluation; it does not establish that the system is suitable for identity-sensitive or deployment-critical applications. The release should contain permissible code, configurations, aggregated results, and derived visualizations only where compatible with dataset terms, rather than redistributing private face data or audit decoding keys.

## VII. Conclusion

We introduced **Adaptive Transport Control (ATC)**, a learned image-conditioned method for selecting ChordEdit transport parameters without fine-tuning the pretrained generator. The controller learned nonconstant parameter choices and imposed only a small latency overhead, but it did not consistently outperform a simpler validation-tuned direction-specific policy.

The most pronounced experimental effect came from proximal refinement, which improved target-attribute success and reduced severe visual artifacts while lowering automatic and human-assessed identity preservation. Difficult cases such as eyeglasses removal further demonstrated that preserving the source image and successfully performing the requested edit are distinct objectives.

Our proposed adaptive transport-selection method is computationally practical and makes image-dependent decisions, but the tested controller does not establish a better editing–preservation trade-off than well-tuned fixed alternatives. Future work should determine when image-level adaptation provides information beyond editing direction, improve the reliability of candidate-quality supervision, and investigate whether richer transport actions can overcome failures shared by all current configurations.

## References

[1] L. Lu, X. Chen, M. Guo, S. Li, J. Wang, and Y. Shi, “ChordEdit: One-step low-energy transport for image editing,” in *Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR)*, pp. 14398–14407, 2026. https://openaccess.thecvf.com/content/CVPR2026/html/Lu_ChordEdit_One-Step_Low-Energy_Transport_for_Image_Editing_CVPR_2026_paper.html.

[2] M. Li, J. Moebel, and M. Wang, “Rethinking one-step image editing through ChordEdit: Reproduction, simplification, and new insights,” *arXiv:2606.14042*, 2026. https://arxiv.org/abs/2606.14042.

[3] Y. Choi *et al.*, “StarGAN: Unified generative adversarial networks for multi-domain image-to-image translation,” in *Proc. IEEE Conf. Computer Vision and Pattern Recognition (CVPR)*, pp. 8789–8797, 2018.

[4] M. Liu *et al.*, “STGAN: A unified selective transfer network for arbitrary image attribute editing,” in *Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR)*, pp. 3673–3682, 2019.

[5] Y. Shen, J. Gu, X. Tang, and B. Zhou, “Interpreting the latent space of GANs for semantic face editing,” in *Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR)*, 2020. https://arxiv.org/abs/1907.10786.

[6] O. Patashnik, Z. Wu, E. Shechtman, D. Cohen-Or, and D. Lischinski, “StyleCLIP: Text-driven manipulation of StyleGAN imagery,” in *Proc. IEEE/CVF Int. Conf. Computer Vision (ICCV)*, pp. 2085–2094, 2021. https://doi.org/10.1109/ICCV48922.2021.00209.

[7] R. Rombach, A. Blattmann, D. Lorenz, P. Esser, and B. Ommer, “High-resolution image synthesis with latent diffusion models,” in *Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR)*, 2022. https://arxiv.org/abs/2112.10752.

[8] A. Sauer, D. Lorenz, A. Blattmann, and R. Rombach, “Adversarial diffusion distillation,” in *Proc. European Conf. Computer Vision (ECCV)*, 2024. https://doi.org/10.1007/978-3-031-73016-0_6.

[9] T. Brooks, A. Holynski, and A. A. Efros, “InstructPix2Pix: Learning to follow image editing instructions,” in *Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR)*, 2023. https://arxiv.org/abs/2211.09800.

[10] A. Hertz, R. Mokady, J. Tenenbaum, K. Aberman, Y. Pritch, and D. Cohen-Or, “Prompt-to-Prompt image editing with cross-attention control,” in *Proc. Int. Conf. Learning Representations (ICLR)*, 2023. https://arxiv.org/abs/2208.01626.

[11] R. Mokady, A. Hertz, K. Aberman, Y. Pritch, and D. Cohen-Or, “Null-text inversion for editing real images using guided diffusion models,” in *Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR)*, pp. 6038–6047, 2023. https://doi.org/10.1109/CVPR52729.2023.00585.

[12] S. Xu, Y. Huang, J. Pan, Z. Ma, and J. Chai, “Inversion-free image editing with language-guided diffusion models,” in *Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR)*, 2024. https://doi.org/10.1109/CVPR52733.2024.00903.

[13] V. Kulikov, M. Kleiner, I. Huberman-Spiegelglas, and T. Michaeli, “FlowEdit: Inversion-free text-based editing using pre-trained flow models,” in *Proc. IEEE/CVF Int. Conf. Computer Vision (ICCV)*, 2025. https://doi.org/10.1109/ICCV51701.2025.01834.

[14] A. Radford *et al.*, “Learning transferable visual models from natural language supervision,” in *Proc. 38th Int. Conf. Machine Learning (ICML)*, pp. 8748–8763, 2021.

[15] F. Schroff, D. Kalenichenko, and J. Philbin, “FaceNet: A unified embedding for face recognition and clustering,” in *Proc. IEEE Conf. Computer Vision and Pattern Recognition (CVPR)*, 2015. https://doi.org/10.1109/CVPR.2015.7298682.

[16] J. Deng, J. Guo, N. Xue, and S. Zafeiriou, “ArcFace: Additive angular margin loss for deep face recognition,” in *Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR)*, pp. 4690–4699, 2019.

[17] G. Hinton, O. Vinyals, and J. Dean, “Distilling the knowledge in a neural network,” *NIPS Deep Learning and Representation Learning Workshop*, 2015. https://arxiv.org/abs/1503.02531.

[18] Z. Liu, P. Luo, X. Wang, and X. Tang, “Deep learning face attributes in the wild,” in *Proc. IEEE Int. Conf. Computer Vision (ICCV)*, pp. 3730–3738, 2015.

[19] I. Loshchilov and F. Hutter, “Decoupled weight decay regularization,” in *Proc. Int. Conf. Learning Representations (ICLR)*, 2019. https://openreview.net/forum?id=Bkg6RiCqY7.

[20] J. Cohen, “A coefficient of agreement for nominal scales,” *Educational and Psychological Measurement*, vol. 20, no. 1, pp. 37–46, 1960. https://doi.org/10.1177/001316446002000104.

[21] J. Buolamwini and T. Gebru, “Gender shades: Intersectional accuracy disparities in commercial gender classification,” in *Proc. 1st Conf. Fairness, Accountability and Transparency*, PMLR, vol. 81, pp. 77–91, 2018. https://proceedings.mlr.press/v81/buolamwini18a.html.

---

## Codex handoff requirements — execute **only after user approval**

1. Use the existing IEEE conference template in this repository: reports/paper/conference_101719.tex and IEEEtran.cls. Keep the final LaTeX source and generated non-sensitive figures within reports/paper/; do not create or deliver a ZIP.
2. Convert the approved prose faithfully to IEEE LaTeX, checking citations, equation syntax, table labels and units, and compilation. Do not silently rewrite scientific conclusions.
3. Generate reproducible quantitative plots directly from the committed measurements and documented aggregate human-audit results. Keep scripts and figure provenance. Do not commit private audit keys, decoding maps, raw ratings, or source portraits.
4. **Inspect actual image outputs**, not only automatic metrics. Select representative qualitative cases to substantiate specific textual claims: (a) refinement reduces severe artifacts but may alter apparent identity, (b) eyeglasses removal fails despite high ArcFace similarity, (c) adaptive and direction-specific successes and failures, and (d) instances where methods produce identical outputs. Report sample IDs and explain selection rationale. Do not cherry-pick successes or present byte-identical images as independent improvements.
5. Check dataset redistribution permissions before adding qualitative face examples to public Git history. Keep restricted inputs local and integrate figures only through an authorized mechanism.
6. Compile and review the generated PDF for overflow, fonts, readability, two-column figure placement, reference resolution, table integrity, and consistency with approved evidence. Return discrepancies for scientific review.
