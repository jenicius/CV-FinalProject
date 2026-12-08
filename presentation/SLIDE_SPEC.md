# Slide Specification — Adaptive Transport Control for Facial Attribute Editing with ChordEdit

**Status:** Approved scientific presentation content for Codex implementation; PowerPoint not yet generated.  
**Source of truth:** \`reports/paper/main.tex\` and its compiled paper, verified experimental reports, and committed measurement records.  
**Target output:** Editable 16:9 \`.pptx\` under \`presentation/\`.  
**Visual style:** Minimalist research presentation: off-white/white background, dark typography, one restrained blue accent, generous whitespace, no ornamental illustrations. Favor large readable equations, original diagrams, concise conclusions, and actual experiment images.

## Narrative and boundaries

The talk should communicate:

**Problem → ChordEdit transport → our proposed ATC policy → offline supervision and optimization → matched experiments → honest results and limitations.**

ATC is **our proposed methodological contribution**, not a preexisting method merely being evaluated. It selects parameters of the frozen ChordEdit pipeline; it does not introduce a new transport field or fine-tune the generator. Its implementation is computationally feasible but does **not** consistently outperform strong validation-tuned direction-specific actions.

The slides should be scientifically rigorous, but **not** reproduce the paper's appendix, extensive implementation details, or proofs. Use 16 core slides; avoid extra slides unless absolutely necessary for legibility. Preserve all numerical and methodological qualifications from the paper. Never invent data, examples, statistical significance, or citations.

---

## Slide 1 — Title

**Adaptive Transport Control for Facial Attribute Editing with ChordEdit**

Tang Xuan Bac · Vo Gia Huy · Le Dai King  
University of Science, Vietnam National University Ho Chi Minh City

**Layout:** Sparse title. At most one restrained, authorized source/edit example, with no qualitative claim implied by its mere appearance.

## Slide 2 — Facial Attribute Editing Has Competing Objectives

**Takeaway:** A good edit changes the target attribute while preserving identity and avoiding severe artifacts.

Three objectives:
- Target attribute correctness
- Facial identity preservation
- Visual quality

**Suggested evidence:** One source portrait and contrasting outputs selected from the already audited test results. The visual examples must actually illustrate the trade-off.

**Presenter emphasis:** High identity similarity may merely indicate that an edit did not happen; a stronger edit may damage identity or introduce artifacts.

## Slide 3 — ChordEdit Builds a Source–Target Transport Direction

Let \(x\) be a source image, \(z_0=E(x)\) its frozen-VAE latent, and \(c_s,c_t\) the source/target prompts.

At normalized timestep \(t\), with the **same noise realization** for both prompts,

\[
z_t=\alpha_t z_0+\sigma_t\epsilon,\qquad \epsilon\sim\mathcal N(0,I).
\]

The pretrained noise predictor yields the clean-latent estimate:

\[
P_\theta(z_t,t,c)=
\frac{z_t-\sigma_t\hat\epsilon_\theta(z_t,t,c)}{\alpha_t}.
\]

The source–target residual is

\[
\boxed{
R_\theta(z_0,t)=P_\theta(z_t,t,c_t)-P_\theta(z_t,t,c_s).
}
\]

**Intuition:** Evaluate the same noisy latent conditioned on the two prompts; subtract their predictions to obtain an editing direction.

**Visual:** Two frozen, prompt-conditioned branches into a subtraction. Do not include a derivation of diffusion training.

## Slide 4 — Two Parameters Control ChordEdit's Edit

The implementation's stabilized ChordEdit field is

\[
\hat u_\theta(z_0;\tau,\delta)=
\frac{(\tau+\delta)R_\theta(z_0,\tau)+
\delta R_\theta(z_0,\tau+\delta)}
{\tau+2\delta}.
\]

The transported latent is

\[
\boxed{z_{\mathrm{tr}}=z_0+\lambda\hat u_\theta(z_0;\tau,\delta).}
\]

- \(\lambda\): transport strength
- \(\tau\): effective editing timestep
- \(\delta=0.15\): fixed offset

**Original default:** \((\lambda,\tau)=(1.0,0.75)\).

**Motivation:** Holding \(\lambda,\tau\) constant for all faces and directions is a design choice, not a theorem of optimality. ATC learns a conditional selection rule.

**Visual:** Minimal transport arrow annotated with the two selected parameters; ideally show distinct observed outputs at two candidate settings.

## Slide 5 — Our Method: Adaptive Transport Control (ATC)

**Takeaway:** A lightweight network chooses a transport action from the source portrait and editing direction.

Controller features:

\[
h(x,d)=
\left[
\frac{f_I(x)}{\|f_I(x)\|_2};e_d
\right]\in\mathbb R^{520},
\]

where \(f_I(x)\in\mathbb R^{512}\) is the projected frozen CLIP ViT-B/32 image embedding and \(e_d\in\{0,1\}^8\) encodes the edit direction.

The **proposed** action policy is

\[
\boxed{
a^*(x,d)=\arg\max_{a\in\mathcal A}\pi_\psi(a\mid h(x,d)).
}
\]

The discrete action set is

\[
\mathcal A=\{0.5,0.7,1.0\}\times\{0.65,0.75\},
\qquad |\mathcal A|=6.
\]

**Architecture:** 520 → 128 → 128 → 6 logits, ReLU + dropout during training, argmax at inference.

**Visual:** Frozen CLIP encoder + one-hot direction → trainable MLP → selected \((\lambda,\tau)\) → frozen ChordEdit. Differentiate trainable and frozen components explicitly.

**Takeaway:** No backbone fine-tuning or six-action search at inference.

## Slide 6 — Define a Utility for Every Candidate Action

For training request \(i\), action \(a\), refinement state \(r\in\{0,1\}\):

Automatic attribute success:

\[
A_i^{(r)}(a)=
\mathbf 1[\text{target attribute satisfies the frozen threshold rule}].
\]

ArcFace cosine:

\[
s_i^{(r)}(a)=\phi(x_i)^\top\phi(y_i^{(r)}(a)).
\]

The **implemented valid-face utility** is

\[
\boxed{
U_i^{(r)}(a)=A_i^{(r)}(a)+
0.25\,m_i^{(r)}(a)+
0.5\,\operatorname{clip}(s_i^{(r)}(a),0,1).
}
\]

Here \(m_i^{(r)}(a)\in[-1,1]\) is a clipped, signed, threshold-normalized attribute confidence margin. It changes sign on opposite sides of the desired target threshold. The classifier and ArcFace model are frozen.

**Failure handling:** An unusable face pair has utility \(-1\); a generation failure has utility \(-2\). Do not imply a valid ArcFace cosine exists for such cases.

**Visual:** Three utility components with coefficients and a clear “automatically defined proxy” label. The utility is **not** validated human preference.

## Slide 7 — Soft Targets and KL-Divergence Controller Training

Evaluate six actions for each training request with refinement on and off.

Average the condition-specific utilities:

\[
\bar U_i(a)=\frac{U_i^{(0)}(a)+U_i^{(1)}(a)}2.
\]

Convert utilities into soft action targets at \(T=0.25\):

\[
\boxed{
p_i^*(a)=
\frac{\exp(\bar U_i(a)/T)}
{\sum_{b\in\mathcal A}\exp(\bar U_i(b)/T)}.
}
\]

Train only the MLP:

\[
\boxed{
\min_\psi\frac1N\sum_{i=1}^N
D_{\mathrm{KL}}\!\left(
p_i^*\,\|\,\pi_\psi(\cdot\mid h(x_i,d_i))
\right).
}
\]

**Intuition:** Learn a map from image + direction to a distribution over utility-ranked actions. During deployment, choose one action with an argmax and invoke ChordEdit once for the desired refinement setting.

**Visual:** Six candidates → frozen evaluator → utility softmax → KL matching → ATC. This is a key mathematical slide: keep equations large.

## Slide 8 — Proximal Refinement Is a Separate Experimental Factor

The selected transport action remains the same across refinement conditions.

Without refinement:

\[
y^{(0)}=D(z_{\mathrm{tr}}).
\]

With target-conditioned cleanup at \(t_c=0.30\):

\[
z_c=\alpha_{t_c}z_{\mathrm{tr}}+\sigma_{t_c}\epsilon,
\qquad
y^{(1)}=D(P_\theta(z_c,t_c,c_t)).
\]

The single-sample noise realization is reused in the reported implementation.

**Visual:** One transport action branching into *refinement off* vs. *refinement on*. The separation is experimental: changes between branches should not be attributed to different ATC actions.

## Slide 9 — Experimental Protocol and Baselines

**CelebA:** 400 training, 80 validation, 120 test editing requests; 8 directions / 4 attribute families; single generation seed 42.

**Matched policies:** Original ChordEdit, Global Tuned, Direction-specific Tuned, Proposed ATC.

**Important:** The global selected action equals Original's \((1.0,0.75)\), producing identical outputs; do not portray this as a separate improvement.

**Factor:** Refinement off / on for each policy.

**Measurements:** frozen CLIP-linear-head target success; ArcFace cosine on valid detected face pairs; a small **descriptive** human audit; GPU inference timing and PyTorch allocated-memory peak.

**Visual:** Compact protocol matrix. Avoid dense appendix settings.

## Slide 10 — ATC Does Not Consistently Beat Direction-Specific Tuning

All attribute success counts out of 120 test requests:

| Policy | Success: Off | Success: On | ArcFace: Off | ArcFace: On |
|---|---:|---:|---:|---:|
| Original | 57 | 74 | 0.646 | 0.309 |
| Direction-specific | 56 | 74 | 0.727 | 0.339 |
| ATC | 58 | 73 | 0.719 | 0.341 |

The Global policy exactly coincides with Original and need not be plotted separately.

Paired success difference, ATC minus Direction-specific:

\[
\Delta_{\mathrm{off}}=+1.67\text{ pp},\qquad
\Delta_{\mathrm{on}}=-0.83\text{ pp}.
\]

Descriptive stratified request-level bootstrap intervals:
- Off: \([-1.67,+5.00]\) percentage points
- On: \([-4.17,+2.50]\) percentage points

Both include zero. These are descriptive intervals conditional on the observed requests and protocol, **not** population-level guarantees.

**Visual:** A readable success-versus-identity scatter or focused chart; do not crowd a complete table and duplicate figure together.

**Conclusion:** The evidence does not establish consistent adaptive superiority.

## Slide 11 — Refinement Changes the Attribute–Identity Balance

For Original ChordEdit:

\[
\text{Automatic successes: }57\to74\text{ (of 120)},
\]

\[
\text{Mean ArcFace cosine: }0.646\to0.309.
\]

Similar directional changes occur for Direction-specific and ATC.

**Visual:** Large *Source | Off | On* matched example from the archived experiments, plus two unobtrusive quantitative callouts.

**Interpretation:** Higher target success after refinement does not imply stronger identity preservation.

## Slide 12 — Descriptive Human Ratings: Fewer Artifacts, Lower Identity Retention

Audit: 24 held-out requests, six outputs/request, two initial raters, adjudication of disagreements. **Blinding integrity cannot be verified and the judgments must be interpreted descriptively.**

For Original:

| Human judgment | Off | On |
|---|---:|---:|
| Severe artifacts | 20/24 | 3/24 |
| Apparent identity retained | 16/24 | 10/24 |
| Target attribute correct | 12/24 | 18/24 |

Direction-specific and ATC show comparable directional trade-offs.

**Visual:** Minimal paired bars for severe artifacts and retained identity; keep the audit caveat visible but not dominant.

## Slide 13 — Individual Examples: Adaptive Helps, but Not Reliably

Use two **verified, matched** qualitative requests from the paper:

1. **Mustache addition:** ATC creates a more visible requested edit than Direction-specific for this request; ATC's output is **byte-identical to Original**, so it is not an improvement over Original.
2. **Smile addition:** Direction-specific makes a broader expression change than ATC; human judgments accept both smiles, illustrating the limitations of the classifier.

**Visual:** Two rows of *Source | Direction-specific | ATC*. Keep all condition, seed, and prompt metadata matched; label refinement state.

**Conclusion:** Individual cases illustrate policy behavior but do not prove aggregate superiority.

## Slide 14 — A High Identity Score Can Mask Editing Failure

**Eyeglasses removal:** 0/15 automatic successes for every tested policy, with and without refinement.

Yet Direction-specific tuning has mean ArcFace cosine **0.930 without refinement**.

**Visual:** Source and matched Direction-specific / ATC outputs where glasses remain.

**Scientific qualification:** This failure is observed for the **selected test-time policies**. Other candidate actions were not exhaustively evaluated on all test requests; do not claim the entire six-action space necessarily fails.

## Slide 15 — Low Online ATC Overhead, Nontrivial Offline Cost

Tesla T4, FP32:

| Component | Measurement |
|---|---:|
| Frozen CLIP features | 10.87 ms/request |
| MLP + selection | 0.54 ms/request |
| Controller total | 11.42 ms/request |
| Additional peak GPU allocated memory | 0.328 GiB |

Approximate ChordEdit pipeline latency: 2.75 s without refinement, 3.08 s with refinement.

**Offline work:** 4,800 generated-and-scored training outputs plus 960 shared validation outputs; MLP fitting and feature caching add further work. The validation grid is shared with fixed-policy tuning, so avoid double-counting it.

**Visual:** Clean runtime/overhead breakdown with three large headline values; do not exaggerate millisecond differences among pipeline timings.

## Slide 16 — Conclusion and Open Research Question

**Our contribution:** ATC is a learned, source-image-conditioned ChordEdit parameter-selection method with a frozen generator.

**Evidence:** It makes nonconstant action choices and imposes low online overhead, but shows no consistent improvement over Direction-specific tuning.

**Broader finding:** Attribute correctness, apparent identity, and artifact severity do not align automatically; refinement changes this trade-off substantially.

**Limitations:** 120 test requests, one generation seed, imperfect automatic proxies, potentially compromised human-audit blinding, and no learned direction-only controller ablation.

**Closing question:** **When does image-specific information add value beyond direction-specific parameter selection?**

---

## Implementation and scientific validation instructions for Codex

1. **Read \`reports/paper/main.tex\` and the cited experiment records** before implementing. The final paper is authoritative if this specification and it differ; report material discrepancies rather than silently inventing corrections.
2. Create an **editable 16:9 PowerPoint** (\`presentation/slides.pptx\`) with a tracked build script and README. Use PptxGenJS, python-pptx, or another maintainable generator.
3. Equations must be prominently rendered with correct symbols and consistent notation. Prefer editable text/PowerPoint math when feasible, or high-resolution/vector equation assets if not. Avoid screenshots of entire paper pages.
4. Use actual scientific diagrams, reproduced numerical charts, and authorized held-out qualitative images. Keep charts, text, shapes, and tables editable when practical. Record image sample IDs and provenance.
5. **No fabricated or generatively altered experimental faces.** Make only nondistorting layout transformations (e.g., uniform resize) to existing outputs. Keep matched source, prompt, method, refinement state, and seed.
6. Do not commit restricted CelebA portrait assets, private human-audit keys, sensitive individual ratings, or portrait-inclusive slides publicly without verified redistribution permission. If the local deck has restricted images, keep the deck Git-ignored or produce a public-safe deck with placeholders; document which version is produced.
7. Keep a **minimalist, scientifically focused style**: restrained blue accent, large readable equations and images, concise bullets, ample whitespace, consistent labels and units. No need to emulate IEEE's two-column paper design.
8. Use one scientific takeaway per slide. Do not overfill slides 3–8; split only if legibility absolutely requires it, and explain any deviation from the 16-slide specification.
9. Render every slide for visual inspection and check for overflow, small font, image clipping, equation errors, or misleading visual scales. Verify all numeric results against the paper and its underlying data.
10. Do not rerun GPU experiments, change research claims, or introduce additional methodological novelty.
11. Where useful, include compact source citations (ChordEdit, CLIP, ArcFace, CelebA) in notes or slide footers; avoid a dense references page unless required.
12. Leave the repository structure organized, the PowerPoint reproducible from source code/assets, and completion checks documented.

**Approval boundary:** This file is the scientific content handoff. Codex should handle PowerPoint authoring and visual implementation only after the user explicitly delegates that phase.
