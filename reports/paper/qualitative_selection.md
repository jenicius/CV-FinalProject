# Qualitative evidence selection

The four displayed comparisons come from held-out CelebA requests with seed 42. Each panel matches the same source, prompts, and seed across methods. The source is rendered using the centered crop used for evaluation. The outputs are the archived PNGs, resized uniformly for the panel. Candidate screening included the source and all six Original, Direction-specific, and ATC variants across both refinement conditions. The selected panels illustrate specific observations from individual requests.

| Panel and request | Displayed outputs | Basis for selection |
| --- | --- | --- |
| (a) `test_mustache_add_201246` | Original, refinement off and on | In the off image, bright, broken edges cross the mouth and chin. In the on image, these are reduced, while the shape and appearance of the face change. Both pass the automatic target test. ArcFace cosine falls from 0.720 to 0.285. The adjudicated audit supports the visual trade-off. |
| (b) `test_eyeglasses_remove_201339` | Direction-specific and ATC, refinement off | The dark glasses visibly remain in both outputs. They are byte-identical, use `(0.50, 0.65)`, and have ArcFace cosine 0.964. Both fail the automatic target test, consistent with the audit. |
| (c) `test_mustache_add_200150` | Direction-specific and ATC, refinement off | ATC selects `(1.00, 0.75)` and creates a darker, recognizable mustache. Direction-specific tuning uses `(1.00, 0.65)` and leaves a much weaker change. ArcFace cosine is 0.784 and 0.808, respectively. Only ATC passes the automatic target test, but there is visible local distortion and no audit rating for this request. The ATC output is byte-identical to Original, so this is a gain over the direction-specific action for this request. |
| (d) `test_smiling_add_183361` | Direction-specific and ATC, refinement off | The direction-specific output visibly shows a broader smile. It uses `(1.00, 0.65)` and passes the automatic target test. ATC uses `(0.70, 0.65)` and fails that test, even though its ArcFace cosine is higher (0.801 versus 0.678). The human audit accepted both smiles. The panel shows a weaker expression change and a classifier disagreement. |

The screened mustache-removal request `test_mustache_remove_197504` was excluded. Both tuned outputs pass the classifier without refinement and ATC has higher ArcFace similarity, but the screen did not establish a clear visual removal advantage over direction-specific tuning. The unrefined addition in panel (c) provides a clearer comparison on the requested attribute. The complete archive comparison finds 120/120 Original and Global matches in each condition and 81/120 Direction-specific and ATC matches in each condition.

## Appendix A gallery

The appendix adds 16 previously undisplayed requests, two per direction. **Type 1, refinement comparison**, holds the named policy fixed and shows both refinement states. **Type 2, policy comparison**, fixes the refinement state and displays Original, Direction-specific, and ATC. Each generated row heading identifies the type and the variable held fixed. The requests were selected through visual inspection to illustrate individual outcomes. The main results and Appendix B provide the aggregate evidence.

| Group, panel, and request | Variants | Selection rationale |
| --- | --- | --- |
| Hair (a) `test_hair_color_black_to_blond_183451` | Original off/on | The released default isolates a clear refinement trade-off. Hair lightens and bright contours recede, while facial appearance shifts and cosine falls from 0.680 to 0.338. |
| Hair (b) `test_hair_color_black_to_blond_198160` | Original off/on | Under the same default, this borderline color change shows an audit–classifier disagreement in both states. Much of the hair remains dark despite warmer highlights. |
| Hair (c) `test_hair_color_brown_to_blond_191662` | ATC off/on | With the ATC-selected default action fixed, both outputs lighten the hair. Refinement smooths contours and shifts facial appearance. |
| Hair (d) `test_hair_color_brown_to_blond_185763` | Direction-specific off/on | Holding the direction-specific action fixed isolates a refined result that still looks mostly brown. The audit accepts it and the classifier rejects it. |
| Smiles (a) `test_smiling_add_199657` | Original off/on | With the same default transport, the smile is visible in both outputs and refinement reduces distortions around the eyes and teeth. |
| Smiles (b) `test_smiling_add_197750` | Policies off | All outputs add a smile with artifacts. Direction-specific and ATC are byte-identical. |
| Smiles (c) `test_smiling_remove_192999` | Original off/on | Both outputs from the default action pass the classifier. The mouth looks distorted off and the refined expression is more neutral. |
| Smiles (d) `test_smiling_remove_184461` | Direction-specific off/on | With the fixed tuned action, refinement weakens the grin. The audit accepts the borderline refined edit and the classifier rejects it. |
| Eyeglasses (a) `test_eyeglasses_add_202373` | Direction-specific off/on | Holding the tuned action fixed shows a visible frame emerging around a previously distorted eye region, alongside a change in facial appearance. |
| Eyeglasses (b) `test_eyeglasses_add_191373` | Policies on | All outputs introduce frames. Direction-specific and ATC are byte-identical. |
| Eyeglasses (c) `test_eyeglasses_remove_201082` | Policies off | The thin frames remain. Direction-specific and ATC are byte-identical and lack the strongest original-policy distortions. |
| Eyeglasses (d) `test_eyeglasses_remove_189717` | Direction-specific off/on | Holding the tuned action fixed shows that refinement smooths the face and lowers cosine but leaves dark lenses in place. |
| Mustaches (a) `test_mustache_add_198278` | Policies on | ATC adds a distinct mustache where the Direction-specific output leaves the upper lip largely unchanged. ATC reproduces Original exactly. |
| Mustaches (b) `test_mustache_add_191647` | Policies on | Direction-specific produces a stronger mustache than ATC and also introduces unintended beard hair. ATC reproduces Original exactly. |
| Mustaches (c) `test_mustache_remove_202167` | Policies off | ATC reduces bright upper-lip distortion and passes the classifier. Remaining facial hair limits evidence of removal. |
| Mustaches (d) `test_mustache_remove_196782` | Policies off | Facial hair remains for every policy, including ATC at 0.891 ArcFace cosine. |

The recorded human judgments are from the audit with potentially compromised blinding. Where they differ from the classifier or the visual screen, the appendix reports the disagreement. Neither the gallery nor its request selection estimates editing-success frequencies.

## Recover the exact assets

The sample filenames and frozen source and target prompts come from [the test manifest](../../manifests/test.jsonl). The source for each request is its `filename` entry in the aligned CelebA archive or authorized extracted directory. Each edited filename is `<sample_id>.png`.

| Method | Archive in `kaggle_output/` | Archive member |
| --- | --- | --- |
| Original | `baseline_outputs.zip` | `outputs/baseline/test/<condition>/<sample_id>.png` |
| Global | `tuning_test_images.zip` | `global/<condition>/<sample_id>.png` |
| Direction-specific | `tuning_test_images.zip` | `direction_specific/<condition>/<sample_id>.png` |
| ATC | `controller_test_images.zip` | `outputs/transport/adaptive/test/<condition>/<sample_id>.png` |

The conditions are `no_refinement` and `refinement`. The builder checks the ZIP files and joins the archived generation records to the manifest and measured outputs. It writes paths, prompts, scores, action pairs, output hashes, and available judgments to the Git-ignored `qualitative_provenance.json` and `qualitative_gallery_provenance.json` under `outputs/chordedit_audit/paper/`. The gallery ledger records the comparison type, held-fixed condition, selection rationale, and adjudicated outcomes when available. The ledgers and five rendered face panels are for authorized local use. [Recovery checksums](../../docs/chordedit_recovery_checksums.json)
