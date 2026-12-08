# Qualitative evidence selection

The four displayed comparisons come from held-out CelebA requests with seed 42. Each panel matches the same source, prompts, and seed across methods. The source is rendered using the centered crop used for evaluation. The outputs are the archived PNGs, resized uniformly for the panel. Candidate screening included the source and all six Original, Direction-specific, and ATC variants across both refinement conditions. The selected panels illustrate specific observations from individual requests.

| Panel and request | Displayed outputs | Basis for selection |
| --- | --- | --- |
| (a) `test_mustache_add_201246` | Original, refinement off and on | In the off image, bright, broken edges cross the mouth and chin. In the on image, these are reduced, while the shape and appearance of the face change. Both pass the automatic target test. ArcFace cosine falls from 0.720 to 0.285. The adjudicated audit supports the visual trade-off. |
| (b) `test_eyeglasses_remove_201339` | Direction-specific and ATC, refinement off | The dark glasses visibly remain in both outputs. They are byte-identical, use `(0.50, 0.65)`, and have ArcFace cosine 0.964. Both fail the automatic target test, consistent with the audit. |
| (c) `test_mustache_add_200150` | Direction-specific and ATC, refinement off | ATC selects `(1.00, 0.75)` and creates a darker, recognizable mustache. Direction-specific tuning uses `(1.00, 0.65)` and leaves a much weaker change. ArcFace cosine is 0.784 and 0.808, respectively. Only ATC passes the automatic target test, but there is visible local distortion and no audit rating for this request. The ATC output is byte-identical to Original, so this is a gain over the direction-specific action for this request. |
| (d) `test_smiling_add_183361` | Direction-specific and ATC, refinement off | The direction-specific output visibly shows a broader smile. It uses `(1.00, 0.65)` and passes the automatic target test. ATC uses `(0.70, 0.65)` and fails that test, even though its ArcFace cosine is higher (0.801 versus 0.678). The human audit accepted both smiles. The panel shows a weaker expression change and a classifier disagreement. |

The screened mustache-removal request `test_mustache_remove_197504` was excluded. Both tuned outputs pass the classifier without refinement and ATC has higher ArcFace similarity, but the screen did not establish a clear visual removal advantage over direction-specific tuning. The unrefined addition in panel (c) provides a clearer comparison on the requested attribute. The complete archive comparison finds 120/120 Original and Global matches in each condition and 81/120 Direction-specific and ATC matches in each condition.

## Recover the exact assets

The sample filenames and frozen source and target prompts come from [the test manifest](../../manifests/test.jsonl). The source for each request is its `filename` entry in the aligned CelebA archive or authorized extracted directory. Each edited filename is `<sample_id>.png`.

| Method | Archive in `kaggle_output/` | Archive member |
| --- | --- | --- |
| Original | `baseline_outputs.zip` | `outputs/baseline/test/<condition>/<sample_id>.png` |
| Global | `tuning_test_images.zip` | `global/<condition>/<sample_id>.png` |
| Direction-specific | `tuning_test_images.zip` | `direction_specific/<condition>/<sample_id>.png` |
| ATC | `controller_test_images.zip` | `outputs/transport/adaptive/test/<condition>/<sample_id>.png` |

The conditions are `no_refinement` and `refinement`. The builder checks the ZIP files against the [recovery checksums](../../docs/chordedit_recovery_checksums.json). It writes the exact paths, prompts, score records, action pairs, output hashes, and any available adjudicated and independent judgments to `outputs/chordedit_audit/paper/qualitative_provenance.json`. That ledger is for authorized local use and is Git-ignored along with the rendered face panel.
