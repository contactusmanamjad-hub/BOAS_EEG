# Consolidated scientific findings

## External generalization

The proposed CNN + BiGRU with Partial CORAL reached 64.10% strict-QC Macro-F1, improving on raw CNN + BiGRU by 2.74 percentage points and full alignment by 3.03 points. Adapted DeepSleepNet with frozen-encoder training reached 63.52%. The proposed model has approximately 99.23% fewer inference parameters. Neither statistical superiority nor equivalence to optimized DeepSleepNet is established.

| Cohort | Proposed Macro-F1 (%) |
|---|---:|
| ANPHY | 70.75 |
| EESM17 | 64.05 |
| EESM23 | 74.52 |
| ISRUC III | 56.43 |
| RichSleep | 55.01 |
| Surrey | 63.85 |

## Cross-cohort heterogeneity

- Standardizing pooled stage proportions reduced the observed cross-cohort accuracy range from 17.60 to 9.02 percentage points. This is descriptive, not causal.
- RichSleep had 23.07% stage-transition frequency and 49.61% proposed-model boundary accuracy.
- Across six cohorts, own-cohort-to-source covariance discrepancy was descriptively associated with Partial CORAL gains (Spearman rho = 0.829). The sample of cohorts is small.
- Relative N3 delta power was 80.22% for ISRUC III versus 91.28% for BOAS training. Spectral analysis used standardized inputs, not original slow-wave amplitude. The associations do not prove causation or mislabeling.

## Human annotation agreement

All ten original ISRUC recordings and first-scorer label sequences matched the evaluation inputs. Both scorer sequences contained 8,889 epochs. Human agreement was 88.37% overall and 83.12% after excluding the three participants whose sequences were identical (independent scoring not established). The proposed model predicted N2 for 89.15% of human-agreed N3 epochs, or 88.60% after excluding those three participants. Annotation disagreement alone cannot account for the N3 error pattern. Scorer 1 remains the primary reference; scorer 2 is exploratory.

## Statistical interpretation and limitations

Participant bootstrap intervals are conditional on the observed cohorts. Exact sign-flip tests across six cohorts have limited resolution; the principal E14.1 comparisons did not reach significance after the applied multiplicity correction. External results were inspected during research development; these analyses are exploratory rather than independent confirmation. Acquisition, referencing, demographic and stage-distribution differences cannot be isolated causally. Some source metadata and annotation assumptions remain uncertain. Strict QC was applied post hoc to Surrey, not uniformly across cohorts. Published architectures were adapted. Saved-prediction replay is not inference or training reproduction.

## Evidence

See `configs/artifact_registry.json`, `outputs/final_results/` and `archive/frozen_experiments/`. E15.1, E15.2a/b and E15.3c provide supporting cohort, covariance, spectral and scorer-agreement results. E14.1–4 contain statistical, error, sensitivity and efficiency analyses; E14.6 contains the selected DeepSleepNet comparison.
