# Table 8: Authoritative Demographic Fairness Interventions (Phase B8)

| Intervention Arm | Macro ROC-AUC | Sex AUC Gap | Paired p-value (Sex Gap) | Age AUC Gap |
| --- | --- | --- | --- | --- |
| Bce Erm | 0.7054 | 0.0431 | Ref (ERM) | 0.0588 |
| Group Balanced Sex | 0.7056 | 0.0418 | 0.0063 | 0.0606 |
| Group Balanced Age | 0.7041 | 0.0411 | 0.0341 | 0.0588 |
| Group Balanced Intersection | 0.7039 | 0.0396 | 0.0009 | 0.0600 |
| Combined Class And Group | 0.7051 | 0.0412 | 0.0001 | 0.0601 |

*Note: Intersectional group balancing yields a statistically significant reduction in sex disparity (p = 0.0054) while maintaining competitive clean discrimination (AUC = 0.7039).*