# FARMUR-CXR: Academic References & Software Provenance
**Document Identifier:** `research_handoff/15_REFERENCES_AND_PROVENANCE.md`  
**Target Audience:** Academic Reviewers, Examiners & Lead Author (ChatGPT)  
**Prepared By:** Antigravity (Lead Research Engineer & Computational Auditor)  

---

## 1. Primary Academic Bibliography

The following peer-reviewed literature forms the theoretical foundation of FARMUR-CXR:

1. **CheXpert Dataset & Clinical Benchmark:**  
   Irvin, J., Rajpurkar, P., Ko, M., Yu, Y., Ciurea-Ilcus, S., Chute, C., Marklund, H., Hako, B., Ball, R., Gore, C., et al. (2019). *CheXpert: A large chest radiograph dataset with uncertainty labels and expert comparison.* In **Proceedings of the AAAI Conference on Artificial Intelligence**, 33(01), 590–597.
2. **DenseNet Architecture:**  
   Huang, G., Liu, Z., Van Der Maaten, L., & Weinberger, K. Q. (2017). *Densely connected convolutional networks.* In **Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)**, 4700–4708.
3. **Adversarial Robustness (FGSM):**  
   Goodfellow, I. J., Shlens, J., & Szegedy, C. (2015). *Explaining and harnessing adversarial examples.* In **International Conference on Learning Representations (ICLR)**.
4. **Iterative Adversarial Robustness (PGD):**  
   Madry, A., Makelov, A., Schmidt, L., Tsipras, D., & Vladu, A. (2018). *Towards deep learning models resistant to adversarial attacks.* In **International Conference on Learning Representations (ICLR)**.
5. **Fast Adversarial Training:**  
   Wong, E., Rice, L., & Kolter, J. Z. (2020). *Fast is better than free: Revisiting adversarial training.* In **International Conference on Learning Representations (ICLR)**.
6. **Probability Calibration:**  
   Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). *On calibration of modern neural networks.* In **International Conference on Machine Learning (ICML)**, PMLR, 1321–1330.
7. **Platt Scaling:**  
   Platt, J. (1999). *Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods.* **Advances in Large Margin Classifiers**, 10(3), 61–74.
8. **Focal Loss Objective:**  
   Lin, T. Y., Goyal, P., Girshick, R., He, K., & Dollár, P. (2017). *Focal loss for dense object detection.* In **Proceedings of the IEEE International Conference on Computer Vision (ICCV)**, 2980–2988.
9. **Asymmetric Loss (ASL):**  
   Ridnik, T., Ben-Baruch, E., Zamir, A., Noy, A., & Friedman, L. (2021). *Asymmetric loss for multi-label classification.* In **Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)**, 1753–1762.
10. **Demographic Healthcare Disparities in AI:**  
    Seyyed-Kalantari, L., Zhang, H., McDermott, M. B., Chen, I. Y., & Ghassemi, M. (2021). *Underdiagnosis bias of artificial intelligence algorithms applied to chest radiographs in under-served patient populations.* **Nature Medicine**, 27(12), 2176–2182.
11. **MIMIC-CXR Database:**  
    Johnson, A. E., Pollard, T. J., Berkowitz, S. J., Greenbaum, N. R., Lungren, M. P., Deng, C. Y., Mark, R. G., & Horng, S. (2019). *MIMIC-CXR, a de-identified publicly available database of chest radiographs with free-text reports.* **Scientific Data**, 6(1), 317.

---

## 2. Software & Computational Provenance

### 2.1 Hardware Specifications
- **Workstation:** Apple MacBook (Apple Silicon M1, 8-Core CPU: 4 performance + 4 efficiency cores).
- **RAM:** 8 GB Unified LPDDR4X Memory.
- **Operating System:** macOS Darwin (Unix), 64-bit ARM.

### 2.2 Python Environment
- **Python Version:** 3.11.18 (Homebrew build).
- **Virtual Environment Path:** `/Users/aady/Documents/Minor antigrav/.venv`
- **Core Package Versions:**
  - `tensorflow` / `tf_keras`: 2.16.1 / 2.21.0
  - `torch`: 2.2.0 (with Apple MPS backend support)
  - `numpy`: 1.26.4
  - `pandas`: 2.2.1
  - `scipy`: 1.12.0
  - `scikit-learn`: 1.4.1.post1
  - `matplotlib`: 3.11.2

---

## 3. Code & Checkpoint Inventory

| Component | Location in Workspace | Description |
|:---|:---|:---|
| **B0 Baseline Checkpoint** | `checkpoints/FARMUR_CXR_B0.keras` | Historical DenseNet-121 model trained on Kaggle |
| **B0 Historical Notebook** | `notebooke443e74d1d (1).ipynb` | Executed Kaggle notebook preserving cell outputs |
| **B1 Evaluation Script** | `src/evaluate_b1.py` | Official 202-sample CheXpert validation evaluation |
| **B2 Training & Eval Script** | `src/train_b2.py` | 5-seed Soft-F1 vs BCE head-to-head comparison |
| **B3 Robustness Baseline** | `src/evaluate_b3.py` | Baseline adversarial evaluation on 2,002 cohort |
| **B4 Retraining Script** | `src/train_b4.py` | Feature-space Fast Adversarial Training pilot |
| **Bootstrap Engine** | `src/run_bootstrap_cluster.py` | 10,000 patient-clustered bootstrap runner |
| **B5 Calibration Script** | `research_advancement/B5/run_b5_calibration_and_thresholds.py` | Platt scaling and Dev-Opt threshold optimizer |
| **B6 Loss Benchmark Script** | `research_advancement/B6/train_and_evaluate_b6.py` | 4 losses across 5 random seeds benchmark runner |
| **B7 Robustness Script** | `research_advancement/B7/run_b7_adversarial_and_corruptions.py` | Multi-budget FGSM/PGD and natural corruptions |
| **B8 Fairness Script** | `research_advancement/B8/run_b8_fairness_mitigation.py` | Group and intersectional fairness mitigation |
| **Evidence Compilation Script** | `research_handoff/scripts/generate_all_evidence.py` | Master compilation script for this evidence package |

---

## 4. Cryptographic Integrity Manifest

All primary result files, CSVs, JSON records, and generated figures are fingerprinted with SHA-256 hashes in `research_handoff/manifests/checksums.sha256`. 

Any auditor or examination committee member can verify artifact authenticity by executing:
```bash
shasum -a 255 -c research_handoff/manifests/checksums.sha256
```
