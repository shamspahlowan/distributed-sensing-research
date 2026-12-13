# QPAIN 2027 reading list: sensor-aware FD for heterogeneous-LiDAR fleets

Reading list for the QPAIN 2027 paper. Downloaded on 2026-12-06.

- **40 PDFs downloaded** (36 on 2026-12-06, 4 more on 2026-12-12). Each file's first page was checked against the expected title.
- **1 open-access paper could not be downloaded** (P12, 3DFFL). See below.
- **4 papers named in the handoff could not be found anywhere.** See "Not found". Don't cite them until you've located them.
- **Already in the repo, not downloaded again:** FedMD (`papers/02_…`), KD in FL: A Practical Guide (`papers/01_…`), Who to Trust? / UWA (`system_aware_trust_fd/A10_…`), CRAD (`system_aware_trust_fd/A01_…`), FD surveys (`system_aware_trust_fd/I01_…`, `I02_…`), Byzantine and logit-poisoning attacks on FD (`system_aware_trust_fd/C01_…`–`C03_…`).

## Naming

`<prefix><nn>_<short_title>_<year>.pdf`. Year is the first arXiv posting, except R07 (NeurIPS).

| Prefix | Use in the paper |
| --- | --- |
| R | Read first: shapes the method, the baselines and the motivation |
| B | FD / FL baselines and the no-public-set alternatives |
| P | Closest work: position the paper against these in related work |
| D | Datasets, corruptions and point-cloud architectures |
| J | For the later journal paper (communication efficiency) |

## Read first, in this order

1. **R01 FedAUX.** Per-sample certainty weighting of distillation. Closest prior art for per-sample weighting.
2. **R03 Ovadia et al.** Confidence degrades under dataset shift. Supports the confidently-wrong claim.
3. **R06 + R07.** Median / trimmed mean, and Krum. Add median and trimmed-mean logit aggregation as baselines.
4. **R02 DS-FL.** Entropy-reduction aggregation in FD. Your entropy-style baseline.
5. **P01.** FL + KD benchmark for point clouds. Highest scoop risk; read it fully.

## Important correction to the handoff

**P01 (arXiv 2607.01272) was accepted at ECCV 2026.** The arXiv record now lists it as Computer Vision – ECCV 2026, LNCS vol. 17004, Springer, DOI [10.1007/978-3-032-36987-1_34](https://doi.org/10.1007/978-3-032-36987-1_34). Cite it as an ECCV 2026 paper, not an arXiv preprint.

## Papers whose final version is paywalled

Every paper below has a free arXiv preprint in this folder, and that preprint includes the abstract, so no separate abstract notes are needed. Get the publisher copy through university access only if you need exact page numbers or the final text.

| No. | Paper | Final version | DOI |
| --- | --- | --- | --- |
| P01 | Benchmarking FL & KD for Point Cloud Classification | ECCV 2026, Springer LNCS | [10.1007/978-3-032-36987-1_34](https://doi.org/10.1007/978-3-032-36987-1_34) |
| R01 | FedAUX | IEEE TNNLS, 2023 issue | [10.1109/tnnls.2021.3129371](https://doi.org/10.1109/tnnls.2021.3129371) |
| R02 | DS-FL | IEEE TMC, 2021 | [10.1109/TMC.2021.3070013](https://doi.org/10.1109/TMC.2021.3070013) |
| D03 | DGCNN | ACM TOG, 2019 | [10.1145/3326362](https://doi.org/10.1145/3326362) |
| P02 | FedRSU | IEEE T-ITS, 2024 | [10.1109/tits.2024.3442861](https://doi.org/10.1109/tits.2024.3442861) |
| P05 | FedDWA / FL for Cooperative Perception | IEEE RA-L, 2024 | [10.1109/lra.2024.3457374](https://doi.org/10.1109/lra.2024.3457374) |
| P06 | FL for Condition Monitoring in Industrial CPS | IEEE ICNC 2025 | [10.1109/icnc64010.2025.10993658](https://doi.org/10.1109/icnc64010.2025.10993658) |
| P09 | HPL-ViT | IEEE ICRA 2024 | [10.1109/icra57147.2024.10611513](https://doi.org/10.1109/icra57147.2024.10611513) |
| P11 | AutoFed | ACM MobiCom 2023 | [10.1145/3570361.3592517](https://doi.org/10.1145/3570361.3592517) |

The other final versions are open: NeurIPS, ICML, ICLR, CVPR, ICCV, AISTATS, AAAI and MLSys proceedings. P03, P04, P10, B09, J01 and R05 are arXiv-only as far as arXiv's metadata shows. P04 is under submission to ICRA 2027.

## Not downloaded

| No. | Paper | Why it failed | Where to get it |
| --- | --- | --- | --- |
| P12 | 3DFFL: Privacy-Preserving Federated Few-Shot Learning for 3D Point Clouds in Autonomous Vehicles (Scientific Reports, 2024) | Nature and Europe PMC both served a bot-check page instead of the PDF. The paper is open access, not paywalled. | [DOI 10.1038/s41598-024-70326-5](https://doi.org/10.1038/s41598-024-70326-5), [PMC11344097](https://europepmc.org/article/PMC/PMC11344097) |

**P12 summary (own words):** federated few-shot point-cloud classification for autonomous vehicles. Clients use PointNet++ features with a prototypical-network classifier. Evaluated on ModelNet40, ShapeNet and ScanObjectNN. Clients share one architecture, so it does not cover your mixed-architecture setting. Open the DOI link in a normal browser and save it as `P12_3DFFL_Federated_Few_Shot_3D_Point_Clouds_2024.pdf`.

## Not found

The handoff lists these as LiDAR / point-cloud FL work. arXiv title and abstract search and a web search found no paper under any of these names. They may be misremembered names or hallucinated citations from the earlier chat. **Don't cite them unless you find the actual paper.**

- FedPillarNet
- TeamFed
- 3D-FAD
- QAL3D

## Full list

| No. | Paper | Source |
| --- | --- | --- |
| R01 | FedAUX: Leveraging Unlabeled Auxiliary Data in FL | arXiv 2102.02514 |
| R02 | DS-FL: Distillation-Based Semi-Supervised FL | arXiv 2008.06180 |
| R03 | Can You Trust Your Model's Uncertainty? | arXiv 1906.02530 (NeurIPS 2019) |
| R04 | On Calibration of Modern Neural Networks | arXiv 1706.04599 (ICML 2017) |
| R05 | Cronus: Robust Black-Box Knowledge Transfer | arXiv 1912.11279 |
| R06 | Byzantine-Robust Distributed Learning (median, trimmed mean) | arXiv 1803.01498 (ICML 2018) |
| R07 | Machine Learning with Adversaries (Krum) | NeurIPS 2017 proceedings |
| B01 | FedDF: Ensemble Distillation for Robust Model Fusion | arXiv 2006.07242 (NeurIPS 2020) |
| B02 | FD and FAug (original federated distillation) | arXiv 1811.11479 |
| B03 | FedProto | arXiv 2105.00243 (AAAI 2022) |
| B04 | FedGen: Data-Free KD for Heterogeneous FL | arXiv 2105.10056 (ICML 2021) |
| B05 | FedFTG: Data-Free KD Fine-Tuning | arXiv 2203.09249 (CVPR 2022) |
| B06 | DENSE: Data-Free One-Shot FL | arXiv 2112.12371 (NeurIPS 2022) |
| B07 | FedAvg | arXiv 1602.05629 (AISTATS 2017) |
| B08 | FedProx | arXiv 1812.06127 (MLSys 2020) |
| B09 | FedFD: Feature Distillation for Model-Heterogeneous FL | arXiv 2507.10348 |
| P01 | Benchmarking FL & KD for Point Cloud Classification | arXiv 2607.01272 (ECCV 2026) |
| P02 | FedRSU | arXiv 2401.12862 |
| P03 | Fed3D: Federated 3D Object Detection | arXiv 2604.15795 |
| P04 | FedCKA | arXiv 2610.01510 |
| P05 | FedDWA: On the FL Framework for Cooperative Perception | arXiv 2404.17147 |
| P06 | FL for Condition Monitoring in Industrial CPS | arXiv 2501.16666 |
| P07 | LiDAR Distillation: Beam-Induced Domain Gap | arXiv 2203.14956 (ECCV 2022) |
| P08 | HEAL: Open Heterogeneous Collaborative Perception | arXiv 2401.13964 (ICLR 2024) |
| P09 | HPL-ViT: Heterogeneous Parallel LiDARs in V2V | arXiv 2309.15572 |
| P10 | Boxes or Features? Heterogeneous Collaborative Perception | arXiv 2612.01965 |
| P11 | AutoFed | arXiv 2302.08646 |
| D01 | PointNet | arXiv 1612.00593 (CVPR 2017) |
| D02 | PointNet++ | arXiv 1706.02413 (NeurIPS 2017) |
| D03 | DGCNN | arXiv 1801.07829 |
| D04 | 3D ShapeNets (ModelNet) | arXiv 1406.5670 (CVPR 2015) |
| D05 | ScanObjectNN | arXiv 1908.04616 (ICCV 2019) |
| D06 | ModelNet40-C | arXiv 2201.12296 |
| D07 | ModelNet-C | arXiv 2202.03377 (ICML 2022) |
| D08 | Robo3D | arXiv 2303.17597 (ICCV 2023) |
| J01 | CFD: Communication-Efficient Federated Distillation | arXiv 2012.00632 |
| R08 | Do We Still Need Rotation-Invariant Architectures? Robustness benchmark for point cloud classification | arXiv 2611.03952 (WACV 2027) |
| R09 | CALM: Class-wise Agreement and Label-gated Disagreement Modulation for Decentralized FL | arXiv 2609.05884 |
| R10 | Different Corruptions, Different Signals: Uncertainty and Loss in Federated Data Quality (Scott et al., FLTA26) | arXiv 2609.31454 |
| R11 | Federated Remote Physiological Measurement with Imperfect Data (FedWeight) | arXiv 2203.05759 |
| R12 | Collaboratively Learning Federated Models from Noisy Decentralized Data (FedNS, IEEE BigData 2024) | arXiv 2409.02189 |
| R13 | Logit Poisoning Attack in Distillation-based Federated Learning and its Countermeasures | arXiv 2401.17746 |
| R15 | FedCASKD: A Client-Aware Federated Distillation Framework (Future Internet 18(6):285, 2026, open access) | DOI 10.3390/fi18060285 |
| D09 | PSFT: Point-Selection Fine-Tuning for Robust Point Cloud Classification | arXiv 2607.19711 |
| D10 | JGEKD: Joint Graph Entropy KD for Point Cloud Classification and Corruption Robustness | arXiv 2509.22150 |

R08–R09 and D09–D10 were added on 2026-12-12 from a newest-first arXiv search. The same search found no paper combining federated distillation with point clouds or LiDAR.

ArXiv PDFs are the latest version on the download date. No paywall or bot check was bypassed and nothing was purchased. Papers remain subject to their authors' and publishers' licenses; this folder does not relicense them.

R10–R15 were added on 2026-12-13 as the closest prior work to the reframed claim: R10 (uncertainty barely flags input-corrupted clients, FedAvg, images), R11 (input-quality weighting, but with an oracle noise level), R12 (gradient-norm detection, impossible in FD), R13 and R15 (robust FD). R14 (SDEA, Byzantine-robust aggregation from public-data entropy) is not downloaded: OpenReview returned an HTML page instead of the PDF. Get it by hand from https://openreview.net/pdf/0fdabfdb159d4a52b6c0cdd62b9ef86c237e93f9.pdf and save it as R14_SDEA_Public_Data_Byzantine_Robust_Aggregation.pdf.
