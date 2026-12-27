# Design note: the unequal-fleet test

26 December 2026. Status: approved 27 December 2026; one change before the run, marked below.

## Question

When robots have different data, does knowing which robots are faulty improve the fleet's shared answer beyond what entropy weighting already gives?

Run B's fusion pilot said no for a fleet where every robot had the same model and all the training data. There, healthy robots have nearly the same average entropy, so a faulty one stands out. With unequal data, a healthy robot that has seen few classes may look as uncertain as a broken one. Entropy weighting could then push down the wrong robot, and a health prior would have something to fix.

This confound is already noted for image classifiers: R10 in our reading list says ranking clients by uncertainty is confounded by differences in their class mix. We test whether it costs accuracy for faulty 3D sensors.

## Setup

| Item | Choice | Reason |
|---|---|---|
| Fleet | 5 robots, PointNet, a different initialisation each | Small enough to test every combination of faulty robots |
| Data split | ModelNet40 training set, divided class by class with a Dirichlet distribution | The split FedDF uses |
| Inequality | α = 100, 1, 0.1 | α = 100 is nearly equal and acts as the control |
| Seeds | 3 (new split and new initialisations each) | Same as Run B |
| Training | 50 epochs on the robot's own data, otherwise as in Run B | Each robot has about a fifth of the data, so 20 epochs would give only about 1,200 steps |
| Faults | noise points everywhere, parts missing, rotation, LiDAR | The strongest case for a health prior, two geometric faults, and a realistic sensor |
| Severity | 5 | Best chance for the health prior: if it cannot win here, it will not win at milder levels |
| Public set P | ModelNet40 test split | Comparable with Run B |

A trial of the split gave, at α = 0.1, robots with 662 to 3,381 clouds. They have at least 5 examples of only 7 to 23 of the 40 classes. At α = 100 every robot has about 1,970 clouds and all 40 classes.

### Fault cases

1. **Sudden:** healthy model, faulty sensor when it looks at P. Needs no extra training, so severities 1 and 3 are scored too.
2. **Long-standing:** trained with the fault, and still faulty when it looks at P.
3. **Long-standing, clean P:** trained with the fault, but P is a shared file that the sensor never touches.

Case 3 matters because most federated distillation methods send P to the robots as a file. A sudden sensor fault would then not change the shared answers at all. Cases 1 and 2 assume that each robot scans the public objects with its own sensor. The paper has to state and defend one of these. Scoring all three costs almost nothing.

## Comparison

Every robot gets a healthy and a faulty version, so all fleets with 1, 2 or 3 faulty robots (25 combinations) are built afterwards from saved predictions.

| Side | Methods |
|---|---|
| Without fault knowledge | equal weights; weights by data size; per-cloud entropy; average entropy per robot; change in the robot's average entropy since it was healthy (sudden faults only) |
| With a perfect detector | faulty robots multiplied by one weight w from 0 (removed) to 1 (kept), on top of equal, per-cloud entropy, or average-entropy weights |
| Ceiling | the same, with w and temperature picked separately for every fleet using the true labels |

The "change in entropy" baseline is new. A server could notice a sudden fault by comparing a robot with its own past, and a reviewer is likely to suggest it.

Both sides are tuned the same way: one temperature (and one w) per method for each α and fault case, picked with labels.

**Changed before the run, after a 2-epoch smoke test:** the detector side first only *removed* faulty robots. At α = 0.1 a faulty robot can be the only one that knows some classes, so removal lost up to 20 points and would have forced a "stop" for the wrong reason. The weight w fixes that. It also means the detector side has one more tuned value, so small positive gains are expected by construction; the 0.5 and 1 point thresholds stay.

### Measures

- **Main:** accuracy of the fused answer on P, best method with the perfect detector minus best method without.
- **False alarms:** with one faulty robot, how often average entropy ranks a healthy robot as the worst (guessing gives 80%).
- **Spread:** average entropy of the healthy robots compared with the faulty ones, at each α.

## Decision rule, fixed before the run

Judged on fleets with 2 of 5 faulty, averaged over the four faults at severity 5, for each fault case at α = 1 and α = 0.1.

| Gain from the perfect detector | Decision |
|---|---|
| 1 point or more in at least one of these settings, and positive in all 3 seeds | **Go:** design the real health prior for that setting |
| Below 0.5 points everywhere | **Stop:** drop the health prior and choose a new claim |
| Anything else | Add 2 seeds once, then decide with the 1-point rule |

One point is about 25 of the 2,468 public clouds. The thresholds are my judgement, not from a paper.

A "go" only shows there is room. A real health prior will do worse than a perfect detector, and still has to be built and tested.

## Cost

- 225 models: 3 α × 3 seeds × 5 robots × (1 healthy + 4 faulty versions).
- About 4.5 to 7.5 hours on one Kaggle T4, from Run B's 7 to 12 seconds per pass over the full training set.
- One run, with the same clean stop at 11 hours and the same resume. Uses Run A's data, so nothing new to prepare.
- All predictions, data splits and healthy models are saved.

## What this test leaves out

- **Different models.** Only PointNet is written. If the result is "stop", it applies to unequal data, not to mixed architectures. Adding DGCNN means new code and slower training.
- **A distilled student and repeated rounds.** The fused answer stands in for the student. That is the FD loop (leads L1 and L6 on the research map).
- **A separate tuning set.** P is used both to tune temperatures and to score. That is acceptable for this decision, but not for the paper's final numbers.
- **Real scans.** ScanObjectNN stays for Run C.

## Code to write after approval

1. `experiments/unequal_fleet.py`: the split, training and saved predictions, reusing `lab/` and `l1v2.py`.
2. The new baselines, false-alarm measure and decision table, in the same file.
3. A Kaggle notebook, pinned to a commit, after a short local test.

## Approved

1. The decision rule: 1 point to go, below 0.5 to stop.
2. PointNet only for this test.
3. The four faults at severity 5.

## Sources

- FedDF: Lin et al. 2020, `papers/qpain_lidar_fd/B01` (Dirichlet split, meaning of α)
- R10: "Different Corruptions, Different Signals", 2026, `papers/qpain_lidar_fd/R10`
- Run B and the pilot: `experiments/l1v2.py`, `experiments/l1v2_fusion.py`
