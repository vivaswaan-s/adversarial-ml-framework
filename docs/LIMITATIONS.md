# Limitations and scope

The claims below are deliberately narrower than "the system is robust".

1. **All attacks are feature-space attacks.** The attacks change the 20-number feature vector, not an actual executable. The GAMMA-style attack restricts itself to changes that *could* correspond to adding content (sections, overlay, version resources), but no modified binary is produced, so functionality preservation is not verified by execution. Report test case TC09 is therefore implemented as *feature-space validity verification*: values in range, integers integral, locked features untouched.

2. **Dataset age and collection bias.** ClaMP benign files come from fresh Windows XP/7 installations. As a result:
   - "Is DLL" is the strongest single feature, because many benign files are system DLLs while most malware are EXEs.
   - Almost all console-subsystem programs are benign.
   - The "header checksum" feature separates the classes because Windows system files carry valid checksums.

   The model partly learns these collection artefacts. Modern files, such as a Windows 11 program, can look unusual to the anomaly detector and may be deferred.

3. **The feature set is header-based.** Imports, strings, byte n-grams and behaviour are not used, so the system covers only one of the representations listed in report §5.1.2. Android is not implemented.

4. **The security guarantees are empirical.** Results hold for these attacks, budgets and one random seed. The layered system is not certified robust: the 4× stress test already gets 0.8% of samples through, and a stronger or white-box adaptive attacker would likely do better.

5. **The defense has a cost.** The layered policy defers 11.6% of clean benign test files for further analysis. Whether that is acceptable depends on analyst capacity.

6. **Gradient attacks are weak against trees here.** FGSM and PGD transfer from a substitute network. Tree ensembles have no gradients, and many features are integers or flags that small perturbations cannot flip, so evasion stays low at the configured ε (see the ε-sweep for larger budgets).

7. **Not implemented from the report's scope:** defensive distillation (designed for neural networks), poisoning, label-flipping and backdoor attacks, MalConv or other raw-byte models, and EvadeDroid or other Android attacks. These remain future scope (report §8.2).

8. **Version-dependent numbers.** Results were generated with the library versions recorded in `results.json`. Retraining with other scikit-learn or NumPy versions can shift individual counts slightly. The seed keeps each environment reproducible.
