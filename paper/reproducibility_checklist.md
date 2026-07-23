# Reviewer-oriented reproducibility checklist

- [ ] Python version and dependency environment are recorded.
- [ ] Wheel and source distribution install in a clean environment.
- [ ] Linux tests, lint, typing, and ≥85% core coverage pass.
- [ ] Windows and macOS smoke jobs pass.
- [ ] CLI and Python APIs match documented examples.
- [ ] Five-minute synthetic demo produces every required output.
- [ ] Report and logs contain no raw synthetic identity values.
- [ ] Hard components never cross safe splits.
- [ ] Controlled benchmark ground truth is separate from predictions.
- [ ] Calibration/development pairs do not enter untouched test estimates.
- [ ] Figures and tables derive from result files.
- [ ] Dataset access and licenses are documented without redistribution.
- [ ] Optional experiments state exact prerequisites and do not claim missing results.
- [ ] Apache-2.0, citation metadata, changelog, security, conduct, and contribution files exist.
- [ ] Docker and Colab paths reproduce the account-free default demo.
- [ ] Git commit, configuration, seed, input/output hashes, and environment appear in provenance.

