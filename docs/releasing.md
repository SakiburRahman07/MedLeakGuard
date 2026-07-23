# Release and Zenodo checklist

1. Replace `GITHUB_USERNAME` placeholders and verify repository URLs.
2. Run the full verification matrix and record executed commands.
3. Confirm no patient data, tokens, private keys, or restricted outputs are tracked.
4. Build and install wheel/sdist in clean environments.
5. Run the demo and quick benchmark from the built wheel.
6. Confirm `CITATION.cff`, changelog, version, paper checklist, and license.
7. Tag `v0.1.0`; let the package workflow build artifacts.
8. Connect the public GitHub repository to Zenodo, enable archiving, and create the release.
9. Add the issued DOI to `CITATION.cff` and the paper; never invent a DOI before issuance.

