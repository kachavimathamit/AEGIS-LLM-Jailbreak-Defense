# Archiving release v0.2 and obtaining a DOI

Springer journals ask that the code behind a paper be deposited somewhere permanent.
A GitHub URL is not sufficient on its own, because the contents of a branch can change
after review. The steps below produce a citable snapshot with a DOI. They take about
ten minutes and must be done by the repository owner.

## 1. Check in the release contents

Confirm that the working tree contains the v0.2 changes, `CITATION.cff`, and the result
files the paper refers to:

    git status
    ls results/data_diagnostics.json results/revision_evaluation.json results/seed_sweep.json

`results/` is listed in `.gitignore`. The JSON and CSV outputs cited in the paper must be
force-added so that they travel with the archive:

    git add -f results/data_diagnostics.json results/revision_evaluation.json \
               results/revision_evaluation.scores.csv results/seed_sweep.json
    git add CITATION.cff docs/RELEASE.md docs/LIMITATIONS.md scripts/ tests/ src/ config/
    git commit -m "Release v0.2: judge fail-safe, NaN prompt handling, grouped split, audit and evaluation scripts"

## 2. Connect Zenodo before tagging

Zenodo only archives releases created after the repository is enabled, so the order matters.

1. Sign in at https://zenodo.org with the GitHub account that owns the repository.
2. Open the GitHub settings page in Zenodo and switch the repository on.
3. If the repository belongs to an organisation, grant Zenodo access to that organisation first.

An alternative with the same effect is Software Heritage (https://archive.softwareheritage.org),
which issues a SWHID rather than a DOI. Some journals accept either; check the target
journal's data and code policy.

## 3. Tag and publish the release

    git tag -a v0.2.0 -m "AEGIS v0.2.0: evaluation and audit release accompanying the manuscript"
    git push origin main --tags

Then create a GitHub release from the tag (Releases, Draft a new release, choose `v0.2.0`,
publish). Zenodo picks up the published release within a few minutes and mints a DOI.

## 4. Record the DOI in the manuscript

Zenodo issues two identifiers: a version DOI that points at v0.2.0 and a concept DOI that
always resolves to the newest version. Cite the **version DOI** in the paper, so that a
reader obtains exactly the code that produced the reported numbers.

Update two places in `main.tex`:

- the Code availability declaration, replacing the sentence that asks for the release to be
  archived with the DOI itself;
- the reproducibility paragraph of Section 3.7, if it refers to the repository by URL alone.

Add the badge to `README.md` if you want it visible on GitHub.

## 5. What the archive does not contain

State this plainly in the Code availability declaration, because reviewers check it:

- trained model weights are not in the repository (`models/` is ignored), so the archive
  reproduces the pipeline and the audit, not the published fast-lane scores;
- the JailbreakBench benign behaviours are distributed through a dataset hub and are not
  redistributed here;
- `scripts/data_diagnostics.py`, `scripts/revision_evaluation.py` and `scripts/seed_sweep.py`
  run without model weights and regenerate the audit, the leakage-aware evaluation and the
  repeated-seed statistics;
- `scripts/grouped_evaluation.py` needs the trained detector and has not been run end to end.
