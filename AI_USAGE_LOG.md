# AI Usage Log

**Tools:**
- Claude (Anthropic), used through Claude Code in the Claude desktop app (Claude Opus models)
- ChatGPT (OpenAI)
- HumanizeAI

## Disclosure statement (same as in the paper)
The author selected the research topic, defined project requirements, approved the experimental design, manually revised the manuscript, and approved the final corrections. Claude (Anthropic) was extensively used: it suggested the experimental design, implemented most of the code, ran the experiments, searched the literature, and drafted the analysis, the manuscript, and the poster. ChatGPT (OpenAI) was used for conceptual explanation, research guidance, code understanding, and paper review. HumanizeAI was used for language revision of the manuscript, including rewording of sentences. The author is solely responsible for the content of the paper, results interpretation, and conclusions.

Claude also drafted the documentation in this repository. The author's own work is recorded in CONTRIBUTION_LOG.md.

## What ChatGPT was used for
Conceptual explanations, research guidance, code understanding and paper review, as stated by the author. The author used it outside the Claude sessions, so this log has no dated entries for it.

## What HumanizeAI was used for
Language revision of the manuscript, including rewording of sentences. The author used it outside the Claude sessions, so this log does not show exactly which passages were processed. About half of the text paragraphs of the revised text differ from the previous version.

## What Claude did
Some working files of the project (drafts, study notes) are not part of this repository.

| Date | Contribution of Claude | Related files |
|---|---|---|
| 2026-12-14 | Set up the project folder and the Python environment | `requirements.txt` |
| 2026-12-14 | Found the official GTSRB source, downloaded and checked the data | `src/download_data.py`, `DATASET_DOSSIER.md` |
| 2026-12-14 | Wrote the code for dataset analysis, split, HOG + SVM, CNN, degradations and evaluation | `src/` |
| 2026-12-14 | Proposed the experiment design from the author's project brief. The author approved it | `EXPERIMENT_PLAN.md` |
| 2026-12-14 | Found that `LinearSVC` was too slow and proposed an SVM trained with SGD, before any evaluation. The author approved the change | `src/train_hog_svm.py`, `EXPERIMENT_PLAN.md` (D1) |
| 2026-12-14 | Trained both models, ran the test evaluation, made the figures and wrote the error analysis | `results/`, `logs/`, `notebooks/` |
| 2026-12-14 | Searched for references, checked their records and wrote summaries | `REFERENCES.md` |
| 2026-12-14 | Prepared the notebooks and repeated the full pipeline in a separate copy | `notebooks/`, `EXPERIMENT_LOG.md` |
| 2026-12-18 | Built an optional classroom demo at the author's request | `demo/` |
| 2026-12-20 to 2026-12-22 | Drafted the paper in several versions at the author's request, checked its numbers against the saved results, and extended the literature search. The author approved the 8-page version and then revised its text | research paper |
| 2026-12-22 | Revised the poster to match the final paper and prepared this code package | poster, `README.md` |
| 2026-12-23 | Formatted the author's edited manuscript, compared it with the saved results, and applied the corrections that the author approved | research paper |
| 2026-12-23 | Put the language-revised text supplied by the author into the IEEE layout, listed the scientific errors in it, and applied the seven corrections that the author approved | research paper |
| 2026-12-26 | Prepared this GitHub repository at the author's request: README, filtered Git history, citation file | `README.md`, `CITATION.cff` |
