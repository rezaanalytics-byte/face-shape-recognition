# Public repository release checklist

- [ ] Review each Python file for hidden endpoints, credentials, local identifiers, private comments and paths.
- [ ] Confirm copyright ownership and permission to publish all source code; select a license only when authorized.
- [ ] Do **not** include facial images, datasets, private annotations, personal identifiers, database dumps, or secrets.
- [ ] Do **not** commit `.joblib`, `.pkl`, `.pth`, `.pt`, `.npz`, OpenCV binary landmark resources, or generated logs without a separate provenance/license review.
- [ ] Keep limitations visible in README and resist stating provisional validation metrics as independent test scores.
- [ ] If actual runtime reproducibility is desired, define input artifact schema and approved acquisition paths, clean environment test, smoke test, and complete result provenance.
- [ ] Check repository contents and Git history before pushing; deleting a secret from the latest commit does not erase it from history.
- [ ] If GitHub already has files, compare and merge rather than overwrite its README or configuration blindly.
