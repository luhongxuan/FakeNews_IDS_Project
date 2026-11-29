# Local artifacts

Each execution writes to a new `experiments/<timestamp>_<mode>/` directory, ignored by Git. Smoke stores one explicitly named smoke joblib bundle. Full runs store six joblib bundles under that run's `models/`. Each full bundle contains three fitted estimators and the fixed feature and training metadata. Only a reference-gated run may mark T10 and T30 as reproduced. `run_record.json` contains input and source hashes, gate results and output hashes. No artifact is committed.
