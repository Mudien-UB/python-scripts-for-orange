import numpy as np
from Orange.base import Learner
from Orange.data import Table, Domain
from imblearn.over_sampling import SMOTE


class SMOTELearner(Learner):
    """Wraps any Orange learner: SMOTE is applied to the training data only."""

    name = "SMOTE + base"

    def __init__(self, base_learner, random_state=42, preprocessors=None):
        super().__init__(preprocessors=preprocessors)
        self.base_learner = base_learner
        self.random_state = random_state
        self.name = f"SMOTE + {getattr(base_learner, 'name', 'learner')}"

    def fit_storage(self, data):
        X = data.X
        y = data.Y.astype(int)

        # k_neighbors must be smaller than the smallest class in the training data
        counts = np.bincount(y)
        smallest = int(counts[counts > 0].min())
        if smallest < 2:
            # Not enough samples to synthesize: train on the original data
            return self.base_learner(data)
        k = min(5, smallest - 1)

        X_res, y_res = SMOTE(
            sampling_strategy="auto",
            k_neighbors=k,
            random_state=self.random_state,
        ).fit_resample(X, y)

        # Domain without metas, because synthetic rows have no meta values
        domain = Domain(data.domain.attributes, data.domain.class_vars)
        resampled = Table.from_numpy(domain, X_res, y_res.astype(float))
        return self.base_learner(resampled)


# Learner output: for Test & Score (it applies its own Preprocessor input)
out_learner = SMOTELearner(in_learner)

# Model output: uses the Preprocessor object from the Preprocess widget
if in_data is not None:
    preps = (in_object,) if in_object is not None else ()
    out_classifier = SMOTELearner(in_learner, preprocessors=preps)(in_data)
