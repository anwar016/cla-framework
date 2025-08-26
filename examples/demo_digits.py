from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from cla_framework.learners import make_calibrated_lr, make_calibrated_rf, SklearnLearner
from cla_framework import CLAEngine, ThresholdAgreementPolicy, LinearContributionExplainer
from cla_framework import expected_calibration_error, coverage, overconfident_error_rate
import numpy as np, json

X, y = load_digits(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=7, stratify=y)

learner = SklearnLearner(make_calibrated_lr())
alt = SklearnLearner(make_calibrated_rf())
policy = ThresholdAgreementPolicy(threshold=0.70, require_agreement=True)
explainer = LinearContributionExplainer(top_k=10)

cla = CLAEngine(learner, alt, policy, explainer).fit(Xtr, ytr)
traces = cla.explain(Xte, y_true=yte)
cla.export_traces_json(traces, 'cla_traces_digits.json')

# compute metrics
y_pred = np.array([t.explanation.predicted_class for t in traces])
conf = np.array([t.explanation.confidence for t in traces])
acts = [t.explanation.action for t in traces]
y_true = np.array([t.y_true for t in traces])

ece = expected_calibration_error(y_true, y_pred, conf, n_bins=10)
ocer = overconfident_error_rate(y_true, y_pred, conf, threshold=0.70)
cov = coverage(acts)

print('ECE:', ece)
print('Coverage:', cov)
print('Overconfident error rate:', ocer)
print('Saved traces to cla_traces_digits.json')
