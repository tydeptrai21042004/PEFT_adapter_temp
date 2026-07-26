from __future__ import annotations

import numpy as np
import pytest
import torch

from dt1d_unified.engine.vit.eval.singlelabel import (
    accuracy,
    compute_acc_auc,
    top_n_accuracy,
    topk_accuracies,
    topk_errors,
    topks_correct,
)


def test_single_label_accuracy_and_error_are_complements():
    probs = np.array([[0.9, 0.1], [0.2, 0.8], [0.6, 0.4]])
    labels = np.array([0, 1, 1])
    acc, error = accuracy(probs, labels)
    assert acc == pytest.approx(2 / 3)
    assert acc + error == pytest.approx(1.0)


def test_top_n_accuracy_accepts_id_and_one_hot_targets():
    probs = np.array([[0.7, 0.2, 0.1], [0.1, 0.3, 0.6]])
    ids = np.array([0, 1])
    one_hot = np.eye(3)[ids]
    assert top_n_accuracy(probs, ids, n=2) == 1.0
    assert top_n_accuracy(probs, one_hot, n=2) == 1.0


def test_topk_helpers_return_expected_values():
    preds = torch.tensor([[9.0, 1.0, 0.0], [0.0, 8.0, 7.0], [6.0, 5.0, 4.0]])
    labels = torch.tensor([0, 2, 1])
    correct = topks_correct(preds, labels, (1, 2))
    accuracies = topk_accuracies(preds, labels, (1, 2))
    errors = topk_errors(preds, labels, (1, 2))
    assert [x.item() for x in correct] == [1.0, 3.0]
    assert [x.item() for x in accuracies] == pytest.approx([1 / 3, 1.0])
    assert [x.item() for x in errors] == pytest.approx([2 / 3, 0.0])


def test_compute_acc_auc_multiclass_uses_top_k_bounded_by_class_count():
    probs = np.array([[0.8, 0.1, 0.1], [0.1, 0.7, 0.2]])
    result = compute_acc_auc(probs, [0, 1])
    assert result == {"top1": 1.0, "top3": 1.0}


def test_topks_correct_rejects_batch_mismatch():
    with pytest.raises(AssertionError, match="Batch dim"):
        topks_correct(torch.randn(3, 4), torch.tensor([0, 1]), (1,))


def test_multilabel_helpers_work_with_modern_numpy():
    from dt1d_unified.engine.vit.eval.multilabel import compute_f1, multihot

    targets = multihot([[0, 2], [1]], nb_classes=3)
    assert targets.dtype == np.int64
    assert targets.tolist() == [[1, 0, 1], [0, 1, 0]]
    scores = np.array([[0.9, 0.1, 0.8], [0.2, 0.9, 0.1]])
    micro, samples, macro, per_class = compute_f1(targets, scores, threshold=0.5)
    assert micro == pytest.approx(1.0)
    assert samples == pytest.approx(1.0)
    assert macro == pytest.approx(1.0)
    assert np.allclose(per_class, 1.0)
