from ts_ptq.analysis import auroc, summarize_records


def test_auroc_perfect_ordering():
    assert auroc([False, False, True, True], [0.1, 0.2, 0.8, 0.9]) == 1.0


def test_summary_handles_single_record():
    records = [
        {
            "id": "0",
            "fp16": {"correct": True, "output_tokens": 1},
            "quantized": {"correct": False},
            "divergence": {"answer_flip": True, "free_first_divergence": 0},
            "token_metrics": [
                {
                    "fp_margin": 0.5,
                    "logit_js": 0.1,
                    "hidden_rel_l2_mean": 0.2,
                    "target_nll_delta": 0.3,
                    "bifurcation_risk": 0.4,
                }
            ],
        }
    ]
    rows, summary = summarize_records(records)
    assert rows[0]["answer_flip"] is True
    assert summary["num_answer_flips"] == 1


def test_summary_handles_none_metrics():
    records = [
        {
            "id": "0",
            "fp16": {"correct": True, "output_tokens": 1},
            "quantized": {"correct": False},
            "divergence": {"answer_flip": True, "free_first_divergence": 0},
            "token_metrics": [{"fp_margin": None, "bifurcation_risk": None}],
        }
    ]
    rows, summary = summarize_records(records)
    assert rows[0]["risk_max"] == 0.0
    assert summary["num_records"] == 1
