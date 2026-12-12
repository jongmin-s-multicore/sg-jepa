import importlib
import sys
from pathlib import Path
from unittest.mock import create_autospec

import pytest

import evaluate_control


@pytest.mark.parametrize(
    ("task", "module_name", "function_name"),
    [
        (
            "franka_basket",
            "sg_jepa.evaluation.frozen_franka",
            "run_frozen_franka_evaluation",
        ),
        (
            "arm_paddle_ball",
            "sg_jepa.evaluation.frozen_paddle",
            "run_frozen_paddle_evaluation",
        ),
        (
            "arm_catcher_ball",
            "sg_jepa.evaluation.frozen_catcher",
            "run_frozen_catcher_evaluation",
        ),
    ],
)
def test_every_task_evaluator_accepts_the_command_line_arguments(
    task: str,
    module_name: str,
    function_name: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    module = importlib.import_module(module_name)
    # The autospec raises TypeError for an argument the real evaluator does not take.
    evaluator = create_autospec(getattr(module, function_name), return_value={})
    monkeypatch.setattr(module, function_name, evaluator)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate_control.py",
            *("--task", task),
            *("--config", str(tmp_path / "policy.yaml")),
            *("--checkpoint", str(tmp_path / "policy.pt")),
            *("--data", str(tmp_path / "data")),
            *("--output-dir", str(tmp_path / "output")),
            *("--menagerie-root", str(tmp_path / "menagerie")),
            *("--max-episodes", "5"),
            *("--episode-start", "10"),
            "--paper-cohort",
        ],
    )

    evaluate_control.main()

    arguments = evaluator.call_args.kwargs
    assert arguments["max_episodes"] == 5
    assert arguments["episode_start"] == 10
    assert arguments["paper_cohort"] is True
