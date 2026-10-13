from modules.flood_change_captioning.scripts.run_pipeline import build_stage_plan, main


def test_runner_rejects_reverse_stage_range(capsys):
    assert main(["--from-stage", "R4", "--to-stage", "R3", "--dry-run"]) == 2
    assert "precede" in capsys.readouterr().out


def test_runner_dry_run_keeps_exactly_one_lora_stage(capsys):
    assert main(["--from-stage", "R0", "--to-stage", "R6", "--dry-run"]) == 0
    output = capsys.readouterr().out
    assert output.count('"R5"') == 1


def test_pipeline_plan_contains_three_capacity_three_lr_three_seed_and_one_lora():
    plan = build_stage_plan()

    assert [item["stage"] for item in plan].count("R5") == 1
    assert sum(item["stage"] == "R1" for item in plan) == 3
    assert sum(item["stage"] == "R2" for item in plan) == 3
    assert sum(item["stage"] == "R3" for item in plan) == 3
