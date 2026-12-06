"""performance.py's recordings and report, and the published performance report."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from model_registry.model_tests import measured_shortfalls
from model_report.speech_transcript import STAGES, Step


def test_performance_meets_its_expected_values(
    performance: dict[str, Any], model_dir: Path, build_profile: str
) -> None:
    assert measured_shortfalls(model_dir, "performance", build_profile, performance) == []


def test_transcribes_faster_than_real_time(performance: dict[str, Any]) -> None:
    assert performance["metrics"]["rtfx"] > 1


def test_performance_records_the_execution_plan_the_browser_draws(performance: dict[str, Any]) -> None:
    assert list(performance["components"]) == ["model"]
    plan = performance["components"]["model"]["execution_plan"]
    assert (plan["schema"], plan["schema_version"]) == ("sima.neat.execution_plan", 1)
    assert plan["nodes"] and plan["edges"]


def test_performance_times_the_first_recordings_with_the_shared_speech_measurement(
    load_script, speech_measurement_clock, write_silent_fleurs, monkeypatch, tmp_path, capsys
):
    benchmark = load_script("performance")
    write_silent_fleurs(tmp_path / "dataset", {"3.wav": 9, "1.wav": 16, "2.wav": 15})
    for name in ("frontend.onnx", "vocab.json"):
        (tmp_path / name).write_text("{}")
    mpk = tmp_path / "encoder_mpk.tar.gz"
    mpk.write_bytes(b"encoder")
    heard = []
    plan = {"schema": "sima.neat.execution_plan"}

    class Transcriber:
        window_samples = 80000
        model = SimpleNamespace(execution_plan=lambda: SimpleNamespace(to_json=lambda: json.dumps(plan)))

        def __init__(self, *_):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def transcribe(self, audio):
            heard.append(len(audio) // 16000)
            # Half real time, however many overlapping windows the encoder ran.
            speech_measurement_clock.now += len(audio) / 16000 / 2
            # A first step, then two steps of 500 ms that spend half their time in the encoder.
            yield Step("", dict.fromkeys(STAGES, 0.0))
            for _ in range(2):
                yield Step("FULL TRANSCRIPT", {"features": 0.125, "encoder": 0.25, "decoder": 0.125})

    monkeypatch.setattr(benchmark, "Transcriber", Transcriber)
    arguments = ["--mpk", str(mpk), "--dataset", f"fleurs-en-us-test={tmp_path / 'dataset'}"]
    monkeypatch.setattr(sys, "argv", ["performance.py", *arguments, "--output", str(tmp_path / "results")])

    benchmark.main()

    # 1.wav and 2.wav hold 31 s, so 3.wav is left out: two warm-up passes and two measured ones.
    assert heard == [16, 15] * 4
    report = json.loads((tmp_path / "results/model-report.json").read_text(encoding="utf-8"))
    metrics = report["metrics"]
    assert metrics["rtfx"] == 2 and metrics["latency_avg_ms"] == 500
    assert [metrics[f"{stage}_latency_ms"] for stage in ("feature", "encoder", "decoder")] == [125, 250, 125]
    assert "throughput_fps" not in metrics
    assert "fleurs-en-us-test recordings" in report["workload"]
    assert "5 s windows that advance by 4 s" in report["workload"]
    assert report["components"]["model"] == {
        "execution_plan": plan,
        "mla_layer_stats": {"status": "not requested", "layers": []},
        "mla_stage_stats": {"status": "not requested", "stages": []},
    }
    timings = json.loads((tmp_path / "results/asr-timings.json").read_text(encoding="utf-8"))
    assert timings["transcripts"] == {"1.wav": "FULL TRANSCRIPT", "2.wav": "FULL TRANSCRIPT"}
    assert json.loads(capsys.readouterr().out)["rtfx"] == 2
