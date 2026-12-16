"""harnesses/rpent_libero/harness.yaml: the commands it gives RPent (no GPU, no RPent checkout needed)."""
from __future__ import annotations

import sys

from conftest import ROOT

sys.path.insert(0, str(ROOT))
import agenticroborl.trainer.rl.harness_config as HC  # noqa: E402


def test_rpent_eval_cmd_carries_the_wrap_up_rule_of_its_run(tmp_path):
    """the RPent LIBERO-PRO evaluation passes --finish-rule direct (every Robo-MOPD evaluation did) unless
    --var finish_rule_args= turns it off (the v006 run's evaluations); the training rollouts never pass it"""
    ports = {"gpu": "0", "model_port": "18100", "proxy_port": "18200", "vla_port": "18300", "sam3_port": "18400"}

    def cmds(**extra):
        cfg = HC.apply_vars(HC.load(ROOT / "harnesses" / "rpent_libero" / "harness.yaml"), {**ports, **extra})
        v = HC.episode_vars(cfg, cfg["tasks_list"][0], 1, 0, tmp_path, "w", {"round": 0}, direct=True)
        return HC.fmt(cfg["eval"]["cmd"], "eval.cmd", **v), HC.fmt(cfg["episode"]["cmd"], "episode.cmd", **v)

    ev, train = cmds()
    assert ev.split()[-2:] == ["--finish-rule", "direct"] and "--finish-rule" not in train
    ev, _ = cmds(finish_rule_args="")
    assert "--finish-rule" not in ev and ev.split()[-1] == "3407"
