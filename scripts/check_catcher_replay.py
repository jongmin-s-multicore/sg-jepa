#!/usr/bin/env python3
"""Replay the recorded expert actions in the Arm Catcher Ball evaluation environment.

If the environment moves like the data generator, held-out episodes end as they were recorded: the
episodes the scripted expert solved are captured again, and the ones it failed are not.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import lance
import numpy as np

from sg_jepa.envs.catcher import ArmCatcherBallEnv, CatcherRuntime
from sg_jepa.evaluation.frozen_catcher import load_catcher_test_tasks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="generated Arm Catcher Ball data")
    parser.add_argument("--menagerie-root", type=Path, required=True)
    parser.add_argument("--successes", type=int, default=64, help="expert successes to replay")
    parser.add_argument("--failures", type=int, default=12, help="expert failures to replay")
    args = parser.parse_args()

    resolved, tasks = load_catcher_test_tasks(args.data, max_episodes=1_600)
    successes = [task for task in tasks if task["success"]][: args.successes]
    failures = [task for task in tasks if not task["success"]][: args.failures]
    dataset = lance.dataset(str(resolved))
    captured = {True: 0, False: 0}
    same_frame = 0
    with CatcherRuntime(args.menagerie_root) as runtime:
        for task in [*successes, *failures]:
            episode = int(task["episode_idx"])
            rows = dataset.to_table(
                columns=["step_idx", "action"], filter=f"episode_idx = {episode}"
            ).to_pylist()
            rows.sort(key=lambda row: int(row["step_idx"]))
            actions = np.asarray([row["action"] for row in rows], dtype=np.float32)
            environment = ArmCatcherBallEnv.from_episode_record(
                task, runtime=runtime, width=64, height=64
            )
            try:
                # The last row repeats the previous action and drives no transition.
                for action in actions[:-1]:
                    if environment.terminal:
                        break
                    environment.step(action)
                result = environment.result()
            finally:
                environment.close()
            metadata = task["episode_metadata"]
            if isinstance(metadata, str):
                metadata = json.loads(metadata)
            recorded_frame = metadata.get("capture_frame")
            success = bool(task["success"])
            captured[success] += result["captured"]
            same_frame += success and result["capture_frame"] == recorded_frame
            print(
                f"episode {episode}: g={task['gravity']:g} expert_success={success} "
                f"captured={result['captured']} capture_frame={result['capture_frame']} "
                f"recorded_frame={recorded_frame}",
                flush=True,
            )
    print(
        f"expert successes: {captured[True]} of {len(successes)} captured, "
        f"{same_frame} at the recorded frame"
    )
    print(f"expert failures: {captured[False]} of {len(failures)} captured")
    if captured[True] != len(successes) or captured[False]:
        raise SystemExit("the evaluation environment does not reproduce the recorded episodes")


if __name__ == "__main__":
    main()
