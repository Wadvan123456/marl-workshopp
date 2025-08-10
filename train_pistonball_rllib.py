# train_pistonball_rllib.py - Example training script (Ray RLlib + PettingZoo)
import os
import ray
from ray import tune
from ray.rllib.env.wrappers.pettingzoo_env import ParallelPettingZooEnv
from ray.rllib.agents.ppo import PPOTrainer
from pettingzoo.sisl import pistonball_v6
import boto3

def make_env(config=None):
    env = pistonball_v6.parallel_env()
    return env

if __name__ == "__main__":
    ray.init(ignore_reinit_error=True)
    tune.register_env("pistonball", lambda cfg: ParallelPettingZooEnv(make_env()))

    env = pistonball_v6.parallel_env()
    policy_graph = {
        "policy_0": (None, env.observation_space("player_0"), env.action_space("player_0"), {})
    }

    def policy_mapping_fn(agent_id):
        return "policy_0"

    config = {
        "env": "pistonball",
        "num_workers": 1,
        "framework": "tf",
        "multiagent": {
            "policies": policy_graph,
            "policy_mapping_fn": policy_mapping_fn,
        },
        "env_config": {},
        "log_level": "INFO",
    }

    stop = {"training_iteration": 10}
    analysis = tune.run("PPO", config=config, stop=stop, local_dir="./results")

    # upload sample checkpoint if available
    last_checkpoint = None
    for trial in analysis.trials:
        cp = trial.checkpoint.value
        if cp:
            last_checkpoint = cp
    if last_checkpoint and os.environ.get("WORKSHOP_S3_BUCKET"):
        s3 = boto3.client("s3")
        bucket = os.environ.get("WORKSHOP_S3_BUCKET")
        key = "checkpoints/pistonball_checkpoint.tar"
        try:
            s3.upload_file(last_checkpoint, bucket, key)
            print("Uploaded checkpoint to s3://%s/%s" % (bucket, key))
        except Exception as e:
            print("Failed to upload checkpoint:", e)
    ray.shutdown()
