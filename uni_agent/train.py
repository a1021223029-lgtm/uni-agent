"""Run verl PPO with optional Uni-Agent prefix sampling configured before trainer creation."""

import hydra
from omegaconf import OmegaConf


def configure_prefix_sampling(config):
    af = OmegaConf.select(config, "actor_rollout_ref.rollout.custom.agent_framework")
    if af is None:
        return
    enabled = af.get("prefix_sampling", False)
    baseline = af.get("fixed_rollout_budget", False)
    if type(enabled) is not bool or type(baseline) is not bool:
        raise ValueError("prefix_sampling and fixed_rollout_budget must be booleans")
    greso = af.get("greso", False)
    if type(greso) is not bool:
        raise ValueError("greso must be a boolean")
    if not (enabled or baseline or greso):
        return

    trainer = config.trainer.v1
    mode = trainer.trainer_mode
    if mode not in ("sync", "colocate_async", "separate_async"):
        raise ValueError(f"Unsupported trainer mode {mode!r}")
    if af.get("use_tree_trajectory_manager", False):
        raise ValueError("Prefix replay requires linear GatewaySession trajectories")
    if enabled and config.actor_rollout_ref.rollout.n < 3:
        raise ValueError("Prefix sampling requires rollout.n >= 3 for skewed binary rewards")
    if mode == "separate_async":
        updates = trainer.separate_async.parameter_sync_step
        if config.data.train_batch_size != updates * config.actor_rollout_ref.actor.ppo_mini_batch_size:
            raise ValueError("separate_async requires train_batch_size = parameter_sync_step * ppo_mini_batch_size")

    custom = trainer.sampler.custom_sampler
    if af.get("framework_class_fqn") or custom.path or custom.name:
        raise ValueError("Prefix sampling requires the default Uni-Agent framework and verl sampler")

    # The V1 buffer is built before the rollout adapter. Disable trainer-side
    # filtering and refill together so discarded groups still spend their slot.
    OmegaConf.update(af, "framework_class_fqn", "uni_agent.prefix_framework.PrefixFramework", force_add=True)
    custom.path = "pkg://uni_agent.prefix_buffer"
    custom.name = "BudgetSyncBuffer" if mode == "sync" else "BudgetAsyncBuffer"
    if greso:
        if mode != "colocate_async" or enabled or trainer.colocate_async.get("num_warmup_batches", 0):
            raise ValueError("GRESO requires colocate_async with no warmup and no prefix sampling")
        if config.data.get("custom_dataloader") or config.data.shuffle or not config.trainer.total_training_steps:
            raise ValueError("GRESO requires ordered data, explicit total_training_steps and no other custom loader")
        if config.actor_rollout_ref.rollout.n != 8:
            raise ValueError("This GRESO recipe uses binary groups of 8")
        OmegaConf.update(
            config,
            "data.custom_dataloader",
            {
                "_target_": "uni_agent.greso.GresoLoader",
                "n": config.actor_rollout_ref.rollout.n,
            },
            force_add=True,
        )
        custom.name = "GresoAsyncBuffer"
    trainer.sampler.max_off_policy_strategy = "wait"
    trainer.sampler.sync_refill_failed_groups = False
    config.algorithm.filter_groups.enable = False


@hydra.main(config_path="pkg://verl.trainer.config", config_name="ppo_trainer", version_base=None)
def main(config):
    from verl.trainer.main_ppo import main as verl_main

    configure_prefix_sampling(config)
    verl_main(config)


if __name__ == "__main__":
    main()
