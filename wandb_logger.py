"""W&B logging glue. Deliberately separate from ppo.py.

ppo.py stays import-free of wandb so it runs and tests offline. train() takes a
`logger` argument and calls it as:

    logger({"charts/episodic_return": 123.0, "global_step": 4096})

Metric names match CleanRL's exactly, which is the whole point — it's what lets
our runs be overlaid against openrlbenchmark/cleanrl:

    charts/episodic_return    charts/episodic_length
    charts/learning_rate      charts/SPS
    losses/policy_loss        losses/value_loss
    losses/entropy            losses/approx_kl
    losses/clipfrac           losses/explained_variance

Every call should include "global_step". It's registered as the x-axis for all
metrics, so runs of differing length still share a comparable axis.
"""

CLEANRL_METRICS = (
    "charts/episodic_return",
    "charts/episodic_length",
    "charts/learning_rate",
    "charts/SPS",
    "losses/policy_loss",
    "losses/value_loss",
    "losses/entropy",
    "losses/approx_kl",
    "losses/clipfrac",
    "losses/explained_variance",
)


class NullLogger:
    """Does nothing. The default, so training never depends on W&B."""

    def __call__(self, metrics):
        pass

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class WandbLogger:
    """One W&B run. Use as a context manager so finish() always happens.

    Args:
        env_id:   e.g. "CartPole-v1"
        seed:     int, recorded in config so runs are groupable by seed
        config:   hyperparameters dict
        project:  W&B project name
        entity:   W&B entity (None = your default)
        exp_name: recorded as config.exp_name, matching how CleanRL tags runs
        mode:     "online", "offline", or "disabled"
    """

    def __init__(
        self,
        env_id,
        seed,
        config=None,
        project="ppo-from-scratch",
        entity=None,
        exp_name="ppo",
        mode="online",
        tags=None,
    ):
        import wandb

        self._wandb = wandb
        full_config = dict(config or {})
        # env_id / exp_name / seed are the keys openrlbenchmark queries on, so
        # record them even though they're also in the run name.
        full_config.update(env_id=env_id, exp_name=exp_name, seed=seed)

        self.run = wandb.init(
            project=project,
            entity=entity,
            name=f"{env_id}__{exp_name}__{seed}",
            group=env_id,
            job_type=exp_name,
            tags=tags or [exp_name, env_id],
            config=full_config,
            mode=mode,
            reinit=True,
        )

        # Make global_step the x-axis for everything rather than W&B's own
        # internal step counter, which increments per log() call.
        wandb.define_metric("global_step")
        wandb.define_metric("*", step_metric="global_step")

    @property
    def url(self):
        return self.run.url if self.run is not None else None

    def __call__(self, metrics):
        self._wandb.log(metrics)

    def close(self):
        if self.run is not None:
            self.run.finish()
            self.run = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def make_logger(track, **kwargs):
    """WandbLogger when track is truthy, NullLogger otherwise."""
    return WandbLogger(**kwargs) if track else NullLogger()
