"""Control for the shared context, projection and mask shape cutoffs."""
from .pano_final import cfg, policy
from .pano_eval import run, SEEDS


def variant(**kw):
    return cfg(**dict(dict(consensus=False), **kw))


GUARD = {
    "prior_only": variant(head="prior"),
    "pixel_only": variant(head="pixel"),
    "view_only": variant(head="view"),
    "no_projection": variant(head="tile"),
    "recover": variant(project=True),
    "hybrid": variant(lid_prior=True),
    "hybrid_view": variant(head="view", lid_prior=True),
    "hybrid_pixel": variant(head="pixel", lid_prior=True),
    "hybrid_tile": variant(head="tile", lid_prior=True),
    "hybrid_nolink": variant(lid_prior=True, link=False),
    "hybrid_proj": variant(lid_prior=True, project=True),
    "hybrid_soft": variant(lid_prior=True, threshold=0.2),
    "hybrid_strict": variant(lid_prior=True, threshold=0.4),
    "less_shape": variant(lid_prior=True, aspect=2, area=8),
    "more_shape": variant(lid_prior=True, aspect=4, area=12),
}

if __name__ == "__main__":
    run(
        SEEDS,
        GUARD,
        tag="guard",
        keep=("hybrid", "hybrid_pixel", "prior_only", "hybrid_tile"),
        decoder=policy,
    )
