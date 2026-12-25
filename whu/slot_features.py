"""Extract frozen observation embeddings and soft scores for each outer fold.
Every source model (including for the two training routes) excludes the holdout.
"""
import numpy as np
import torch
from .query_data import CITIES, ROOT as QUERY, raw, prepare
from .query_model import GlobalQuery
from .features import SEEDS
from .joint import JointHead
from .pixel_decoder import Decoder, FOLDER
from .visual_pose import OUT

ROOT = OUT / "slots"


def restore(model, path, held, seed, kind):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if (ck["held"], ck["seed"], ck.get("mode", ck.get("arm"))) != (held, seed, kind):
        raise ValueError(f"Fold mismatch: {path}")
    model.load_state_dict(ck["state"])


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ROOT.mkdir(exist_ok=True, parents=True)
    records = [raw(city) for city in CITIES]
    scene_net = GlobalQuery("aligned_cross").to(device).eval()
    memory = JointHead().to(device).eval()
    decoder = Decoder().to(device).eval()
    for held, city in enumerate(CITIES):
        batches = [prepare(r, held, device) for r in records]
        stores = [[] for _ in CITIES]
        for seed in SEEDS:
            name = f"{city}_{seed}.pt"
            restore(
                scene_net, QUERY / "aligned_cross" / name, held, seed, "aligned_cross"
            )
            restore(memory, OUT / "detached" / name, held, seed, "detached")
            restore(decoder, FOLDER / "identity" / name, held, seed, "identity")
            for b, r, store in zip(batches, records, stores):
                x = b["x"][:, :23]
                pair = b["pair"][:, :, :29]
                past = b["time"][:, None] > b["time"][None]
                f = memory.memory(x, pair, past)
                back = memory.memory(x, pair, past.T)
                g, p, o, _ = r[1]
                sim = decoder(*(torch.as_tensor(v, device=device) for v in (g, p, o)))[
                    2
                ]
                token = []
                hook = scene_net.post.register_forward_hook(
                    lambda m, i, y: token.append(y)
                )
                try:
                    a, u, v = scene_net(b)[:3]
                finally:
                    hook.remove()
                store.append(
                    [
                        w.cpu().numpy()
                        for w in (
                            f.softmax(1),
                            back.softmax(1),
                            sim,
                            a.softmax(1),
                            u.softmax(1),
                            v.softmax(1),
                            token[0],
                        )
                    ]
                )
        for j, (b, r, store) in enumerate(zip(batches, records, stores)):
            keys = ("forward", "backward", "similarity", "anchor", "qf", "qb", "token")
            values = dict(zip(keys, [np.mean(v, axis=0) for v in zip(*store)]))
            if j == held:
                for folder, fields in (
                    (OUT / "detached", ("forward", "backward")),
                    (FOLDER / "identity", ("similarity",)),
                    (QUERY / "aligned_cross", ("anchor", "forward", "backward")),
                ):
                    with np.load(folder / f"{city}.npz") as z:
                        for k in fields:
                            key = (
                                {"forward": "qf", "backward": "qb"}.get(k, k)
                                if folder.name == "aligned_cross"
                                else k
                            )
                            np.testing.assert_allclose(
                                values[key], z[k], atol=2e-5, rtol=2e-5
                            )
            np.savez(
                ROOT / f"{city}_{CITIES[j]}.npz",
                held=held,
                ix=r[0].ix,
                t=r[4],
                cat=r[5],
                x=r[2],
                pair=r[3],
                seeds=SEEDS,
                **values,
            )
        print("checked", city, flush=True)


if __name__ == "__main__":
    main()
