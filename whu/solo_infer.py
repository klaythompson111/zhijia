"""One independent ID network per held-out city. No other identity checkpoints."""
import argparse
import numpy as np
import torch
from .solo import Solo, batch
from .query_data import raw, prepare, CITIES
from .solo_train import ROOT
from .features import SEEDS


@torch.inference_mode()
def predict(city, verify=False, arm="metric"):
    held = CITIES.index(city)
    ck = torch.load(ROOT / arm / f"{city}.pt", weights_only=True, map_location="cpu")
    assert (ck["held"], ck["arm"], ck["seeds"][0]) == (held, arm, SEEDS[0])
    net = Solo(arm).eval()
    net.load_state_dict({k: v[0] for k, v in ck["params"].items()})
    r = raw(city)
    inp = batch(prepare(r, held, "cpu"))
    p = net(inp, offset=2.0)[0]
    ids = p.argmax(1).numpy() + 1
    if verify:
        from .decoder_predict import PRED

        mode = "solo_compact_single" if arm == "compact" else "solo_cal_single"
        with np.load(PRED / mode / f"{city}.npz") as z:
            np.testing.assert_array_equal(z["ids"], ids)
    np.savez(
        ROOT / f"{city}_{arm}_direct.npz",
        ix=r[0].ix,
        t=r[0].t,
        masks=r[0].masks,
        ids=ids,
        prob=p.numpy(),
    )
    print(
        city,
        len(ids),
        len(np.unique(ids)),
        sum(x.numel() for x in net.parameters()),
        flush=True,
    )


if __name__ == "__main__":
    torch.set_num_threads(2)
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--cities", choices=CITIES, nargs="+", default=CITIES)
    parser.add_argument("--arm", choices=["metric", "compact"], default="metric")
    args = parser.parse_args()
    for city in args.cities:
        predict(city, args.verify, args.arm)
