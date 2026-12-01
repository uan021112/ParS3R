"""View a ParS3R reconstruction interactively, from images or a saved scene."""

import argparse
from pathlib import Path

import torch

from pars3r._cli import add_inference_options, predict_from_args
from pars3r.viewer_data import ViewerData


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, help="Reopen an output directory created with --save-predictions (no checkpoint needed)")
    add_inference_options(parser, require_inputs=False)
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: loopback only)")
    parser.add_argument("--port", type=int, default=8080, help="Preferred HTTP port (default: 8080)")
    parser.add_argument("--max-points", type=int, default=200_000, help="Maximum points sent to the browser after filtering (default: 200000)")
    args = parser.parse_args()
    if args.scene is not None:
        if args.checkpoint is not None or args.images is not None:
            parser.error("--scene cannot be combined with --checkpoint or --images")
    elif args.checkpoint is None or args.images is None:
        parser.error("provide either --scene DIR or both --checkpoint FILE and --images PATH [PATH ...]")
    if not 1 <= args.port <= 65535 or args.max_points < 1:
        parser.error("--port must be in [1, 65535] and --max-points must be positive")

    try:
        import viser
    except ModuleNotFoundError as exc:
        if exc.name != "viser":
            raise
        parser.error("the viewer needs Viser; install it with: python -m pip install '.[demo]'")
    from pars3r.viewer import populate_viewer

    if args.scene is not None:
        try:
            data = ViewerData.load(args.scene)
        except (FileNotFoundError, ValueError, KeyError) as exc:
            parser.error(str(exc))
    else:
        prediction = predict_from_args(parser, args)
        data = ViewerData.from_prediction(prediction)
        used_cuda = prediction.depth.is_cuda
        del prediction
        if used_cuda:
            torch.cuda.empty_cache()  # The web server only needs CPU arrays after inference.

    server = viser.ViserServer(host=args.host, port=args.port, label="ParS3R", verbose=False)
    try:
        populate_viewer(server, data, max_points=args.max_points)
        print(f"ParS3R viewer ready: http://{args.host}:{server.get_port()} (Ctrl+C to stop)", flush=True)
        server.sleep_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()


if __name__ == "__main__":
    main()
