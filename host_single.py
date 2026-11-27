import argparse
import cache_dit
import logging
import os
import signal
import time
import torch
from DeepCache import DeepCacheSDHelper
from flask import Flask, request, cli
from modules.host_common import (
    GENERIC_HOST_ARGS,
    GENERIC_HOST_ARGS_TOGGLES,
    CommonHost,
    get_deepcache_config,
    get_cache_dit_config,
)
from modules.utils import clean, pickle_and_encode_b64


app = Flask(__name__)
base = None
backend_config = None
enable_cache_dit_runonce = False
identifier = None


def initialize_environment():
    global base
    logging.getLogger("werkzeug").setLevel(logging.CRITICAL)
    logging.getLogger("flask").setLevel(logging.CRITICAL)
    logging.getLogger("werkzeug").disabled = True
    logging.getLogger("flask").disabled = True
    cli.show_server_banner = lambda *_: None

    base = CommonHost()
    base.local_rank = 0
    base.set_logger()
    base.initialized = True


def run_host():
    parser = argparse.ArgumentParser()
    for k, v in GENERIC_HOST_ARGS.items():
        parser.add_argument(f"--{k}", type=v, default=None)
    for e in GENERIC_HOST_ARGS_TOGGLES:
        parser.add_argument(f"--{e}", action="store_true")
    args = parser.parse_args()

    torch._logging.set_logs(all=logging.CRITICAL)
    _single_host(args)


def _single_host(args):
    base.log(0, "ℹ️ Starting Flask host", rank_0_only=False)
    app.run(host="localhost", port=args.port, debug=False, use_reloader=False)


@app.route("/<path>", methods=["GET", "POST"])
def handle_path(path):
    match path:
        # status
        case "initialize":
            return base.get_initialized_flask()
        case "applied":
            return base.get_applied()
        case "progress":
            return base.get_progress_flask()

        # generation
        case "apply":
            return apply_pipeline(request.json)
        case "generate":
            return generate_image(request.json)
        case "offload":
            return offload_modules()
        case "sleep":
            return "Operation not supported by this host", 500
        case "wake":
            return "Operation not supported by this host", 500
        case "close":
            close_host()
            return "", 200
        case _:
            return "", 404


def apply_pipeline(data):
    global backend_config, enable_cache_dit_runonce
    # Params:
    # deep_cache
    # deep_cache_interval
    # deep_cache_id
    # cache_dit
    backend_config = data.get("backend")
    assert backend_config is not None, "Backend configuration must be provided"
    with torch.no_grad():
        result = base.setup_pipeline(data, backend_name="single")
        if result[1] == 200:
            if len(base.device_map_modules) == 0:
                base.pipe = base.pipe.to("cuda")
            enable_cache_dit_runonce = False
        return result


def generate_image(data):
    global enable_cache_dit_runonce
    data = base.prepare_inputs(data)

    base.move_pipe_components_to_device("cuda")
    with torch.inference_mode():
        torch.cuda.reset_peak_memory_stats()

        # inference kwargs
        kwargs = base.setup_inference(data)

        # caching
        enable_deepcache = base.can_use_deepcache is True and backend_config.get("deepcache_config") is not None
        enable_cache_dit = base.can_use_cachedit is True and backend_config.get("cache_dit_config") is not None
        deepcache_config = None
        cache_dit_config = None
        if enable_deepcache:
            deepcache_config = backend_config.get("deepcache_config")
        if enable_cache_dit:
            cache_dit_config = backend_config.get("cache_dit_config")

        # inference
        if enable_deepcache:
            helper = DeepCacheSDHelper(pipe=base.pipe)
            dc_config = get_deepcache_config(deepcache_config)
            helper.set_params(**dc_config)
            helper.enable()
            base.log(1, "ℹ️ DeepCache enabled", rank_0_only=False)
        if enable_cache_dit:
            cd_config = get_cache_dit_config(cache_dit_config)
            if not enable_cache_dit_runonce:
                cache_dit.enable_cache(base.pipe, num_inference_steps=kwargs["num_inference_steps"], verbose=False, **cd_config)
                enable_cache_dit_runonce = True
                base.log(1, "ℹ️ CacheDiT enabled", rank_0_only=False)
            else:
                base.log(1, "ℹ️ Using CacheDiT", rank_0_only=False)
            cache_dit.refresh_context(
                base.pipe.transformer, num_inference_steps=kwargs["num_inference_steps"], verbose=False, **cd_config
            )

        start_time = time.perf_counter()
        output = base.pipe(**kwargs)
        end_time = time.perf_counter()
        base.log(1, f"⏱️ Processing time: {end_time - start_time:0.3f}")
        if enable_deepcache:
            helper.disable()
            base.log(1, "ℹ️ DeepCache disabled", rank_0_only=False)

        # clean up
        clean()

        # output
        if output is not None:
            if base.is_image_model:
                if base.pipeline_name in ["StableDiffusionUpscalePipeline"]:
                    output = output.images[0]
                else:
                    output_images = output.images
                    output_images = base.get_output_images(output_images, data)
                    images = base.convert_latent_to_image(output_images)
                    latents = base.convert_latent_to_output_latent(output_images)
                    images = pickle_and_encode_b64(images)
                    latents = pickle_and_encode_b64(latents)
                    return {
                        "message": "OK",
                        "output": images,
                        "latent": latents,
                        "is_image": True,
                    }
            else:
                output = output.frames[0]
            output = pickle_and_encode_b64(output)
            return {
                "message": "OK",
                "output": output,
                "is_image": False,
            }
        else:
            return {
                "message": "No image from pipeline",
                "output": None,
                "is_image": False,
            }


def offload_modules():
    result = base.move_pipe_components_to_device("cpu")
    return result


def close_host():
    global backend_config, base
    base.log(1, "🛑 Received exit signal - shutting down", rank_0_only=False)
    backend_config = None
    base.close_pipeline()
    base = None
    os.kill(os.getpid(), signal.SIGTERM)
    return


if __name__ == "__main__":
    initialize_environment()
    run_host()
