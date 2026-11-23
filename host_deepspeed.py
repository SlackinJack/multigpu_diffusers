import argparse
import cache_dit
import datetime
import deepspeed
import logging
import os
import signal
import time
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from DeepCache import DeepCacheSDHelper
from flask import Flask, request, jsonify, cli
import modules.host_common as Common
from modules.host_common import (
    CommonHost,
    GENERIC_HOST_ARGS,
    GENERIC_HOST_ARGS_TOGGLES,
    get_cache_dit_config,
    get_deepcache_config,
)
from modules.utils import clean, pickle_and_encode_b64


app = Flask(__name__)
base = None
backend_config = None
enable_cache_dit_runonce = False


def initialize_distributed_environment():
    global base
    logging.getLogger("werkzeug").setLevel(logging.CRITICAL)
    logging.getLogger("flask").setLevel(logging.CRITICAL)
    logging.getLogger("werkzeug").disabled = True
    logging.getLogger("flask").disabled = True
    cli.show_server_banner = lambda *_: None

    base = CommonHost()
    mp.set_start_method("spawn", force=True)
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl", device_id=local_rank, timeout=datetime.timedelta(days=1))
    base.local_rank = local_rank
    base.set_logger()
    base.initialized = True
    return


def run_host():
    parser = argparse.ArgumentParser()
    for k, v in GENERIC_HOST_ARGS.items():
        parser.add_argument(f"--{k}", type=v, default=None)
    for e in GENERIC_HOST_ARGS_TOGGLES:
        parser.add_argument(f"--{e}", action="store_true")
    args = parser.parse_args()

    torch._logging.set_logs(all=logging.CRITICAL)
    if base.local_rank == 0:
        base.log(1, "ℹ️ Starting Flask host on rank 0")
        app.run(host="localhost", port=args.port, debug=False, use_reloader=False)
    else:
        while True:
            base.log(0, "⏳ Waiting for tasks", rank_0_only=False)
            params = [{"stop": True}]
            dist.broadcast_object_list(params, src=0)
            data = params[0]
            if data.get("stop") is not None:
                base.log(0, "🛑 Received exit signal - shutting down", rank_0_only=False)
                close_host()
                return
            elif data.get("sleep") is not None and data.get("time") is not None:
                t = data.get("time")
                base.log(0, f"💤 Received sleep signal - pausing for {t} seconds", rank_0_only=False)
                time.sleep(int(t))
                base.log(0, "⏰ Sleep finished", rank_0_only=False)
            else:
                base.log(0, "📋 Received task", rank_0_only=False)
                if data.get("checkpoint") is not None:
                    apply_pipeline_parallel(data)
                elif data.get("seed") is not None:
                    generate_image_parallel(data)
                else:
                    raise Exception("Unknown data type")
    return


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
            return "Operation not supported by this host", 500
        case "sleep":
            return handle_sleep(request.json)
        case "close":
            base.log(0, "🛑 Received exit signal - shutting down", rank_0_only=False)
            dist.broadcast_object_list([{"stop": True}], src=0)
            close_host()
            # raise HostShutdown
            return "", 200
        case _:
            return "", 404


def close_host():
    global backend_config, dist
    backend_config = None
    base.close_pipeline()
    dist.barrier()
    dist.destroy_process_group()
    dist = None
    os.kill(os.getpid(), signal.SIGTERM)
    return


def apply_pipeline(data):
    dist.broadcast_object_list([data], src=0)
    response = apply_pipeline_parallel(data)
    return response


def generate_image(data):
    dist.broadcast_object_list([data], src=0)
    response = generate_image_parallel(data)
    return jsonify(response)


def handle_sleep(data):
    dist.broadcast_object_list([data], src=0)
    return "", 200


def apply_pipeline_parallel(data):
    global backend_config, enable_cache_dit_runonce
    # Params:
    # deep_cache
    # deep_cache_interval
    # deep_cache_id
    # cache_dit
    backend_config = data.get("backend")
    assert backend_config is not None, "Backend configuration must be provided"

    wrap_transformer = backend_config["wrap_transformer"]
    wrap_encoder = backend_config["wrap_encoder"]
    wrap_vae = backend_config["wrap_vae"]
    wrap_misc = backend_config["wrap_misc"]

    # with torch.no_grad():
    result = base.setup_pipeline(data, backend_name="deepspeed")
    dist.barrier()
    if result[1] == 200:
        base.log(1, "ℹ️ Initializing DeepSpeed")

        # TODO: user configuration
        ds_config = {
            # "kernel_inject": True,
            "tensor_parallel": {
                "tp_size": dist.get_world_size(),
            },
            "dtype": "fp16",  # TODO: config
            "enable_cuda_graph": False,
        }

        for k in Common.TRANSFORMER_MODULE_NAMES:
            if hasattr(base.pipe, k):
                model = getattr(base.pipe, k)
                if model is not None:
                    if wrap_transformer is True:
                        engine = deepspeed.init_inference(model=model, config=ds_config)
                        setattr(base.pipe, k, engine.module)
                    elif k not in base.offloaded_modules:
                        setattr(base.pipe, k, model.to(f"cuda:{base.local_rank}"))
            dist.barrier()

        for k in Common.ENCODER_MODULE_NAMES:
            if hasattr(base.pipe, k):
                model = getattr(base.pipe, k)
                if model is not None:
                    if wrap_encoder is True:
                        engine = deepspeed.init_inference(model=model, config=ds_config)
                        setattr(base.pipe, k, engine.module)
                    elif k not in base.offloaded_modules:
                        setattr(base.pipe, k, model.to(f"cuda:{base.local_rank}"))
            dist.barrier()

        for k in Common.VAE_MODULE_NAMES:
            if hasattr(base.pipe, k):
                model = getattr(base.pipe, k)
                if model is not None:
                    if wrap_vae is True:
                        engine = deepspeed.init_inference(model=model, config=ds_config)
                        setattr(base.pipe, k, engine.module)
                    elif k not in base.offloaded_modules:
                        setattr(base.pipe, k, model.to(f"cuda:{base.local_rank}"))
            dist.barrier()

        for k in Common.MISC_MODULE_NAMES:
            if hasattr(base.pipe, k):
                model = getattr(base.pipe, k)
                if model is not None:
                    if wrap_misc is True:
                        engine = deepspeed.init_inference(model=model, config=ds_config)
                        setattr(base.pipe, k, engine.module)
                    elif k not in base.offloaded_modules and hasattr(model, "to"):
                        setattr(base.pipe, k, model.to(f"cuda:{base.local_rank}"))
            dist.barrier()

        enable_cache_dit_runonce = False
    return result


def generate_image_parallel(data):
    global enable_cache_dit_runonce

    if base.local_rank < dist.get_world_size():
        data = base.prepare_inputs(data)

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
                base.log(0, "ℹ️ DeepCache enabled", rank_0_only=False)
            if enable_cache_dit:
                cd_config = get_cache_dit_config(cache_dit_config)
                if not enable_cache_dit_runonce:
                    cache_dit.enable_cache(
                        base.pipe, num_inference_steps=kwargs["num_inference_steps"], verbose=False, **cd_config
                    )
                    enable_cache_dit_runonce = True
                    base.log(0, "ℹ️ CacheDiT enabled", rank_0_only=False)
                else:
                    base.log(0, "ℹ️ Using CacheDiT", rank_0_only=False)
                cache_dit.refresh_context(
                    base.pipe.transformer, num_inference_steps=kwargs["num_inference_steps"], verbose=False, **cd_config
                )

            start_time = time.perf_counter()
            output = base.pipe(**kwargs)
            end_time = time.perf_counter()
            base.log(0, f"⏱️ Processing time: {end_time - start_time:0.3f}")
            if enable_deepcache:
                helper.disable()
                base.log(0, "ℹ️ DeepCache disabled", rank_0_only=False)

        # clean up
        clean()

        # output
        if base.local_rank == 0:
            if output is not None:
                if base.is_image_model:
                    if base.pipeline_name in ["StableDiffusionUpscalePipeline"]:
                        output = output.images[0]
                    else:
                        base.pipe.vae = base.pipe.vae.to("cuda:0")
                        output_images = output.images
                        output_images = base.get_output_images(output_images, data)
                        images = base.convert_latent_to_image(output_images)
                        latents = base.convert_latent_to_output_latent(output_images)
                        images = pickle_and_encode_b64(images)
                        latents = pickle_and_encode_b64(latents)
                        base.pipe.vae = base.pipe.vae.to("cpu")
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


if __name__ == "__main__":
    initialize_distributed_environment()
    run_host()
