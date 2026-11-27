import argparse
import cache_dit
import datetime
import logging
import os
import signal
import time
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from collections import Counter
from DeepCache import DeepCacheSDHelper
from flask import Flask, request, jsonify, cli
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard, CPUOffloadPolicy
import modules.host_common as Common
from modules.host_common import (
    GENERIC_HOST_ARGS,
    GENERIC_HOST_ARGS_TOGGLES,
    CommonHost,
    get_deepcache_config,
    get_cache_dit_config,
)
from modules.utils import clean, pickle_and_encode_b64, delete_lock_identifier, generate_random


app = Flask(__name__)
base = None
backend_config = None
enable_cache_dit_runonce = False
identifier = None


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


def run_host():
    parser = argparse.ArgumentParser()
    for k, v in GENERIC_HOST_ARGS.items():
        parser.add_argument(f"--{k}", type=v, default=None)
    for e in GENERIC_HOST_ARGS_TOGGLES:
        parser.add_argument(f"--{e}", action="store_true")
    args = parser.parse_args()

    torch._logging.set_logs(all=logging.CRITICAL)
    if base.local_rank == 0:
        _rank_0_host(args)
    else:
        _rank_x_host()


def _rank_0_host(args):
    base.log(0, f"ℹ️ Starting Flask host on rank {base.local_rank}")
    app.run(host="localhost", port=args.port, debug=False, use_reloader=False)


def _rank_x_host():
    global identifier
    while True:
        if identifier is None or base.get_sleeping(identifier) is False:
            base.log(1, "⏳ Waiting for tasks", rank_0_only=False)
            params = [{"stop": True}]
            dist.broadcast_object_list(params, src=0)
            data = params[0]
            if data.get("stop") is not None:
                base.log(1, "🛑 Received exit signal - shutting down", rank_0_only=False)
                _close_host()
            elif data.get("sleep") is not None:
                base.log(1, "💤 Received sleep signal - going to sleep", rank_0_only=False)
                identifier = data["sleep"]
                base.set_sleeping(identifier)
            elif data.get("checkpoint") is not None:
                if data.get("logging_level") is not None and Common.get_logging_level(data["logging_level"]) > 0:
                    base.log(1, "📋 Received initialization task", rank_0_only=False)
                _apply_pipeline(data)
            elif data.get("seed") is not None:
                base.log(1, "📋 Received generate task", rank_0_only=False)
                _generate_image(data)
            elif data.get("offload") is not None:
                base.log(1, "📋 Received offload task", rank_0_only=False)
                _offload_modules()
            else:
                raise Exception("Unknown data type")
        else:
            time.sleep(3)


@app.route("/<path>", methods=["GET", "POST"])
def handle_path(path):
    match path:
        # status
        case "initialize":
            handle_wake()
            return base.get_initialized_flask()
        case "applied":
            handle_wake()
            return base.get_applied()
        case "progress":
            return base.get_progress_flask()

        # generation
        case "apply":
            handle_wake()
            return apply_pipeline(request.json)
        case "generate":
            handle_wake()
            return generate_image(request.json)
        case "offload":
            handle_wake()
            return offload_modules()
        case "sleep":
            return handle_sleep()
        case "wake":
            return handle_wake()
        case "close":
            handle_wake()
            close_host()
            return "", 200
        case _:
            return "", 404


def handle_sleep():
    global identifier
    if identifier is None:
        identifier = generate_random(32)
        data = {"sleep": identifier}
        dist.broadcast_object_list([data], src=0)
        return "", 200
    else:
        return "", 500


def handle_wake():
    global identifier
    if identifier is not None:
        delete_lock_identifier(identifier)
        time.sleep(5)
        identifier = None
        base.log(1, "⏰ Worker woke up", rank_0_only=False)
    return "", 200


def apply_pipeline(data):
    dist.broadcast_object_list([data], src=0)
    response = _apply_pipeline(data)
    return response


def _apply_pipeline(data):
    global backend_config, enable_cache_dit_runonce
    # Params:
    # deep_cache
    # deep_cache_interval
    # deep_cache_id
    # cache_dit
    backend_config = data.get("backend")
    assert backend_config is not None, "Backend configuration must be provided"

    shard_transformer = backend_config["shard_transformer"]
    shard_encoder = backend_config["shard_encoder"]
    shard_vae = backend_config["shard_vae"]
    shard_misc = backend_config["shard_misc"]

    result = base.setup_pipeline(data, backend_name="fsdp")
    dist.barrier()

    if result[1] == 200:
        base.log(1, "ℹ️ Initializing FSDP")

        # TODO: target names should be up to the user
        def shard_model(model, mesh):
            target_names = ["unet", "transformer", "model", "block", "2d", "3d", "causal", "encode", "decode"]
            exclude_names = ["attn", "attention", "embed", "process", "modulation", "rotary", "resnet"]  # "layer"
            modules = list(model.modules())

            def matches(name, patterns):
                name = name.lower()
                return any(pattern.lower() in name for pattern in patterns)

            targets = [
                module
                for module in modules
                if module is not model
                and matches(type(module).__name__, target_names)
                and not matches(type(module).__name__, exclude_names)
            ]

            class_counts = Counter(type(module).__name__ for module in targets)
            for class_name, count in class_counts.items():
                base.log(2, f"ℹ️ Sharding {class_name}: {count} instance(s)")

            # Shard deepest matching modules first, then the root.
            for module in reversed(targets):
                fully_shard(module, mesh=mesh, reshard_after_forward=True, offload_policy=CPUOffloadPolicy())
            fully_shard(model, mesh=mesh, reshard_after_forward=True, offload_policy=CPUOffloadPolicy())

        def shard_component(model):
            mesh = init_device_mesh("cuda", mesh_shape=(dist.get_world_size(),))
            shard_model(model, mesh)

        for k in Common.TRANSFORMER_MODULE_NAMES:
            if hasattr(base.pipe, k):
                model = getattr(base.pipe, k)
                if model is not None:
                    if shard_transformer is True:
                        shard_component(model)
                    elif k not in base.offloaded_modules:
                        setattr(base.pipe, k, model.to(f"cuda:{base.local_rank}"))
            dist.barrier()

        for k in Common.ENCODER_MODULE_NAMES:
            if hasattr(base.pipe, k):
                model = getattr(base.pipe, k)
                if model is not None:
                    if shard_encoder is True:
                        shard_component(model)
                    elif k not in base.offloaded_modules:
                        setattr(base.pipe, k, model.to(f"cuda:{base.local_rank}"))
            dist.barrier()

        for k in Common.VAE_MODULE_NAMES:
            if hasattr(base.pipe, k):
                model = getattr(base.pipe, k)
                if model is not None:
                    if shard_vae is True:
                        shard_component(model)
                    elif k not in base.offloaded_modules:
                        setattr(base.pipe, k, model.to(f"cuda:{base.local_rank}"))
            dist.barrier()

        for k in Common.MISC_MODULE_NAMES:
            if hasattr(base.pipe, k):
                model = getattr(base.pipe, k)
                if model is not None:
                    if shard_misc is True:
                        shard_component(model)
                    elif k not in base.offloaded_modules and hasattr(model, "to"):
                        setattr(base.pipe, k, model.to(f"cuda:{base.local_rank}"))
            dist.barrier()

        enable_cache_dit_runonce = False
    return result


def generate_image(data):
    dist.broadcast_object_list([data], src=0)
    response = _generate_image(data)
    return jsonify(response)


def _generate_image(data):
    global enable_cache_dit_runonce

    if base.local_rank < dist.get_world_size():
        data = base.prepare_inputs(data)

        base.move_pipe_components_to_device(f"cuda:{base.local_rank}")
        dist.barrier()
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
                    cache_dit.enable_cache(
                        base.pipe, num_inference_steps=kwargs["num_inference_steps"], verbose=False, **cd_config
                    )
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


def offload_modules():
    dist.broadcast_object_list([{"offload": True}], src=0)
    return _offload_modules()


def _offload_modules():
    result = base.move_pipe_components_to_device("cpu")
    dist.barrier()
    return result


def close_host():
    dist.broadcast_object_list([{"stop": True}], src=0)
    _close_host()
    return


def _close_host():
    global backend_config, base, dist
    base.log(1, "🛑 Received exit signal - shutting down", rank_0_only=False)
    backend_config = None
    base.close_pipeline()
    base = None
    dist.barrier()
    dist.destroy_process_group()
    dist = None
    os.kill(os.getpid(), signal.SIGTERM)
    return


if __name__ == "__main__":
    initialize_distributed_environment()
    run_host()
