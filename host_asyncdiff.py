import argparse
import datetime
import logging
import os
import signal
import time
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from flask import Flask, jsonify, request, cli
from AsyncDiff.asyncdiff.async_flux1 import AsyncDiff as AsyncDiffFlux1
from AsyncDiff.asyncdiff.async_flux2 import AsyncDiff as AsyncDiffFlux2
from AsyncDiff.asyncdiff.async_krea2 import AsyncDiff as AsyncDiffKrea2
from AsyncDiff.asyncdiff.async_qwen21 import AsyncDiff as AsyncDiffQwen21
from AsyncDiff.asyncdiff.async_sd import AsyncDiff as AsyncDiffStableDiffusion
from AsyncDiff.asyncdiff.async_sd3 import AsyncDiff as AsyncDiffStableDiffusion3
from AsyncDiff.asyncdiff.async_wan import AsyncDiff as AsyncDiffWan
from AsyncDiff.asyncdiff.async_zimage import AsyncDiff as AsyncDiffZImage
import modules.host_common as Common
from modules.host_common import (
    CommonHost,
    GENERIC_HOST_ARGS,
    GENERIC_HOST_ARGS_TOGGLES,
)
from modules.utils import clean, pickle_and_encode_b64, delete_lock_identifier, generate_random


app = Flask(__name__)
base = None
backend_config = None
enable_cache_dit_runonce = False
identifier = None
asyncdiff = None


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
    global asyncdiff, backend_config
    # Params:
    # model_n
    # stride
    # synced_steps
    # time_shift
    # shifted_steps
    # ramped_time_shift
    backend_config = data.get("backend")
    assert backend_config is not None, "Backend configuration must be provided"

    model_n = backend_config.get("model_n")
    stride = backend_config.get("stride")
    synced_steps = backend_config.get("synced_steps")
    time_shift = backend_config.get("time_shift")
    shifted_steps = backend_config.get("shifted_steps")
    ramped_time_shift = backend_config.get("ramped_time_shift")

    with torch.no_grad():
        result = base.setup_pipeline(data, backend_name="asyncdiff")
        if result[1] == 200:
            if base.pipeline_name in ["FluxPipeline"]:
                ad_class = AsyncDiffFlux1
            elif base.pipeline_name in ["Flux2Pipeline", "Flux2KleinPipeline"]:
                ad_class = AsyncDiffFlux2
            elif base.pipeline_name in ["Krea2Pipeline"]:
                ad_class = AsyncDiffKrea2
            elif base.pipeline_name in ["QwenImage21Pipeline"]:
                ad_class = AsyncDiffQwen21
            elif base.pipeline_name in ["StableDiffusion3Pipeline"]:
                ad_class = AsyncDiffStableDiffusion3
            elif base.pipeline_name in ["WanPipeline", "WanImageToVideoPipeline"]:
                ad_class = AsyncDiffWan
            elif base.pipeline_name in ["ZImagePipeline"]:
                ad_class = AsyncDiffZImage
            else:
                ad_class = AsyncDiffStableDiffusion
            base.log(
                1,
                f"""ℹ️ Initializing AsyncDiff:
        model_n: {model_n}
        stride: {stride}
        synced_steps: {synced_steps}
        time_shift: {time_shift}
        shifted_steps: {shifted_steps}
        ramped_time_shift: {ramped_time_shift}""",
            )
            asyncdiff = ad_class(
                base.pipe,
                base.pipeline_name,
                model_n=model_n,
                stride=stride,
                time_shift=time_shift,
                shifted_steps=shifted_steps,
                ramped_time_shift=ramped_time_shift,
            )
        return result


def generate_image(data):
    dist.broadcast_object_list([data], src=0)
    response = _generate_image(data)
    return jsonify(response)


def _generate_image(data):
    data = base.prepare_inputs(data)

    base.move_pipe_components_to_device(f"cuda:{base.local_rank}")
    dist.barrier()
    with torch.inference_mode():
        torch.cuda.reset_peak_memory_stats()
        warmup_steps = backend_config.get("synced_steps")
        # asyncdiff.reset_state(warm_up=warmup_steps)

        def complete(data, index, timestep, callback_kwargs):
            base.log(1, "🚀 AsyncDiff warmup completed")

        # inference kwargs
        callbacks = {}
        asyncdiff.reset_state(warm_up=warmup_steps)
        callbacks[warmup_steps] = complete
        kwargs = base.setup_inference(data, callbacks=callbacks)

        # inference
        dist.barrier()
        start_time = time.perf_counter()
        output = base.pipe(**kwargs)
        end_time = time.perf_counter()
        base.log(1, f"⏱️ Processing time: {end_time - start_time:0.3f}")
        dist.barrier()

        # clean up
        clean()

        # output
        if base.local_rank == 0:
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
    global asyncdiff, backend_config, base, dist
    base.log(1, "🛑 Received exit signal - shutting down", rank_0_only=False)
    asyncdiff = backend_config = None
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
