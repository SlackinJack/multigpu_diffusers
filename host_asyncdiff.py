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
from modules.host_common import (
    CommonHost,
    GENERIC_HOST_ARGS,
    GENERIC_HOST_ARGS_TOGGLES,
)
from modules.utils import clean, pickle_and_encode_b64


app = Flask(__name__)
base = None
asyncdiff = None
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
                elif data.get("offload") is not None:
                    offload_modules_parallel()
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
            return offload_modules()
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
    global asyncdiff, backend_config, dist
    asyncdiff = backend_config = None
    base.close_pipeline()
    dist.barrier()
    dist.destroy_process_group()
    dist = None
    os.kill(os.getpid(), signal.SIGTERM)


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


def offload_modules():
    dist.broadcast_object_list([{"offload": True}], src=0)
    return offload_modules_parallel()


def offload_modules_parallel():
    result = base.move_pipe_components_to_device("cpu")
    dist.barrier()
    return result


def apply_pipeline_parallel(data):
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
        model_n: {backend_config.get("model_n")}
        stride: {backend_config.get("stride")}
        synced_steps: {backend_config.get("synced_steps")}
        time_shift: {backend_config.get("time_shift")}
        shifted_steps: {backend_config.get("shifted_steps")}
        ramped_time_shift: {backend_config.get("ramped_time_shift")}""",
            )
            asyncdiff = ad_class(
                base.pipe,
                base.pipeline_name,
                model_n=backend_config.get("model_n"),
                stride=backend_config.get("stride"),
                time_shift=backend_config.get("time_shift"),
                shifted_steps=backend_config.get("shifted_steps"),
            )
        return result


def generate_image_parallel(data):
    data = base.prepare_inputs(data)

    with torch.inference_mode():
        base.move_pipe_components_to_device(f"cuda:{base.local_rank}")
        dist.barrier()
        torch.cuda.reset_peak_memory_stats()
        warmup_steps = backend_config.get("synced_steps")
        # asyncdiff.reset_state(warm_up=warmup_steps)

        def complete(data, index, timestep, callback_kwargs):
            base.log(0, "🚀 AsyncDiff warmup completed")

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
        base.log(0, f"⏱️ Processing time: {end_time - start_time:0.3f}")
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


if __name__ == "__main__":
    initialize_distributed_environment()
    run_host()
