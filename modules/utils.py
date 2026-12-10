import base64
import gc
import inspect
import json
import os
import pickle
import PIL
import random
import string
import torch
from pathlib import Path
from torchvision.transforms import ToPILImage, ToTensor


def _to_json(obj):
    return {type(obj).__name__: vars(obj)}


def clean_override_function(klass, target_func_name):
    module = inspect.getmodule(klass)
    if module is not None:
        if hasattr(module, f"old_{target_func_name}"):
            setattr(
                module,
                target_func_name,
                getattr(module, f"old_{target_func_name}"),
            )
            delattr(module, f"old_{target_func_name}")
        if hasattr(module, f"new_{target_func_name}"):
            delattr(module, f"new_{target_func_name}")
    return


def override_function(klass, target_func_name, func, clean_old_func=True, old_func_new_name=None):
    module = inspect.getmodule(klass)
    if clean_old_func is True:
        clean_override_function(module, target_func_name)
    old_func = getattr(module, target_func_name, None)
    if old_func_new_name is None:
        setattr(module, f"old_{target_func_name}", old_func)
    else:
        setattr(module, old_func_new_name, old_func)
    setattr(module, target_func_name, func)
    return


def get_function_from_class(klass, target_func_name):
    module = inspect.getmodule(klass)
    return getattr(module, target_func_name, None)


def check_function_kwargs(func, kwarg):
    return kwarg in set(inspect.signature(func).parameters.keys())


def get_dtype(t):
    match t:
        case "bf16":
            return torch.bfloat16
        case "fp8":
            return torch.float8_e4m3fn
        case "fp16":
            return torch.float16
        case "fp32":
            return torch.float32
        case "int1":
            return torch.uint1
        case "int2":
            return torch.uint2
        case "int3":
            return torch.uint3
        case "int4":
            return torch.uint4
        case "int5":
            return torch.uint5
        case "int6":
            return torch.uint6
        case "int7":
            return torch.uint7
        case "int8":
            return torch.uint8
        case "int16":
            return torch.uint16
        case "int32":
            return torch.uint32
        case "bool":
            return torch.bool
        case _:
            return None


def clean():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    return


"""
def normalize_latent(x, max_val=3.0):
    max_val = torch.tensor(max_val)
    x = x.detach().clone()
    for i in range(x.shape[0]):
        x[[i], :] = torch.sqrt(max_val**2 - 1) * x[[i], :] / torch.sqrt(torch.add(x[[i], :] ** 2, max_val**2 - 1))
        for chl in range(4):
            if x[i, chl, :, :].std() > 1.0:
                x[i, chl, :, :] /= x[i, chl, :, :].std()
    return x
"""


def add_alpha_to_latent(latents):
    if latents.shape[1] == 3:
        alpha = torch.ones(
            latents.shape[0],
            1,
            latents.shape[2],
            latents.shape[3],
            device=latents.device,
        )
        latents = torch.cat((latents, alpha), dim=1)
    return latents


def remove_alpha_from_latent(latents):
    if latents.shape[1] == 4:
        latents = latents[:, :3, :, :]
    return latents


def decode_b64_and_unpickle(b64):
    if b64 is None:
        return None
    out = base64.b64decode(b64)
    out = pickle.loads(out)
    return out


def pickle_and_encode_b64(obj):
    if obj is None:
        return None
    out = pickle.dumps(obj)
    out = base64.b64encode(out).decode("utf-8")
    return out


def convert_b64_to_nhwc_tensor(b64):
    if b64 is None:
        return None
    im2 = decode_b64_and_unpickle(b64)
    tensor_image = ToTensor()(im2)  # CHW
    tensor_image = tensor_image.unsqueeze(0)  # CHW -> NCHW
    tensor_image = tensor_image.permute(0, 2, 3, 1)  # NCHW -> NHWC
    return tensor_image


def convert_image_to_hwc_tensor(image):
    if image is None:
        return None
    tensor = ToTensor()(image)  # CHW
    tensor = tensor.permute(1, 2, 0)  # CHW -> HWC
    return tensor


def convert_tensor_to_b64(tensor):
    if tensor is None:
        return None
    if tensor.dim() == 3:
        im = tensor.permute(2, 0, 1)  # HWC -> CHW
        im = ToPILImage()(im)
        b64_image = pickle_and_encode_b64(im)
        return b64_image
    elif tensor.dim() == 4:
        im = tensor.permute(0, 3, 1, 2)  # NHWC -> NCHW
        l_im = list(im.unbind(0))
        out = []
        for img in l_im:
            out.append(ToPILImage()(img))
        b64_images = pickle_and_encode_b64(out)
        return b64_images


def format_json(str_or_dict_in, indent=4, indent_all=False, max_length=128, max_dict_items=16):
    if isinstance(str_or_dict_in, dict):
        str_or_dict_in = json.dumps(str_or_dict_in, default=_to_json)
    d = json.loads(str_or_dict_in)

    def check_and_rewrite(d4, max_len, max_dict_items):
        out = {}
        for k, v in d4.items():
            if isinstance(v, dict):
                if len(v.keys()) > max_dict_items:
                    out[k] = "<truncated dict>"
                else:
                    out[k] = check_and_rewrite(v, max_len - 8, max_dict_items)
            else:
                sv = str(v)
                if v is None or len(sv) == 0 or v == "null":
                    continue
                elif len(sv) > max_len:
                    out[k] = True
                else:
                    out[k] = v
        return out

    d2 = check_and_rewrite(d, max_length, max_dict_items)
    d = json.dumps(d2, indent=indent)
    if indent_all is True:
        d2 = d.split("\n")
        out = ""
        for d3 in d2:
            if len(out) != 0:
                out += " " * indent
            out += d3 + "\n"
        d = out[::-1].replace("\n", "", 1)[::-1]
    return d


def format_dict(dict_in, indent=4, indent_all=False, max_length=128, max_dict_items=8):
    leading = " " * indent
    formatted = ""
    for k, v in dict_in.items():
        if v is None:
            continue
        sv = str(v)
        if len(sv) == 0:
            continue
        elif torch.is_tensor(v):
            formatted += f"\n{leading}{k}: <truncated tensor>"
        else:
            if sv.startswith("{") and sv.endswith("}"):
                try:
                    sv = format_json(
                        v,
                        indent=indent,
                        indent_all=indent_all,
                        max_length=max_length - 8,
                        max_dict_items=max_dict_items,
                    )
                    formatted += f"\n{leading}{k}: {sv}"
                except Exception:
                    formatted += f"\n{leading}{k}: <truncated dict>"
                    # formatted += f"\n{leading}{k}: {sv}"
            else:
                if len(sv) < max_length:
                    formatted += f"\n{leading}{k}: {sv}"
                else:
                    suffix = ""
                    if isinstance(v, PIL.Image.Image):
                        suffix = "image>"
                    elif torch.is_tensor(v):
                        suffix = "tensor>"
                    elif isinstance(v, str):
                        suffix = "string>"
                    else:
                        suffix = "unknown>"
                    formatted += f"\n{leading}{k}: <truncated {suffix}"
    return formatted


def json_path_to_dict(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def generate_random(length):
    chars = string.ascii_lowercase + string.digits
    return "".join(random.choices(chars, k=length))


def write_lock_file(name):
    try:
        with Path(f"/tmp/{name}.lock").open("x"):
            pass
        return True
    except Exception:
        return False


def delete_lock_identifier(identifier):
    for name in os.listdir("/tmp"):
        if identifier in name and name.endswith(f"_{identifier}.lock"):
            os.remove(os.path.join("/tmp", name))
    return


def delete_lock_file(name):
    try:
        os.remove(f"/tmp/{name}.lock")
        return True
    except Exception:
        return False


def check_lock_file(name):
    return Path(f"/tmp/{name}.lock").exists()
